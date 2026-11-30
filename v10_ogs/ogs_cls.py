"""AerialDojo ImageOGS：训练"物体↔文本"识别器，并测它能否迁移到无人机实拍帧
==============================================================================
标签 = Task.json 的 goal_true_name（真正的名词）。
      文件名只是资产名：Metal_Chain_Wheel1/2/4/_Straight2/3 的 goal_true_name 都是 Pulley。
阶段（可组合，如 `python ogs_cls.py prep1`）：
  prep  建索引 + 缓存参考图 + 算 DINOv2 特征（只做一次）
  1     参考图上训名词分类头（DINOv2 冻结+线性；CLIP 零样本作对照）
  2     迁移：实拍帧按真值方位取窗 -> 能否认出目标名词（gaze vs 错位 45°）
  3     反证：直接拿无人机训练帧训头 -> 再测 gaze vs 错位
  4     定位：横向扫窗，看目标名词的响应峰值是否落在真实方位
所有缓存放 $ROOT/cache，脚本和缓存都在共享盘，换节点不丢。
"""
import os
import sys
import json
import glob
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

ROOT = '/villa/lct25-srt/lewm-7versions/v10_ogs'
CACHE = ROOT + '/cache'
os.makedirs(CACHE, exist_ok=True)
OGS = '/DATA/DATANAS1/AerialDojo/ImageOGS'
DATA = '/villa/lct25-srt/lewm_versions/lewm_github/v8/data/nav_rgbd'
STAGES = sys.argv[1] if len(sys.argv) > 1 else 'prep1'
PER_BUCKET = int(sys.argv[2]) if len(sys.argv) > 2 else 300
dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
BUCKETS = [(0, 2, '<2m'), (2, 5, '2-5m'), (5, 10, '5-10m'), (10, 20, '10-20m'), (20, 1e9, '>20m')]
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def log(*a):
    print('[ogs]', *a, flush=True)


# ============================ prep ============================
def prep():
    idx_p = CACHE + '/name2paths.json'
    if not os.path.exists(idx_p):
        m = {}
        for split in ['ID_TRAINS', 'ID_TESTS', 'OOD_TRAINS', 'OOD_TESTS']:
            sd = os.path.join(OGS, split)
            if not os.path.isdir(sd):
                continue
            for group in sorted(os.listdir(sd)):
                for task in sorted(os.listdir(os.path.join(sd, group))):
                    d = os.path.join(sd, group, task, 'Images')
                    if not os.path.isdir(d):
                        continue
                    for fn in os.listdir(d):
                        if fn.endswith('.png') and '__' in fn:
                            m.setdefault(fn[:-4].rsplit('__', 1)[0], []).append(os.path.join(d, fn))
        json.dump(m, open(idx_p, 'w'))
        log('参考图索引建好：%d 个资产名' % len(m))
    else:
        m = json.load(open(idx_p))
        log('载入参考图索引 %d 个资产名' % len(m))

    man_p = CACHE + '/manifest.json'
    if not os.path.exists(man_p):
        inst = {}
        for f in sorted(glob.glob(OGS + '/*/*/*/Task.json')):
            split = f.split('/')[-4]
            for e in json.load(open(f)):
                n = e['goal_object_name']
                d = inst.setdefault(n, dict(noun=None, splits=set(), maps=set(), lands=set()))
                d['noun'] = e['goal_true_name']
                d['splits'].add(split)
                d['maps'].add(e['map_name'])
                if e.get('Landmark'):
                    d['lands'].add(e['Landmark'])
        man = {n: dict(noun=d['noun'], splits=sorted(d['splits']), maps=sorted(d['maps']),
                       lands=sorted(d['lands']), path=m[n][0]) for n, d in inst.items() if n in m}
        json.dump(man, open(man_p, 'w'))
        log('manifest 建好：%d 个实例，%d 个名词'
            % (len(man), len({v['noun'] for v in man.values()})))
    else:
        man = json.load(open(man_p))
        log('载入 manifest：%d 个实例' % len(man))

    img_p = CACHE + '/img224.npy'
    names = sorted(man)
    if not os.path.exists(img_p):
        from PIL import Image
        X = np.zeros((len(names), 224, 224, 3), np.uint8)
        bad = 0
        for i, n in enumerate(names):
            try:
                X[i] = np.asarray(Image.open(man[n]['path']).convert('RGB').resize((224, 224)))
            except Exception:
                bad += 1
            if (i + 1) % 400 == 0:
                log('  读图 %d/%d' % (i + 1, len(names)))
        np.save(img_p, X)
        log('参考图缓存完成 %d 张，失败 %d' % (len(names), bad))
    else:
        X = np.load(img_p)
        log('载入参考图缓存 %s' % (X.shape,))
    return man, names


def dino_feat(model, x, bs=64):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(model(pixel_values=pre(x[i:i + bs])).last_hidden_state[:, 0])
    return torch.cat(out)


def pre(x):
    if torch.is_tensor(x):
        x = x.to(dev).float()
        if x.ndim == 4 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2)
        if x.max() > 1.5:
            x = x / 255.
    else:
        x = np.asarray(x, np.float32)
        if x.ndim == 4 and x.shape[-1] == 3:
            x = x.transpose(0, 3, 1, 2)
        x = torch.tensor(x, device=dev) / 255.
    if x.shape[-2] != 224 or x.shape[-1] != 224:
        x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
    return ((x - MEAN) / STD).float()


def crop(t, bear, off_deg=0.0, half=64, rows=(80, 208)):
    _, _, H, W = t.shape
    c = min(max(int(((bear + off_deg) / 90.0 + 0.5) * W), half), W - half)
    return t[:, :, rows[0]:rows[1], c - half:c + half]


def load_all():
    man = json.load(open(CACHE + '/manifest.json'))
    names = sorted(man)
    X = np.load(CACHE + '/img224.npy')
    dino = AutoModel.from_pretrained('facebook/dinov2-base').to(dev).eval()
    fp = CACHE + '/feat.npy'
    if os.path.exists(fp):
        FEAT = torch.tensor(np.load(fp), device=dev)
        log('载入参考图特征', tuple(FEAT.shape))
    else:
        FEAT = dino_feat(dino, X)
        np.save(fp, FEAT.cpu().numpy())
        log('参考图特征已算并缓存', tuple(FEAT.shape))
    return man, names, FEAT, dino


def make_split(man, names):
    """按实例切分：train 80% / val 20%（每名词分层，名词只出现 1 次的实例全留 train）。
    返回值都是实例名列表。"""
    noun = {n: man[n]['noun'] for n in names}
    idt = [n for n in names if 'ID_TRAINS' in man[n]['splits']]
    ood = [n for n in names if ('OOD_TRAINS' in man[n]['splits'] or 'OOD_TESTS' in man[n]['splits'])]
    rng = np.random.RandomState(0)
    by = {}
    for n in idt:
        by.setdefault(noun[n], []).append(n)
    TR, VA = [], []
    for c, ns in by.items():
        ns = sorted(ns)
        rng.shuffle(ns)
        k = max(0, int(round(len(ns) * 0.2))) if len(ns) > 1 else 0
        VA += ns[:k]
        TR += ns[k:]
    return TR, VA, ood, noun


def fit_head(Ftr, ytr, ncls, epochs=400, lr=0.05):
    Z = F.normalize(Ftr, dim=1)
    head = nn.Linear(Z.shape[1], ncls).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=1e-4)
    yt = torch.tensor(ytr, device=dev)
    keep = yt >= 0
    zt, yt = Z[keep], yt[keep]
    for _ in range(epochs):
        opt.zero_grad()
        F.cross_entropy(head(zt), yt).backward()
        opt.step()
    return head


def topk(logits, y, ks=(1, 5)):
    out = {}
    y = np.asarray(y)
    for k in ks:
        kk = min(k, logits.shape[1])
        p = logits.topk(kk, dim=1).indices.cpu().numpy()
        out[k] = float((p == y[:, None]).any(1).mean())
    return out


# ============================ 导航帧读取 ============================
def nav_rows(split, per_bucket=PER_BUCKET, part_n=67, bear_max=None):
    rows = []
    for pf in sorted(glob.glob(DATA + '/parts/part_*.json'))[:part_n]:
        p = os.path.basename(pf)[:-5]
        m = np.load(DATA + '/parts/' + p + '_meta.npz')
        off = 0
        for e in json.load(open(pf)):
            n = e['n']
            if e['split'] == split:
                sl = slice(off, off + n)
                d = m['gt_dist'][sl]
                vis = m['gt_visible'][sl] > 0
                sn, cs = m['gt_sin'][sl], m['gt_cos'][sl]
                for lo, hi, nm in BUCKETS:
                    ii = np.where(vis & (d >= lo) & (d < hi))[0]
                    if len(ii) > per_bucket:
                        ii = ii[np.linspace(0, len(ii) - 1, per_bucket).astype(int)]
                    for j in ii:
                        j = int(j)
                        br = float(np.degrees(np.arctan2(sn[j], cs[j])))
                        if bear_max is not None and abs(br) > bear_max:
                            continue
                        rows.append(dict(part=p, row=j + off, obj=e['goal_object'], bucket=nm,
                                         dist=float(d[j]), vis=int(vis[j]), bear=br))
            off += n
    return rows


def read_imgs(rows):
    import h5py
    out = np.zeros((len(rows), 3, 224, 224), np.uint8)
    byp = {}
    for i, r in enumerate(rows):
        byp.setdefault(r['part'], []).append((r['row'], i))
    for p, lst in byp.items():
        lst.sort()
        rn = np.array([x[0] for x in lst])
        ds = [x[1] for x in lst]
        f = h5py.File(DATA + '/parts/' + p + '_rgb.h5', 'r')['rgb']
        for k in range(0, len(rn), 256):
            out[ds[k:k + 256]] = f[rn[k:k + 256], 0]
        f.file.close()
    return out


# ============================ 阶段 1 ============================
def stage1(man, names, FEAT):
    log('===== 阶段1 参考图上的名词识别 =====')
    TR, VA, OOD, noun = make_split(man, names)
    CLS = sorted({noun[n] for n in TR})
    C2I = {c: i for i, c in enumerate(CLS)}
    IDX = {n: i for i, n in enumerate(names)}
    Y = np.array([C2I.get(noun[n], -1) for n in names])
    tri = np.array([IDX[n] for n in TR]); vai = np.array([IDX[n] for n in VA]); oi = np.array([IDX[n] for n in OOD])
    log('train %d / val %d / ood %d 实例，闭集名词 %d，chance %.3f%%'
        % (len(TR), len(VA), len(OOD), len(CLS), 100 / len(CLS)))
    head = fit_head(FEAT[tri], Y[tri], len(CLS))
    with torch.no_grad():
        for nm, ii in [('train', tri), ('val(实例未见)', vai)]:
            m = Y[ii] >= 0
            r = topk(head(F.normalize(FEAT[ii][torch.tensor(m, device=dev)], dim=1)), Y[ii][m])
            log('DINOv2+线性  %-13s n=%4d top1 %.3f top5 %.3f' % (nm, m.sum(), r[1], r[5]))
        m = Y[oi] >= 0
        r = topk(head(F.normalize(FEAT[oi][torch.tensor(m, device=dev)], dim=1)), Y[oi][m])
        log('DINOv2+线性  %-13s n=%4d top1 %.3f top5 %.3f' % ('ood(名词在闭集)', m.sum(), r[1], r[5]))
        log('             ood 里名词不在闭集的实例 %d 个 (%.2f)，闭集头无法答对'
            % ((~m).sum(), (~m).mean()))
    try:
        from transformers import CLIPModel, CLIPProcessor
        from PIL import Image
        clip = CLIPModel.from_pretrained('openai/clip-vit-base-patch16').to(dev).eval()
        cp = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch16')
        with torch.no_grad():
            tx = clip.get_text_features(**cp(text=['a photo of a %s.' % c for c in CLS],
                                            return_tensors='pt', padding=True).to(dev))
            tx = F.normalize(tx, dim=1)
        X = np.load(CACHE + '/img224.npy')
        T = None
        for i in range(0, len(names), 64):
            with torch.no_grad():
                im = F.normalize(clip.get_image_features(
                    **cp(images=[Image.fromarray(z) for z in X[i:i + 64]],
                         return_tensors='pt').to(dev)), dim=1)
            T = im if T is None else torch.cat([T, im])
        with torch.no_grad():
            for nm, ii in [('val(实例未见)', vai), ('ood(含新名词)', oi)]:
                m = Y[ii] >= 0
                r = topk((T[ii] @ tx.T)[torch.tensor(m, device=dev)], Y[ii][m])
                log('CLIP零样本   %-13s n=%4d top1 %.3f top5 %.3f' % (nm, m.sum(), r[1], r[5]))
    except Exception as e:
        log('CLIP 跳过：%s %s' % (type(e).__name__, str(e)[:100]))
    return CLS, C2I


# ============================ 阶段 5 ============================
DEGRADES = [('原始(对照)', 0.0, 1.0), ('模糊σ2', 2.0, 1.0), ('模糊σ4', 4.0, 1.0),
            ('降采样96', 0.0, 96 / 224), ('降采样64', 0.0, 64 / 224), ('降采样32', 0.0, 32 / 224),
            ('模糊σ2+降64', 2.0, 64 / 224)]
MIX = ['原始(对照)', '模糊σ2', '降采样64', '降采样32']


def degrade(t, blur=0.0, scale=1.0):
    """模拟"目标又小又糊"：高斯模糊 + 降采样再放大回去。t:(N,3,H,W) uint8 -> 同形 uint8"""
    if not torch.is_tensor(t):
        t = torch.tensor(t)
    t = t.float() / 255.
    if scale < 1.0:
        s = max(8, int(round(224 * scale)))
        t = F.interpolate(F.interpolate(t, size=(s, s), mode='bilinear', align_corners=False),
                          size=(224, 224), mode='bilinear', align_corners=False)
    if blur > 0:
        k = int(2 * round(blur * 3)) + 1
        g = torch.arange(k).float() - k // 2
        g = torch.exp(-g ** 2 / (2 * blur * blur))
        g = (g / g.sum()).to(t.device)
        t = F.conv2d(t, g.view(1, 1, k, 1).repeat(3, 1, 1, 1), padding=(k // 2, 0), groups=3)
        t = F.conv2d(t, g.view(1, 1, 1, k).repeat(3, 1, 1, 1), padding=(0, k // 2), groups=3)
    return (t * 255).round().clamp(0, 255).to(torch.uint8).numpy()


def flight_feats(dino, IMG, sig=None):
    """实拍帧特征（按真值方位取窗 + 错位45°作对照）。IMG:(N,3,224,224) uint8"""
    src = degrade(IMG, sig, 1.0) if sig else IMG
    t = torch.tensor(src)
    res = {}
    for off, tag in [(0.0, 'gaze'), (45.0, 'off45')]:
        h = []
        with torch.no_grad():
            for i in range(0, len(t), 32):
                h.append(dino(pixel_values=pre(crop(t[i:i + 32], off))).last_hidden_state[:, 0])
        res[tag] = F.normalize(torch.cat(h), dim=1)
    return res


def stage5(man, names, FEAT, dino, CLS, C2I, tri, noun):
    log('===== 阶段5 域差对齐：参考图先糊化/降采样再训，能否追上实拍帧 =====')
    X = np.load(CACHE + '/img224.npy')                     # (2022,224,224,3) uint8
    Y = np.array([C2I.get(noun[n], -1) for n in names])
    IDX = {n: i for i, n in enumerate(names)}
    _, VA, _, _ = make_split(man, names)
    vai = np.array([IDX[n] for n in VA])
    rows = nav_rows('test', PER_BUCKET)
    IMG = read_imgs(rows)
    tgt = np.array([C2I.get(noun.get(r['obj']), -1) for r in rows])
    FT = {None: flight_feats(dino, IMG), 2.0: flight_feats(dino, IMG, 2.0)}
    log('实拍帧 %d 张，特征就绪（干净 / 模糊σ2 两种测试条件）' % len(rows))
    FD = {}
    for nm, bl, sc in DEGRADES:
        FD[nm] = dino_feat(dino, degrade(X.transpose(0, 3, 1, 2), bl, sc).transpose(0, 2, 3, 1))
    log('参考图各级退化特征就绪')
    ok = tgt >= 0
    for nm, bl, sc in DEGRADES + [('混合增广(4合1)', -1, -1)]:
        if nm.startswith('混合'):
            ti = torch.tensor(tri, device=dev)
            Fd = torch.cat([FD[n][ti] for n in MIX]); ytr = np.concatenate([Y[tri]] * len(MIX))
        else:
            Fd = FD[nm]; ytr = Y[tri]
        head = fit_head(Fd[torch.tensor(tri, device=dev)], ytr, len(CLS))
        with torch.no_grad():
            m = Y[vai] >= 0
            rv = topk(head(F.normalize(FEAT[vai][torch.tensor(m, device=dev)], dim=1)), Y[vai][m])
        parts = ['参考图val %.3f' % rv[1]]
        for tag, sig in [('干净实拍', None), ('模糊实拍σ2', 2.0)]:
            with torch.no_grad():
                lg = head(FT[sig]['gaze']); lo = head(FT[sig]['off45'])
            g1 = float((lg.argmax(1).cpu().numpy()[ok] == tgt[ok]).mean())
            o1 = float((lo.argmax(1).cpu().numpy()[ok] == tgt[ok]).mean())
            t5 = float(np.mean([tgt[i] in set(lg[i].topk(5).indices.cpu().numpy()) for i in np.where(ok)[0]]))
            parts.append('%s: gaze %.3f off45 %.3f 差%+.3f top5 %.3f' % (tag, g1, o1, g1 - o1, t5))
            if sig is None:
                a = lg.argmax(1).cpu().numpy()
                bk = ['%s %.3f' % (bn, np.mean([a[i] == tgt[i] for i in np.where(ok)[0] if rows[i]['bucket'] == bn]))
                      for _, _, bn in BUCKETS]
                last = '分距离 ' + '  '.join(bk)
        log('  %-15s %s' % (nm, ' | '.join(parts)))
        log('  %-15s %s' % ('', last))
    log('（参考：阶段2 用干净参考图训 = gaze 0.100 / off45 0.094；chance 0.53%）')


# ============================ 阶段 6 ============================
def auc(score, y):
    y = np.asarray(y).astype(int); score = np.asarray(score, float)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return float('nan')
    r = np.argsort(np.argsort(score)) + 1.0
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def mmd_rbf(X, Y, g=1.0, m=300):
    """RBF 核 MMD，越小说明两个分布越接近"""
    rng = np.random.RandomState(0)
    X = np.asarray(X[rng.choice(len(X), min(m, len(X)), replace=False)], np.float64)
    Y = np.asarray(Y[rng.choice(len(Y), min(m, len(Y)), replace=False)], np.float64)

    def k(A, B):
        return np.exp(-g * ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))

    return float(k(X, X).mean() + k(Y, Y).mean() - 2 * k(X, Y).mean())


def fit_bin(Ftr, y, epochs=300, lr=0.05):
    Z = F.normalize(Ftr, dim=1)
    head = nn.Linear(Z.shape[1], 1).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=1e-4)
    yt = torch.tensor(np.asarray(y), device=dev).float().view(-1, 1)
    for _ in range(epochs):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(head(Z), yt).backward()
        opt.step()
    return head


def read_depth(rows):
    import h5py
    out = np.zeros((len(rows), 128, 128), np.float32)
    byp = {}
    for i, r in enumerate(rows):
        byp.setdefault(r['part'], []).append((r['row'], i))
    for p, lst in byp.items():
        lst.sort()
        rn = np.array([x[0] for x in lst]); ds = [x[1] for x in lst]
        f = h5py.File(DATA + '/parts/' + p + '_depth.h5', 'r')['depth']
        out[ds] = f[rn, 0]
        f.file.close()
    return out


def stage6(man, names, FEAT, dino, CLS, C2I, tri, noun):
    log('===== 阶段6 根因诊断：目标在实拍图里有多大、可不可分、域差差在哪 =====')

    def grab(split):
        rows = nav_rows(split, 160, bear_max=45)
        IMG = read_imgs(rows)
        t = torch.tensor(IMG); h = []
        with torch.no_grad():
            for i in range(0, len(t), 32):
                h.append(dino(pixel_values=pre(crop(t[i:i + 32], 0.0))).last_hidden_state[:, 0])
        return rows, F.normalize(torch.cat(h), dim=1)

    tr_rows, TRF = grab('train')
    te_rows, TEF = grab('test')
    ytr = np.array([r['vis'] for r in tr_rows]); yte = np.array([r['vis'] for r in te_rows])
    log('实拍帧(前方±45°) train %d 其中可见 %.3f | test %d 其中可见 %.3f'
        % (len(tr_rows), ytr.mean(), len(te_rows), yte.mean()))

    # ---- 1) 目标在 224 图里占多少像素（用 front 深度图量）----
    D = read_depth(te_rows)
    st = {}
    for i, r in enumerate(te_rows):
        if not r['vis'] and i % 3:
            continue                       # 不可见帧抽样作对照
        c = int(round(((r['bear']) / 90.0 + 0.5) * 128))
        c = min(max(c, 9), 118)
        band = D[i, :, c - 9:c + 10]
        m = (band > 0.3) & (np.abs(band - r['dist']) < 0.25 * r['dist'])
        st.setdefault((r['bucket'], r['vis']), []).append(float(m.sum()))
    log('目标像素面积（128格→224比例，带宽19列/±25%深度窗；对照=不可见帧）：')
    for _, _, bn in BUCKETS:
        a = st.get((bn, 1), []); b = st.get((bn, 0), [])
        if not a:
            continue
        ma = np.median(a); mb = np.median(b) if b else float('nan')
        log('  %-6s 可见帧面积中位 %5.1f 格 → 224图上约 %4.0f px² / 等效 %4.1f px 边长 | 不可见帧 %5.1f 格'
            % (bn, ma, ma * (224 / 128.) ** 2, np.sqrt(max(ma, 0) * (224 / 128.) ** 2), mb))

    # ---- 2) 存在性探针：目标在不在这个窗里，可分吗 ----
    head = fit_bin(TRF, ytr)
    with torch.no_grad():
        s = torch.sigmoid(head(TEF)).cpu().numpy().ravel()
    log('存在性探针（只看"目标在不在这个 128px 窗里"）总体 AUC %.3f' % auc(s, yte))
    for _, _, bn in BUCKETS:
        ii = [i for i, r in enumerate(te_rows) if r['bucket'] == bn]
        if ii and 0 < yte[ii].sum() < len(ii):
            log('  %-6s n=%4d 可见率 %.2f AUC %.3f' % (bn, len(ii), yte[ii].mean(), auc(s[ii], yte[ii])))

    # ---- 3) 域差：退化到哪一级才和实拍帧更像 ----
    X = np.load(CACHE + '/img224.npy')
    FD = {}
    for nm, bl, sc in DEGRADES:
        FD[nm] = F.normalize(dino_feat(dino, degrade(X.transpose(0, 3, 1, 2), bl, sc).transpose(0, 2, 3, 1)), dim=1)
    rng = np.random.RandomState(0)
    ia = rng.choice(len(FD['原始(对照)']), 500, replace=False)
    ib = rng.choice(len(TEF), 500, replace=False)
    Z = torch.cat([FD['原始(对照)'][torch.tensor(ia, device=dev)], TEF[torch.tensor(ib, device=dev)]])
    y = np.r_[np.zeros(500), np.ones(500)]
    h2 = fit_bin(Z[:500], y[:500])
    with torch.no_grad():
        acc = float(((torch.sigmoid(h2(Z[500:])).cpu().numpy().ravel() > 0.5) == y[500:]).mean())
    log('域判别器（参考图 vs 实拍帧）准确率 %.3f  （0.5=分不开=没有域差）' % acc)
    for nm in FD:
        log('  MMD(实拍帧, 参考图-%-11s) = %.4f' % (nm, mmd_rbf(TEF, FD[nm])))
    log('（MMD 越小=分布越接近；若退化能把 MMD 压下来却没提升迁移，说明瓶颈是"信息量"不是"域差"）')


# ============================ 阶段 2/3/4 ============================
def main():
    man = names = FEAT = dino = None
    if 'prep' in STAGES:
        prep()
    man, names, FEAT, dino = load_all()
    TR, VA, OOD, noun = make_split(man, names)
    CLS = sorted({noun[n] for n in TR})
    C2I = {c: i for i, c in enumerate(CLS)}
    IDX = {n: i for i, n in enumerate(names)}
    tri = np.array([IDX[n] for n in TR])
    if '1' in STAGES:
        stage1(man, names, FEAT)
    if '5' in STAGES:
        stage5(man, names, FEAT, dino, CLS, C2I, tri, noun)
    if '6' in STAGES:
        stage6(man, names, FEAT, dino, CLS, C2I, tri, noun)

    head_ref = None
    if '2' in STAGES or '4' in STAGES:
        head_ref = fit_head(FEAT[torch.tensor(tri, device=dev)], 
                            np.array([C2I[noun[names[i]]] for i in tri]), len(CLS))
        log('参考图训的分类头就绪（%d 类）' % len(CLS))

    if '2' in STAGES:
        log('===== 阶段2 迁移到实拍帧（分类头只见过参考图）=====')
        t0 = time.time()
        rows = nav_rows('test', PER_BUCKET)
        log('采样测试帧 %d 张 (%.0fs)' % (len(rows), time.time() - t0))
        t0 = time.time()
        IMG = read_imgs(rows)
        log('读 h5 %d 帧 (%.0fs)' % (len(IMG), time.time() - t0))
        t = torch.tensor(IMG, device=dev)
        tgt = np.array([C2I.get(noun.get(r['obj']), -1) for r in rows])
        for variant, offd in [('gaze(真值方位)', 0.0), ('off+45°错位', 45.0)]:
            log('--- %s ---' % variant)
            P = np.zeros((len(rows), 5), np.int64)
            with torch.no_grad():
                for i in range(0, len(rows), 32):
                    h = dino(pixel_values=pre(crop(t[i:i + 32], offd))).last_hidden_state[:, 0]
                    P[i:i + 32] = head_ref(F.normalize(h, dim=1)).topk(5, dim=1).indices.cpu().numpy()
            for _, _, b in BUCKETS:
                ii = [i for i, r in enumerate(rows) if r['bucket'] == b and tgt[i] >= 0]
                if not ii:
                    continue
                t1 = np.mean([P[i, 0] == tgt[i] for i in ii])
                t5 = np.mean([tgt[i] in set(P[i]) for i in ii])
                log('  %-7s n=%4d 命中目标名词 top1 %.3f top5 %.3f' % (b, len(ii), t1, t5))
            ii = [i for i in range(len(rows)) if tgt[i] >= 0]
            t1 = np.mean([P[i, 0] == tgt[i] for i in ii])
            t5 = np.mean([tgt[i] in set(P[i]) for i in ii])
            log('  %-7s n=%4d top1 %.3f top5 %.3f' % ('全部', len(ii), t1, t5))
            log('  目标名词不在闭集内的帧 %d / %d' % (int((tgt < 0).sum()), len(rows)))

    head_nav = None
    if '3' in STAGES:
        log('===== 阶段3 直接用无人机训练帧训头 =====')
        t0 = time.time()
        trr = nav_rows('train', PER_BUCKET, 45)
        ter = nav_rows('test', PER_BUCKET)
        log('采样 train %d / test %d 帧 (%.0fs)' % (len(trr), len(ter), time.time() - t0))
        t0 = time.time()
        IMGtr = read_imgs(trr); IMGte = read_imgs(ter)
        log('读 h5 完成 (%d+%d 帧, %.0fs)' % (len(IMGtr), len(IMGte), time.time() - t0))
        ytr = np.array([C2I.get(noun.get(r['obj']), -1) for r in trr])
        yte = np.array([C2I.get(noun.get(r['obj']), -1) for r in ter])
        ttr = torch.tensor(IMGtr, device=dev); tte = torch.tensor(IMGte, device=dev)
        with torch.no_grad():
            Ftr = torch.cat([dino(pixel_values=pre(crop(ttr[i:i + 32], 0.0))).last_hidden_state[:, 0]
                             for i in range(0, len(trr), 32)])
        head_nav = fit_head(Ftr, ytr, len(CLS), epochs=300)
        for variant, offd in [('gaze(真值方位)', 0.0), ('off+45°错位', 45.0)]:
            P = np.zeros((len(ter), 5), np.int64)
            with torch.no_grad():
                for i in range(0, len(ter), 32):
                    h = dino(pixel_values=pre(crop(tte[i:i + 32], offd))).last_hidden_state[:, 0]
                    P[i:i + 32] = head_nav(F.normalize(h, dim=1)).topk(5, dim=1).indices.cpu().numpy()
            ii = [i for i in range(len(ter)) if yte[i] >= 0]
            t1 = np.mean([P[i, 0] == yte[i] for i in ii])
            t5 = np.mean([yte[i] in set(P[i]) for i in ii])
            log('无人机帧训头 %-13s n=%4d top1 %.3f top5 %.3f' % (variant, len(ii), t1, t5))

    if '4' in STAGES:
        log('===== 阶段4 滑动窗口定位 =====')
        rows = nav_rows('test', PER_BUCKET)
        IMG = read_imgs(rows)
        t = torch.tensor(IMG, device=dev)
        tgt = np.array([C2I.get(noun.get(r['obj']), -1) for r in rows])
        K = 9
        cols = [int(32 + k * 20) for k in range(K)]
        for hname, head in [('参考图训的头', head_ref), ('无人机帧训的头', head_nav)]:
            if head is None:
                continue
            S = np.full((len(rows), K), np.nan)
            with torch.no_grad():
                for k, c in enumerate(cols):
                    lo0 = max(0, min(224 - 128, c - 64))
                    for i in range(0, len(rows), 32):
                        x = pre(t[i:i + 32, :, 80:208, lo0:lo0 + 128])
                        lg = head(F.normalize(dino(pixel_values=x).last_hidden_state[:, 0], dim=1))
                        for r in range(i, min(i + 32, len(rows))):
                            if tgt[r] >= 0:
                                S[r, k] = float(lg[r - i, tgt[r]])
            log('--- %s ---' % hname)
            for _, _, b in BUCKETS:
                ii = [i for i, r in enumerate(rows) if r['bucket'] == b and tgt[i] >= 0]
                if not ii:
                    continue
                hh, dd, rk = [], [], []
                for i in ii:
                    kt = int(np.argmin([abs(cols[k] - (crop_col(rows[i]['bear']))) for k in range(K)]))
                    kh = int(np.nanargmax(S[i]))
                    hh.append(kh == kt)
                    dd.append(abs(cols[kh] - crop_col(rows[i]['bear'])))
                    rk.append(int(np.nansum(S[i] > S[i, kt])) + 1)
                log('  %-7s n=%4d 峰值落在真实格 %.3f (随机 %.3f)  |Δ列|中位 %4.0fpx  目标名词在真值列排名 %.2f/9'
                    % (b, len(ii), np.mean(hh), 1 / K, np.median(dd), np.mean(rk)))
    log('结束')


def crop_col(bear):
    return int(np.clip((bear / 90.0 + 0.5) * 224, 0, 223))


if __name__ == '__main__':
    main()
