"""决定性的一刀：在原生 640 上"看着正确的位置"，参考图训练的头能不能认出目标？
==============================================================================
背景：h5 把 640 压成 224，目标只剩 ~3-11 px；原始数据里是 640 PNG + 640 深度。
做法（不需要任何新标注）：
  1) 用"目标真实距离"从原生深度图里切出候选 blob（这算 oracle 定位，是任何真实方法的**上界**）
  2) 按 blob 自适应裁剪 -> 224 -> DINOv2 -> 用参考图上训好的名词头识别
  3) 三种对照：中心同尺寸裁剪（无深度）、整幅图、以及 m1-only 深度窗
  4) 关键分析：把结果按"目标在 640 图上的像素尺寸"分箱 —— 直接回答"是分辨率不够，还是域差"
副产品：blob 中心的列坐标 vs tan(方位角) 回归 -> 顺手标定出真实 FOV，
       并对比 tan 投影(正确) 与线性映射(v8 用的，错) 的拟合优度。
用法：python native_probe.py [每距离桶帧数，默认200]
"""
import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel

try:
    from scipy import ndimage
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False

ROOT = '/villa/lct25-srt/lewm-7versions/v10_ogs'
CACHE = ROOT + '/cache'
OGS = '/DATA/DATANAS1/AerialDojo/ImageOGS'
dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
G = 640
BUCKETS = [(0, 2, '<2m'), (2, 5, '2-5m'), (5, 10, '5-10m'), (10, 20, '10-20m'), (20, 1e9, '>20m')]
SZBINS = [(0, 6, '<6px'), (6, 12, '6-12px'), (12, 24, '12-24px'), (24, 48, '24-48px'), (48, 1e9, '>48px')]
PER = int(sys.argv[1]) if len(sys.argv) > 1 else 200


def log(*a):
    print('[nat]', *a, flush=True)


def yaw_of(q):
    x, y, z, w = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


# ============================ 参考图侧（与 ogs_cls.py 同口径）============================
def load_ref():
    man = json.load(open(CACHE + '/manifest.json'))
    names = sorted(man)
    FEAT = torch.tensor(np.load(CACHE + '/feat.npy'), device=dev)
    noun = {n: man[n]['noun'] for n in names}
    idt = [n for n in names if 'ID_TRAINS' in man[n]['splits']]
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
    CLS = sorted({noun[n] for n in TR})
    C2I = {c: i for i, c in enumerate(CLS)}
    log('参考图 %d 张，train %d / val %d 实例，闭集名词 %d，chance %.2f%%'
        % (len(names), len(TR), len(VA), len(CLS), 100.0 / len(CLS)))
    return man, names, FEAT, noun, CLS, C2I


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
        p = logits.topk(min(k, logits.shape[1]), dim=1).indices.cpu().numpy()
        out[k] = float((p == y[:, None]).any(1).mean())
    return out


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


def dino_feat(model, x, bs=48):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(model(pixel_values=pre(x[i:i + bs])).last_hidden_state[:, 0])
    return torch.cat(out)


# ============================ ImageOGS 表 ============================
def imogs_table():
    ck = CACHE + '/imogs_table.json'
    if os.path.exists(ck):
        t = json.load(open(ck))
        log('载入 ImageOGS 表 %d 条' % len(t))
        return t
    import glob
    t = {}
    for f in sorted(glob.glob(OGS + '/*/*/*/Task.json')):
        parts = f.split('/')
        tdir, typ = parts[-2], parts[-3].split('_', 1)[1]
        sp = 'test' if tdir.endswith('_Test') else 'train'
        for e in json.load(open(f)):
            gp = (e.get('goal_pose') or {}).get('goal_position')
            if gp is None:
                continue
            k = '%s|%s|%s|%s' % (e['map_name'], str(e['episode_id']), typ, sp)
            t[k] = dict(obj=e['goal_object_name'], noun=e['goal_true_name'], goal=list(gp),
                        img=os.path.join(os.path.dirname(f), e['image']) if e.get('image') else None,
                        used=e.get('used-in-train'))
    json.dump(t, open(ck, 'w'))
    log('ImageOGS 表建好 %d 条' % len(t))
    return t


# ============================ 深度候选 ============================
def pick(mask, min_area=16):
    if not mask.any():
        return None
    if not HAVE_SCIPY:
        ys, xs = np.where(mask)
        return dict(area=float(len(ys)), cy=float(ys.mean()), cx=float(xs.mean()),
                    ncomp=1, y0=int(ys.min()), y1=int(ys.max()), x0=int(xs.min()), x1=int(xs.max()))
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), int))
    if n == 0:
        return None
    sz = np.bincount(lab.ravel())
    sz[0] = 0
    k = int(sz.argmax())
    if sz[k] < min_area:
        return None
    ys, xs = np.where(lab == k)
    return dict(area=float(sz[k]), cy=float(ys.mean()), cx=float(xs.mean()), ncomp=int(n),
                y0=int(ys.min()), y1=int(ys.max()), x0=int(xs.min()), x1=int(xs.max()))


def find_blob(dep, d):
    """m1: 深度落在目标距离窗内；m12: 再要求"比该行地面更近"（=确实凸出地面）"""
    h = dep.shape[0]
    valid = dep > 0.3
    tol = max(0.6, 0.12 * d)
    m1 = valid & (np.abs(dep - d) < tol)
    with np.errstate(all='ignore'):
        row = np.nanmedian(np.where(valid, dep, np.nan), axis=1)
    idx = np.where(np.isfinite(row))[0]
    if len(idx) > 10:
        row = np.interp(np.arange(h), idx, row[idx])
    else:
        row = np.full(h, d, float)
    m12 = m1 & (dep < 0.88 * row[:, None])
    return m1, m12, row


def crop_sq(a, cy, cx, side):
    h, w = a.shape[:2]
    s = int(round(min(max(side, 24), min(h, w))))
    x0 = int(round(cx - s / 2.))
    y0 = int(round(cy - s / 2.))
    x0 = max(0, min(x0, max(0, w - s)))
    y0 = max(0, min(y0, max(0, h - s)))
    p = a[y0:y0 + s, x0:x0 + s]
    return np.asarray(Image.fromarray(p).resize((224, 224), Image.BILINEAR), np.uint8)


# ============================ 采样 + 读帧 ============================
def build_plan(eps, tab, per_bucket=PER):
    cand = {nm: [] for _, _, nm in BUCKETS}
    for ei, e in enumerate(eps):
        if e['split'] != 'test':
            continue
        k = '%s|%s|%s|%s' % (e['map'], e['sid'], e['typ'], e['split'])
        g = tab.get(k)
        if g is None:
            continue
        e['ref_obj'] = g['obj']
        e['ref_noun'] = g['noun']
        G3 = np.array(e['goal'], float)
        for i in range(len(e['rgb'])):
            p = np.array(e['pos'][i], float)
            d = G3 - p
            dist = float(np.linalg.norm(d))
            dh = float(np.hypot(d[0], d[1]))
            if dh < 1.0 or dist < 0.3:
                continue
            b = np.arctan2(d[1], d[0]) - yaw_of(e['quat'][i])
            bear = np.degrees((b + np.pi) % (2 * np.pi) - np.pi)
            if abs(bear) > 45:
                continue
            for lo, hi, nm in BUCKETS:
                if lo <= dist < hi:
                    cand[nm].append((ei, i, dist, bear))
                    break
    plan = []
    for _, _, nm in BUCKETS:
        cc = cand[nm]
        if len(cc) > per_bucket:
            cc = [cc[j] for j in np.linspace(0, len(cc) - 1, per_bucket).astype(int)]
        for ei, i, dist, bear in cc:
            plan.append(dict(ei=ei, step=i, bucket=nm, dist=dist, bear=bear))
    log('采样计划 %d 帧：%s' % (len(plan), {nm: sum(1 for q in plan if q['bucket'] == nm) for _, _, nm in BUCKETS}))
    return plan


def build_frames(eps, plan):
    ck = CACHE + '/nat_frames_%d.npz' % len(plan)
    ck2 = CACHE + '/nat_meta_%d.json' % len(plan)
    if os.path.exists(ck) and os.path.exists(ck2):
        z = np.load(ck)
        log('载入原生帧缓存 %s' % (z['blob'].shape,))
        return z['blob'], z['ctr'], z['full'], json.load(open(ck2))
    N = len(plan)
    blob = np.zeros((N, 224, 224, 3), np.uint8)
    ctr = np.zeros((N, 224, 224, 3), np.uint8)
    full = np.zeros((N, 224, 224, 3), np.uint8)
    meta = []
    t0 = time.time()
    for cnt, q in enumerate(plan):
        e = eps[q['ei']]
        png = e['rgb'][q['step']]
        npy = e['dep'][q['step']]
        try:
            im = np.asarray(Image.open(png).convert('RGB'))
            dep = np.load(npy).astype(np.float32)
            if dep.ndim == 3:
                dep = dep[:, :, 0]
        except Exception as ex:
            meta.append(dict(ok=False, err=str(ex)[:60], bucket=q['bucket'], dist=q['dist'], bear=q['bear']))
            continue
        m1, m12, row = find_blob(dep, q['dist'])
        b1 = pick(m1)
        b12 = pick(m12)
        b = b12 if b12 is not None else b1
        side = float(np.clip(2.0 * np.sqrt(b['area']) if b else 160.0, 40, 400))
        if b is not None:
            blob[cnt] = crop_sq(im, b['cy'], b['cx'], side)
        ctr[cnt] = crop_sq(im, im.shape[0] / 2., im.shape[1] / 2., side)
        full[cnt] = np.asarray(Image.fromarray(im).resize((224, 224), Image.BILINEAR), np.uint8)
        dm = float(np.median(dep[dep > 0.3])) if (dep > 0.3).any() else -1.0
        meta.append(dict(ok=True, bucket=q['bucket'], dist=float(q['dist']), bear=float(q['bear']),
                         obj=e['ref_obj'], noun=e['ref_noun'], map=e['map'],
                         area1=(float(b1['area']) if b1 else 0.0),
                         area12=(float(b12['area']) if b12 else 0.0),
                         ncomp=(b['ncomp'] if b else 0), side=side,
                         cx=(float(b['cx']) if b else -1.0), cy=(float(b['cy']) if b else -1.0),
                         h12=(float(b12['y1'] - b12['y0'] + 1) if b12 else 0.0),
                         w12=(float(b12['x1'] - b12['x0'] + 1) if b12 else 0.0),
                         dframe=dm, px=(float(np.sqrt(b12['area'])) if b12 else 0.0)))
        if (cnt + 1) % 50 == 0:
            log('  读帧 %d/%d  (%.0fs)' % (cnt + 1, N, time.time() - t0))
    np.savez(ck, blob=blob, ctr=ctr, full=full)
    json.dump(meta, open(ck2, 'w'))
    log('原生帧缓存完成 %d 张 (%.0fs)' % (N, time.time() - t0))
    return blob, ctr, full, meta


# ============================ 分析 ============================
def geometry(meta):
    ok = [m for m in meta if m['ok']]
    log('---- 深度候选几何 ----')
    log('  找到候选的比例 %.3f （m1 窗内 %.3f / 再要求凸出地面 %.3f）'
        % (np.mean([m['area12'] > 0 or m['area1'] > 0 for m in ok]),
           np.mean([m['area1'] > 0 for m in ok]), np.mean([m['area12'] > 0 for m in ok])))
    log('  %-6s %5s %8s %8s %8s %8s' % ('距离', 'n', 'm1面积', 'm12面积', '等效边长', '1/d²预测比'))
    base = None
    for _, _, nm in BUCKETS:
        a = [m for m in ok if m['bucket'] == nm and m['area12'] > 0]
        if not a:
            continue
        ar = np.median([m['area12'] for m in a])
        dm = np.median([m['dist'] for m in a])
        pred = '基准' if base is None else '%.2f' % ((base / dm) ** 2)
        if base is None:
            base = dm
        log('  %-6s %5d %8.1f %8.1f %8.1f %8s' % (nm, len(a), np.median([m['area1'] for m in a]),
                                                  ar, np.sqrt(ar), pred))
    f_ok = [m for m in ok if m['cx'] > 0]
    if len(f_ok) > 30:
        u = np.array([m['cx'] - G / 2 for m in f_ok])
        b = np.radians(np.array([m['bear'] for m in f_ok]))
        for nm, x in [('tan 投影(正确)', np.tan(b)), ('线性映射(v8)', b)]:
            f = float((u * x).sum() / (x ** 2).sum())
            r = float(np.corrcoef(u, x)[0, 1])
            if nm.startswith('tan'):
                log('  相机标定 %s: u-320 = %.1f * %s  相关 r=%.3f  -> 水平FOV %.1f°'
                    % (nm, f, 'tan(bear)', r, np.degrees(2 * np.arctan(G / 2 / f))))
            else:
                log('  对比 %s: u-320 = %.1f * bear(rad)  相关 r=%.3f' % (nm, f, r))


def main():
    tab = imogs_table()
    eps = json.load(open(CACHE + '/ep_index.json'))
    plan = build_plan(eps, tab)
    blob, ctr, full, meta = build_frames(eps, plan)
    geometry(meta)
    man, names, FEAT, noun, CLS, C2I = load_ref()
    idt = [n for n in names if 'ID_TRAINS' in man[n]['splits']]
    rng = np.random.RandomState(0)
    by = {}
    for n in idt:
        by.setdefault(noun[n], []).append(n)
    TRv, VAv = [], []
    for c, ns in by.items():
        ns = sorted(ns)
        rng.shuffle(ns)
        k = max(0, int(round(len(ns) * 0.2))) if len(ns) > 1 else 0
        VAv += ns[:k]
        TRv += ns[k:]
    IDX = {n: i for i, n in enumerate(names)}
    Y = np.array([C2I.get(noun[n], -1) for n in names])
    tri = np.array([IDX[n] for n in TRv])
    vai = np.array([IDX[n] for n in VAv])
    head = fit_head(FEAT[tri], Y[tri], len(CLS))
    with torch.no_grad():
        m = Y[vai] >= 0
        rv = topk(head(F.normalize(FEAT[vai][torch.tensor(m, device=dev)], dim=1)), Y[vai][m])
    log('自检：参考图 val(实例未见) top1 %.3f top5 %.3f  [阶段2 同口径为 0.806]' % (rv[1], rv[5]))

    use = [i for i, m in enumerate(meta) if m['ok'] and m['obj'] in IDX and C2I.get(m['noun'], -1) >= 0]
    log('参与评测 %d 帧（目标实例在参考图集内）' % len(use))
    dino = AutoModel.from_pretrained('facebook/dinov2-base').to(dev).eval()
    FZ = {}
    for nm, arr in [('blob(深度候选)', blob), ('ctr(中心同尺寸)', ctr), ('full(整幅)', full)]:
        FZ[nm] = F.normalize(dino_feat(dino, arr[use]), dim=1)
        log('  特征就绪 %s %s' % (nm, tuple(FZ[nm].shape)))
    y = np.array([C2I[meta[i]['noun']] for i in use])
    log('---- 识别结果（按切口方式）----')
    for nm, Z in FZ.items():
        with torch.no_grad():
            r = topk(head(Z), y)
        log('  %-16s top1 %.3f top5 %.3f' % (nm, r[1], r[5]))
    log('---- 关键：按"目标在 640 图上的等效边长"分箱（blob 切口）----')
    px = np.array([meta[i]['px'] for i in use])
    Zb = FZ['blob(深度候选)']
    with torch.no_grad():
        lb = head(Zb).topk(5, dim=1).indices.cpu().numpy()
    for lo, hi, nm in SZBINS:
        m = (px >= lo) & (px < hi)
        if m.sum() < 10:
            continue
        t1 = float((lb[m, 0] == y[m]).mean())
        t5 = float((lb[m] == y[m, None]).any(1).mean())
        log('  %-8s n=%4d top1 %.3f top5 %.3f' % (nm, int(m.sum()), t1, t5))
    log('---- 按距离分箱（blob vs 中心对照）----')
    with torch.no_grad():
        lc = head(FZ['ctr(中心同尺寸)']).topk(1, dim=1).indices.cpu().numpy().ravel()
        lf = head(FZ['full(整幅)']).topk(1, dim=1).indices.cpu().numpy().ravel()
    for _, _, nm in BUCKETS:
        m = np.array([meta[i]['bucket'] == nm for i in use])
        if m.sum() < 10:
            continue
        log('  %-6s n=%4d blob %.3f  ctr %.3f  full %.3f' % (
            nm, int(m.sum()), float((lb[m, 0] == y[m]).mean()),
            float((lc[m] == y[m]).mean()), float((lf[m] == y[m]).mean())))
    log('（chance %.2f%%；阶段2 在 224 上的 gaze 是 0.100 / off45 0.094）' % (100.0 / len(CLS)))


if __name__ == '__main__':
    main()
