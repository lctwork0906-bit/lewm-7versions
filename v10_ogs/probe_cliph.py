"""复现官方 CLIP-H 的"看目标"机制，并做 文本 vs 参考图 的 head-to-head
==============================================================================
官方 UE_EXE/AerialDojo-CLIPH-Public/AerialDojo/policies/cliph.py 的做法：
  4 路相机 [front,left,right,down] 各算一次 图文相似度，
  朝最像的那一路飞（front->MoveForward, left->MoveLeft, right->MoveRight, down->MoveDown），
  最高分 >= stop_threshold(0.30) 就 Stop。
本脚本用我们的 nav_rgbd 数据（h5 里 4 路相机一直都在，我们此前只用过 front）测这个机制：
  对每一帧，看 4 路里哪一路和目标的 description 最像，然后和真值方位比。
  同时对比三种"说明书"：富描述文本 / 光名词 / 参考图（ImageOGS）。
指标都按 8 个方位 × 5 个距离桶分层采样，并额外按自然频率重加权（避免分层把基线改掉）。
用法：python probe_cliph.py [每格帧数]
"""
import os
import sys
import json
import glob
import time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = '/villa/lct25-srt/lewm-7versions/v10_ogs'
CACHE = ROOT + '/cache'
DATA = '/villa/lct25-srt/lewm_versions/lewm_github/v8/data/nav_rgbd'
CAMS = ['front', 'left', 'right', 'down']
DB = [(0, 2, '<2m'), (2, 5, '2-5m'), (5, 10, '5-10m'), (10, 20, '10-20m'), (20, 1e9, '>20m')]
NBIN, NCAM = 8, 4
CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 60
dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
# 方位 bin: 0=[-180,-135) ... 3=[-45,0) 4=[0,45) ... 7=[135,180)
FRONT_B, LEFT_B, RIGHT_B, BACK_B = (3, 4), (5, 6), (1, 2), (0, 7)


def log(*a):
    print('[cliph]', *a, flush=True)


# ---------------- 分层采样 ----------------
def collect(split='test', part_n=67):
    frames = []
    counts = np.zeros((NBIN, len(DB)), np.int64)
    for pf in sorted(glob.glob(DATA + '/parts/part_*.json'))[:part_n]:
        p = os.path.basename(pf)[:-5]
        m = np.load(DATA + '/parts/' + p + '_meta.npz')
        off = 0
        for e in json.load(open(pf)):
            n = e['n']
            if e['split'] == split:
                sl = slice(off, off + n)
                d = m['gt_dist'][sl]
                be = np.degrees(np.arctan2(m['gt_sin'][sl], m['gt_cos'][sl]))
                vis = m['gt_visible'][sl] > 0
                for i in range(n):
                    b = int(min(NBIN - 1, max(0, np.floor((be[i] + 180) / 45.0))))
                    db = int(np.searchsorted([x[1] for x in DB], d[i]))
                    counts[b, db] += 1
                    frames.append((b, db, p, off + i, float(d[i]), float(be[i]),
                                   int(vis[i]), e.get('description'), e.get('category'),
                                   e['goal_object'], e.get('map')))
            off += n
    return frames, counts


def stratified(frames, cap=CAP):
    """每格均匀取 cap 帧"""
    cell = {}
    for f in frames:
        cell.setdefault((f[0], f[1]), []).append(f)
    out = []
    for k, v in sorted(cell.items()):
        idx = np.linspace(0, len(v) - 1, min(cap, len(v))).astype(int)
        out += [v[i] for i in idx]
    return out


def read_imgs(frames):
    """返回 (N,4,3,224,224)；采样是确定性的，缓存一次后面秒开"""
    import h5py
    ck = CACHE + '/cliph_img_%d.npy' % len(frames)
    if os.path.exists(ck):
        return np.load(ck)
    out = np.zeros((len(frames), NCAM, 3, 224, 224), np.uint8)
    byp = {}
    for i, f in enumerate(frames):
        byp.setdefault(f[2], []).append((f[3], i))
    for p, lst in byp.items():
        lst.sort()
        rn = np.array([x[0] for x in lst]); ds = [x[1] for x in lst]
        f5 = h5py.File(DATA + '/parts/' + p + '_rgb.h5', 'r')['rgb']
        for c in range(NCAM):
            for k in range(0, len(rn), 128):
                out[ds[k:k + 128], c] = f5[rn[k:k + 128], c]
        f5.file.close()
    np.save(ck, out)
    return out


# ---------------- 三种"说明书" ----------------
def clip_scores(IMG, frames, models):
    """返回 dict: 方法名 -> (N,4) 相似度"""
    clip, cp = models['clip'], models['cp']
    N = len(frames)
    out = {}
    # 1) 文本：富描述
    descs = sorted({f[7] for f in frames})
    d2i = {d: i for i, d in enumerate(descs)}
    with torch.no_grad():
        tx = F.normalize(clip.get_text_features(**cp(
            text=descs, return_tensors='pt', padding=True, truncation=True, max_length=77).to(dev)), dim=1)
    cat2i = {}
    cats = sorted({f[8] for f in frames})
    with torch.no_grad():
        tx2 = F.normalize(clip.get_text_features(**cp(
            text=['a photo of a %s.' % c for c in cats], return_tensors='pt',
            padding=True, truncation=True).to(dev)), dim=1)
    # 2) 参考图
    from PIL import Image
    n2p = json.load(open(CACHE + '/name2paths.json'))
    names = json.load(open(CACHE + '/manifest.json'))
    objs = sorted({f[9] for f in frames if f[9] in n2p})
    missing = len({f[9] for f in frames}) - len(objs)
    rfeat = {}
    for i in range(0, len(objs), 64):
        pil = [Image.open(n2p[o][0]).convert('RGB') for o in objs[i:i + 64]]
        with torch.no_grad():
            z = F.normalize(clip.get_image_features(**cp(images=pil, return_tensors='pt').to(dev)), dim=1)
        for k, o in enumerate(objs[i:i + 64]):
            rfeat[o] = z[k]
    log('参考图命中 %d 个目标物，缺 %d 个' % (len(objs), missing))
    # 3) 4 路相机图像特征
    IF = torch.zeros(N, NCAM, tx.shape[1], device=dev)
    t0 = time.time()
    for i in range(0, N, 32):
        m = min(32, N - i)
        pil = []
        for c in range(NCAM):
            for j in range(i, i + m):
                pil.append(Image.fromarray(IMG[j, c].transpose(1, 2, 0)))
        with torch.no_grad():
            z = F.normalize(clip.get_image_features(**cp(images=pil, return_tensors='pt').to(dev)), dim=1)
        for c in range(NCAM):
            IF[i:i + m, c] = z[c * m:(c + 1) * m]
        if (i // 32) % 20 == 0:
            log('  编码 %d/%d 帧 (%.0fs)' % (i, N, time.time() - t0))
    td = tx[[d2i[f[7]] for f in frames]]
    tn = tx2[[cats.index(f[8]) for f in frames]]
    out['富描述文本'] = torch.einsum('nd,ncd->nc', td, IF).cpu().numpy()
    out['光名词'] = torch.einsum('nd,ncd->nc', tn, IF).cpu().numpy()
    S = np.full((N, NCAM), -9.0, np.float32)
    for i, f in enumerate(frames):
        if f[9] in rfeat:
            S[i] = (IF[i] @ rfeat[f[9]]).cpu().numpy()
    out['参考图'] = S
    # 空对照：拿别的物体的参考图（分布应与方向无关）
    oa = sorted(rfeat)
    rng = np.random.RandomState(0)
    Ssh = np.full((N, NCAM), -9.0, np.float32)
    for i, f in enumerate(frames):
        k = int(rng.randint(len(oa)))
        if oa[k] == f[9] and len(oa) > 1:
            k = (k + 1) % len(oa)
        Ssh[i] = (IF[i] @ rfeat[oa[k]]).cpu().numpy()
    out['参考图(打乱空对照)'] = Ssh
    return out, IF


# ---------------- 指标 ----------------
def gt3(bear):
    """真值方向: 0=front 1=left 2=right (约定A: +方位角=左侧)"""
    b = min(NBIN - 1, max(0, int(np.floor((bear + 180) / 45))))
    if b in FRONT_B:
        return 0
    if b in LEFT_B:
        return 1
    if b in RIGHT_B:
        return 2
    return -1


def report(name, S, frames, counts):
    """S: (N,4) 相似度，列序 [front,left,right,down]"""
    N = len(frames)
    valid = S[:, 0] > -8                          # 参考图缺失的帧不要
    arg = S[:, :3].argmax(1)                      # 只在 3 路水平相机里选
    arg4 = S.argmax(1)
    wacc, wsum = 0.0, 0.0
    per = {}
    for b in range(NBIN):
        for db in range(len(DB)):
            ii = [i for i, f in enumerate(frames) if f[0] == b and f[1] == db and valid[i]]
            if not ii:
                continue
            g = [gt3(frames[i][5]) for i in ii]
            ok = [arg[i] == g[k] for k, i in enumerate(ii) if g[k] >= 0]
            if not ok:
                continue
            a = np.mean(ok)
            per[(b, db)] = a
            w = counts[b, db]
            wacc += a * w; wsum += w
    # 自然频率重加权 + 分层均值
    nat = wacc / max(1, wsum)
    bal = np.mean(list(per.values())) if per else float('nan')
    # 前/后二分（与左右约定无关）
    f_same = [i for i, f in enumerate(frames) if f[0] in FRONT_B and valid[i]]
    b_same = [i for i, f in enumerate(frames) if f[0] in BACK_B and valid[i]]
    p_front_when_front = np.mean([arg[i] == 0 for i in f_same]) if f_same else float('nan')
    p_front_when_back = np.mean([arg[i] == 0 for i in b_same]) if b_same else float('nan')
    # 左/右二分：两种约定取优（1 bit 歧义）
    lr = [i for i, f in enumerate(frames) if gt3(f[5]) in (1, 2) and S[i, 0] != -9]
    lr_acc = float('nan')
    if lr:
        lr_acc = max(np.mean([arg[i] == gt3(frames[i][5]) for i in lr]),
                     np.mean([arg[i] == (3 - gt3(frames[i][5])) for i in lr]))
    # 停：max 相似度
    mx = S.max(1)
    near = [i for i, f in enumerate(frames) if f[4] < 5 and S[i, 0] != -9]
    far = [i for i, f in enumerate(frames) if f[4] >= 5 and S[i, 0] != -9]
    log('--- %s ---' % name)
    log('  天然分布3选1准确率 %.3f   分层均值 %.3f   (随机 0.333，一律选front %.3f)'
        % (nat, bal, np.mean([f[0] in FRONT_B for f in frames])))
    log('  目标在前方(|方位|<45)时选 front %.3f ; 在后方时仍选 front %.3f'
        % (p_front_when_front, p_front_when_back))
    log('  左右二分准确率(两种约定取优) %.3f  (随机 0.500, n=%d)' % (lr_acc, len(lr)))
    log('  选各路相机的比例 front %.3f left %.3f right %.3f down %.3f'
        % tuple(np.mean([arg4[i] == c for i in range(N) if valid[i]]) for c in range(4)))
    log('  选 down 的比例: 目标<2m %.3f ; >10m %.3f'
        % (np.mean([arg4[i] == 3 for i, f in enumerate(frames) if f[4] < 2 and valid[i]]),
           np.mean([arg4[i] == 3 for i, f in enumerate(frames) if f[4] > 10 and valid[i]])))
    if near and far:
        log('  最高相似度: 近(<5m) 均值 %.3f 中位 %.3f | 远(>=5m) 均值 %.3f 中位 %.3f'
            % (mx[near].mean(), np.median(mx[near]), mx[far].mean(), np.median(mx[far])))
        auc = np.mean([(mx[i] > mx[j]) + 0.5 * (mx[i] == mx[j]) for i in near for j in far[::max(1, len(far) // 300)]])
        log('  "相似度>=阈值即停" 判别近/远的 AUC %.3f ; >=0.30 的召回 %.3f 误报 %.3f'
            % (auc, np.mean(mx[near] >= 0.30), np.mean(mx[far] >= 0.30)))
    # 分距离
    row = []
    for db in range(len(DB)):
        ii = [i for i, f in enumerate(frames) if f[1] == db]
        g = [gt3(frames[i][5]) for i in ii]
        ok = [arg[i] == g[k] for k, i in enumerate(ii) if g[k] >= 0]
        row.append('%.3f' % np.mean(ok) if ok else '  -  ')
    log('  分距离(天然分布)  ' + '  '.join('%s:%s' % (DB[k][2], row[k]) for k in range(len(DB))))
    return dict(nat=nat, bal=bal, lr=lr_acc, pf=p_front_when_front, pb=p_front_when_back)


def main():
    from transformers import CLIPModel, CLIPProcessor
    log('采样...')
    t0 = time.time()
    frames_all, counts = collect('test', 67)
    log('test 共 %d 帧，用时 %.0fs' % (len(frames_all), time.time() - t0))
    fr = stratified(frames_all)
    log('分层采样 %d 帧（8方位×5距离，每格<=%d）' % (len(fr), CAP))
    t0 = time.time()
    IMG = read_imgs(fr)
    log('读 4 路相机 %s 用时 %.0fs' % (IMG.shape, time.time() - t0))
    log('4 路相机相似度里各相机与"目标在前方"的原始相关（不依赖约定）:')
    clip = CLIPModel.from_pretrained('openai/clip-vit-base-patch16').to(dev).eval()
    cp = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch16')
    S, IF = clip_scores(IMG, fr, dict(clip=clip, cp=cp))
    res = {}
    for k, v in S.items():
        res[k] = report(k, v.astype(np.float64), fr, counts)
    log('======== 汇总：3 选 1（天然分布）========')
    for k, v in res.items():
        log('  %-14s %.3f   左右二分 %.3f   前/后: %.3f vs %.3f' % (k, v['nat'], v['lr'], v['pf'], v['pb']))
    # 正对照：把真值相机强行加 2.0，验证度量代码本身能测出真信号
    Sor = np.array(S['富描述文本'], np.float64)
    for i, f in enumerate(fr):
        g = gt3(f[5])
        if g >= 0:
            Sor[i, g] += 2.0
    log('==== 正对照（真值相机 +2.0）应接近 1.000 ====')
    report('注入真值', Sor, fr, counts)


if __name__ == '__main__':
    main()
