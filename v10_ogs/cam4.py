"""4 路相机 [front,left,right,down] 识别对比：目标该往哪路看？
==============================================================================
对齐已确认：part_XXXXX.json 的 offset/n == meta 行布局，category 就是名词，
goal 是目标三维坐标。1850 个 episode / 85074 帧，40 类名词。
评测两套：
  · 全量头（与之前 0.10/0.16 可比）
  · 实例不重叠头（把实拍帧里出现过的参考图实例从训练集中剔除）——干净数字
按方位角分箱，检验左右相机在目标偏侧（|bear|>45，front 看不见）时是否接管。
"""
import os
import sys
import json
import glob
import numpy as np
import h5py
import torch
import torch.nn.functional as F
from transformers import AutoModel

sys.path.insert(0, '/villa/lct25-srt/lewm-7versions/v10_ogs')
from native_probe import load_ref, fit_head, topk, dino_feat, log, CACHE, dev

PARTS = '/villa/lct25-srt/lewm_versions/lewm_github/v8/data/nav_rgbd/parts'
CAMS = ['front', 'left', 'right', 'down']
DB = [(0, 2, '<2m'), (2, 5, '2-5m'), (5, 10, '5-10m'), (10, 20, '10-20m'), (20, 1e9, '>20m')]
AB = [(-180, -90, '左后'), (-90, -45, '左'), (-45, 45, '正前'), (45, 90, '右'), (90, 180, '右后')]
NPER = 3


def yaw_of(q):
    x, y, z, w = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def collect():
    """遍历分片，采样帧并算 4 路特征"""
    ck = CACHE + '/cam4_feats.npz'
    if os.path.exists(ck) and os.path.exists(CACHE + '/cam4_meta.json'):
        z = np.load(ck, allow_pickle=True)
        log('载入 4 路特征缓存')
        return {c: z[c] for c in CAMS}, json.load(open(CACHE + '/cam4_meta.json'))
    dino = AutoModel.from_pretrained('facebook/dinov2-base').to(dev).eval()
    acc = {c: [] for c in CAMS}
    meta = []
    for si, jf in enumerate(sorted(glob.glob(PARTS + '/part_*.json'))):
        eps = json.load(open(jf))
        sh = jf.replace('.json', '_rgb.h5')
        mf = jf.replace('.json', '_meta.npz')
        try:
            z = np.load(mf, allow_pickle=True)
            m_pos, m_yaw = z['pos'], z['yaw']
        except Exception as ex:
            log('  分片 %d meta 失败 %s' % (si, ex))
            continue
        pick = []
        for x in eps:
            g = np.asarray(x['goal'], float)
            rows = list(range(x['offset'], x['offset'] + x['n']))
            if not rows:
                continue
            for fr in np.linspace(0, len(rows) - 1, min(NPER, len(rows))).astype(int):
                r = rows[fr]
                p = m_pos[r]
                d = g - p
                dist = float(np.linalg.norm(d))
                dh = float(np.hypot(d[0], d[1]))
                dep = float(np.degrees(np.arctan2(d[2], max(dh, 1e-6))))
                bear = float(np.degrees((np.arctan2(d[1], d[0]) - yaw_of([0, 0, np.sin(m_yaw[r] / 2), np.cos(m_yaw[r] / 2)]) + np.pi) % (2 * np.pi) - np.pi))
                pick.append((r, x['category'], x['goal_object'], dist, bear, dep, x['split'], x['map'], x['name']))
        if not pick:
            continue
        with h5py.File(sh, 'r') as f:
            idx = sorted({p[0] for p in pick})
            arr = f['rgb'][idx]
        order = {r: n for n, r in enumerate(idx)}
        for ci, c in enumerate(CAMS):
            view = np.stack([arr[order[p[0]], ci].transpose(1, 2, 0) for p in pick])
            acc[c].append(dino_feat(dino, view).cpu().numpy())
        meta += [dict(row=p[0], cat=p[1], obj=p[2], dist=p[3], bear=p[4], dep=p[5],
                      split=p[6], map=p[7], name=p[8]) for p in pick]
        if (si + 1) % 15 == 0:
            log('  分片 %d/74 累计 %d 帧' % (si + 1, len(meta)))
    out = {c: np.concatenate(acc[c]) for c in CAMS}
    np.savez(ck, **out)
    json.dump(meta, open(CACHE + '/cam4_meta.json', 'w'))
    return out, meta


def build_head(man, names, FEAT, noun, C2I, drop_objs=None):
    idt = [n for n in names if 'ID_TRAINS' in man[n]['splits'] and (drop_objs is None or n not in drop_objs)]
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
    C2I2 = {c: i for i, c in enumerate(CLS)}
    IDX = {n: i for i, n in enumerate(names)}
    Y = np.array([C2I2.get(noun[n], -1) for n in names])
    tri = np.array([IDX[n] for n in TR])
    vai = np.array([IDX[n] for n in VA])
    head = fit_head(FEAT[tri], Y[tri], len(CLS))
    vm = Y[vai] >= 0
    with torch.no_grad():
        rv = topk(head(F.normalize(FEAT[vai][torch.tensor(vm, device=dev)], dim=1)), Y[vai][vm])
    return head, CLS, C2I2, len(TR), len(VA), rv, set(idt)


def main():
    man, names, FEAT, noun, CLS0, C2I0 = load_ref()
    FZ, meta = collect()
    labs = np.array([m['cat'] for m in meta])
    dist = np.array([m['dist'] for m in meta])
    bear = np.array([m['bear'] for m in meta])
    objs = sorted({m['obj'] for m in meta})
    log('采样 %d 帧，目标物件 %d 个，其中是参考图实例名的 %d 个'
        % (len(meta), len(objs), sum(1 for o in objs if o in man)))

    for tag, drop in [('全量头', None), ('实例不重叠头', set(objs))]:
        head, CLS, C2I, ntr, nva, rv, idt = build_head(man, names, FEAT, noun, C2I0, drop)
        keep = np.array([c in C2I for c in labs])
        y = np.array([C2I[c] for c in labs[keep]])
        log('---- %s：train %d 实例 / val %d，名词 %d，val top1 %.3f；评测 %d 帧（chance %.2f%%）'
            % (tag, ntr, nva, len(CLS), rv[1], keep.sum(), 100.0 / len(CLS)))
        res = {}
        for c in CAMS:
            Z = F.normalize(torch.tensor(FZ[c][keep], device=dev), dim=1)
            with torch.no_grad():
                lg = head(Z)
                r = topk(lg, y)
                res[c] = lg.topk(1, dim=1).indices.cpu().numpy().ravel()
            log('   %-6s top1 %.3f top5 %.3f' % (c, r[1], r[5]))
        anyt = np.zeros(len(y), bool)
        for c in CAMS:
            anyt |= (res[c] == y)
        log('   4 路任意一路命中（上界）: %.3f' % anyt.mean())
        d2, b2 = dist[keep], bear[keep]
        log('   %-7s %5s   %s' % ('距离', 'n', '  '.join('%-6s' % c for c in CAMS)))
        for lo, hi, nm in DB:
            m = (d2 >= lo) & (d2 < hi)
            if m.sum() < 10:
                continue
            log('   %-7s %5d   %s' % (nm, int(m.sum()),
                                      '  '.join('%.3f ' % (res[c][m] == y[m]).mean() for c in CAMS)))
        log('   %-9s %5s   %s' % ('方位角', 'n', '  '.join('%-6s' % c for c in CAMS)))
        for lo, hi, nm in AB:
            m = (b2 >= lo) & (b2 < hi)
            if m.sum() < 10:
                continue
            log('   %-9s %5d   %s' % (nm, int(m.sum()),
                                      '  '.join('%.3f ' % (res[c][m] == y[m]).mean() for c in CAMS)))


if __name__ == '__main__':
    main()
