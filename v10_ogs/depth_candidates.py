"""深度通用凸起检测：不依赖目标距离，找出画面所有凸出地面的候选物体。

部署思路：深度分割候选物体 → RGB patch → 实拍参考库识别 → 定位目标。
本脚本验证第一步：候选检测能否覆盖真值目标、候选数是否可控。

标注（仅评估用）：用 gt_dist 找真值目标在深度图的位置（find_blob）。
检测（不看gt_dist）：每行估地面深度，标记显著凸出的像素，连通块聚类。

输出统计：
  - 真值目标是否落在某个候选块内（召回）
  - 候选块数量分布
  - 真值目标在候选中的排名（按面积/显著性）

用法：python depth_candidates.py [每分片采样帧数]
"""
import os
import sys
import glob
import time
import json

import numpy as np
import h5py
from scipy import ndimage

NAV = '/villa/lct25-srt/nav640/parts'
SAMPLE = int(sys.argv[1]) if len(sys.argv) > 1 else 10   # 每分片采10帧 → 740帧


def row_ground(dep):
    """每行地面深度（中位数插值）。"""
    valid = dep > 0.3
    with np.errstate(all='ignore'):
        row = np.nanmedian(np.where(valid, dep, np.nan), axis=1)
    idx = np.where(np.isfinite(row))[0]
    if len(idx) > 10:
        row = np.interp(np.arange(dep.shape[0]), idx, row[idx])
    else:
        row = np.full(dep.shape[0], np.nanmedian(dep[valid]) if valid.any() else 0)
    return row


def detect_candidates(dep, min_area=20):
    """通用凸起检测：凸出地面 >12% 的像素，连通块。返回候选块列表。"""
    valid = dep > 0.3
    row = row_ground(dep)
    protrude = valid & (dep < 0.88 * row[:, None])
    lab, n = ndimage.label(protrude, structure=np.ones((3, 3), int))
    cands = []
    for c in range(1, n + 1):
        ys, xs = np.where(lab == c)
        if len(ys) < min_area:
            continue
        cands.append(dict(area=len(ys), cy=float(ys.mean()), cx=float(xs.mean()),
                          y0=int(ys.min()), y1=int(ys.max()),
                          x0=int(xs.min()), x1=int(xs.max()),
                          dep=float(np.median(dep[lab == c]))))
    return cands


def gt_center(dep, d):
    """标注：用 gt_dist 找真值目标中心（凸出地面+在目标距离窗内）。"""
    valid = dep > 0.3
    tol = max(0.6, 0.12 * d)
    row = row_ground(dep)
    m = valid & (np.abs(dep - d) < tol) & (dep < 0.88 * row[:, None])
    lab, n = ndimage.label(m, structure=np.ones((3, 3), int))
    if n == 0:
        return None
    sz = np.bincount(lab.ravel()); sz[0] = 0
    k = int(sz.argmax())
    if sz[k] < 16:
        return None
    ys, xs = np.where(lab == k)
    return float(ys.mean()), float(xs.mean()), int(sz[k])


def main():
    t0 = time.time()
    files = sorted(glob.glob(NAV + '/part_*_depth.h5'))
    rng = np.random.RandomState(0)
    stats = []
    for fi, f in enumerate(files):
        z = np.load(f.replace('_depth.h5', '_meta.npz'), allow_pickle=True)
        vis = np.where(np.asarray(z['gt_visible']) == 1)[0]
        dsel = rng.choice(vis, min(SAMPLE, len(vis)), replace=False)
        h = h5py.File(f, 'r')
        depth = h['depth']
        for i in dsel:
            d = float(z['gt_dist'][i])
            if d > 20 or d < 0.5:
                continue
            dep = np.asarray(depth[i, 0], np.float32)   # 前相机
            gt = gt_center(dep, d)
            if gt is None:
                continue
            cands = detect_candidates(dep)
            gy, gx, ga = gt
            # 真值是否落在某候选内
            hit = False
            for c in cands:
                pad = 3
                if (c['x0'] - pad <= gx <= c['x1'] + pad and
                        c['y0'] - pad <= gy <= c['y1'] + pad):
                    hit = True
                    break
            stats.append((hit, len(cands), ga, d))
        h.close()
        if (fi + 1) % 15 == 0:
            log('分片 %d/%d (%.0fs)' % (fi + 1, len(files), time.time() - t0))

    print('=== 深度通用凸起检测统计 (n=%d) ===' % len(stats))
    hits = np.array([s[0] for s in stats])
    nc = np.array([s[1] for s in stats])
    ga = np.array([s[2] for s in stats])
    dd = np.array([s[3] for s in stats])
    print('真值目标被候选覆盖(召回): %.3f' % hits.mean())
    print('候选块数量: 中位%.0f 均值%.1f 90分位%.0f 最大%d'
          % (np.median(nc), nc.mean(), np.percentile(nc, 90), nc.max()))
    print('真值目标面积(px@320): 中位%.0f' % np.median(ga))
    for lo, hi in [(0.5, 2), (2, 5), (5, 10), (10, 20)]:
        m = (dd >= lo) & (dd < hi)
        if m.sum() > 5:
            print('  %d-%dm: n=%d 召回%.3f 候选数中位%.0f'
                  % (lo, hi, m.sum(), hits[m].mean(), np.median(nc[m])))


def log(*a):
    print('[depth]', *a, flush=True)


if __name__ == '__main__':
    main()
