"""完整链路验证：深度候选检测 → RGB patch → 跨episode实拍参考库识别 → 挑出目标。

在同一批 nav640 数据上自洽完成（txt 作目标身份，79类）：
  参考库：每个 txt 用【其他 episode】的深度 blob RGB patch 特征平均（留一）
  测试帧：深度通用检测出 ~23 个候选 → 每个候选切 RGB patch → 提特征
           → 与该帧目标 txt 的参考 prototype 比相似 → 候选间排序
  评估：真值目标是否在候选里（召回）、目标候选相似度是否排第一（top1）、top3

纯诊断：参考 prototype 用真值 txt（=已知找什么），评估的是"给定目标，能否从候选中认出它"。

用法：python fullchain.py [每分片采样帧数]
"""
import os
import sys
import glob
import time
import json

import numpy as np
import torch
import torch.nn.functional as F
import h5py
from scipy import ndimage
from PIL import Image
from transformers import AutoModel

sys.path.insert(0, '/villa/lct25-srt/lewm-7versions/v10_ogs')
from native_probe import log, pre, dev

NAV = '/villa/lct25-srt/nav640/parts'
CACHE = '/villa/lct25-srt/lewm-7versions/v10_ogs/cache'
SAMPLE = int(sys.argv[1]) if len(sys.argv) > 1 else 8


def row_ground(dep):
    valid = dep > 0.3
    with np.errstate(all='ignore'):
        row = np.nanmedian(np.where(valid, dep, np.nan), axis=1)
    idx = np.where(np.isfinite(row))[0]
    if len(idx) > 10:
        row = np.interp(np.arange(dep.shape[0]), idx, row[idx])
    else:
        row = np.full(dep.shape[0], np.nanmedian(dep[valid]) if valid.any() else 0)
    return row


def detect(dep, min_area=20):
    valid = dep > 0.3
    row = row_ground(dep)
    protrude = valid & (dep < 0.88 * row[:, None])
    lab, n = ndimage.label(protrude, structure=np.ones((3, 3), int))
    out = []
    for c in range(1, n + 1):
        ys, xs = np.where(lab == c)
        if len(ys) < min_area:
            continue
        out.append((float(ys.mean()), float(xs.mean()), len(ys),
                    int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()),
                    float(np.median(dep[lab == c]))))
    return out


def gt_center(dep, d):
    valid = dep > 0.3; tol = max(0.6, 0.12 * d); row = row_ground(dep)
    m = valid & (np.abs(dep - d) < tol) & (dep < 0.88 * row[:, None])
    lab, n = ndimage.label(m, structure=np.ones((3, 3), int))
    if n == 0:
        return None
    sz = np.bincount(lab.ravel()); sz[0] = 0; k = int(sz.argmax())
    if sz[k] < 16:
        return None
    ys, xs = np.where(lab == k)
    return float(ys.mean()), float(xs.mean()), (int(ys.min()), int(ys.max()),
                                                int(xs.min()), int(xs.max()))


def crop_patch(rgb, cy, cx, dep_val, bbox=None, pad_ratio=0.15):
    """裁目标patch：优先用精确bbox；否则按中心+自适应小窗。深度320→RGB640坐标×2。"""
    h, w = rgb.shape[:2]
    if bbox is not None:
        y0d, y1d, x0d, x1d = bbox
        bh, bw = y1d - y0d + 1, x1d - x0d + 1
        pad = int(max(bh, bw) * pad_ratio) + 4
        x0 = max(0, (x0d - pad) * 2); x1 = min(w, (x1d + pad + 1) * 2)
        y0 = max(0, (y0d - pad) * 2); y1 = min(h, (y1d + pad + 1) * 2)
    else:
        side = int(np.clip(80.0 / max(dep_val, 0.5), 16, 80))
        x0, y0 = int(cx * 2 - side), int(cy * 2 - side)
        x1, y1 = int(cx * 2 + side), int(cy * 2 + side)
        x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        x1, y1, x0, y0 = min(w, x0 + 16), min(h, y0 + 16), max(0, x0), max(0, y0)
    p = rgb[y0:y1, x0:x1]
    return np.asarray(Image.fromarray(p).resize((224, 224), Image.BILINEAR), np.uint8)


def main():
    t0 = time.time()
    files = sorted(glob.glob(NAV + '/part_*_depth.h5'))
    rng = np.random.RandomState(0)

    # ---- 1) 采样帧，收集每帧：目标txt、深度blob参考patch、所有候选patch ----
    records = []   # dict(txt, ep, ref_patch, cand_patches, gt_matched_idx)
    for fi, f in enumerate(files):
        zb = np.load(f.replace('_depth.h5', '_meta.npz'), allow_pickle=True)
        vis = np.where(np.asarray(zb['gt_visible']) == 1)[0]
        sel = rng.choice(vis, min(SAMPLE, len(vis)), replace=False)
        hd = h5py.File(f, 'r'); hr = h5py.File(f.replace('_depth.h5', '_rgb.h5'), 'r')
        dep_arr, rgb_arr = hd['depth'], hr['rgb']
        for i in sel:
            d = float(zb['gt_dist'][i])
            if d > 20 or d < 0.5:
                continue
            dep = np.asarray(dep_arr[i, 0], np.float32)
            rgb = np.asarray(rgb_arr[i, 0], np.uint8)
            if rgb.ndim == 3 and rgb.shape[0] == 3:   # CHW -> HWC
                rgb = rgb.transpose(1, 2, 0)
            if rgb.shape[:2] != (640, 640):
                rgb = np.asarray(Image.fromarray(rgb).resize((640, 640), Image.BILINEAR))
            gt = gt_center(dep, d)
            cands = detect(dep)
            if gt is None or len(cands) == 0:
                continue
            gy, gx, gbox = gt
            ref_patch = crop_patch(rgb, gy, gx, d, bbox=gbox)
            cp = [crop_patch(rgb, c[0], c[1], c[7],
                             bbox=(c[3], c[4], c[5], c[6])) for c in cands]
            # 真值匹配到最近的候选（按中心距离）
            gi, best = -1, 1e9
            for k, c in enumerate(cands):
                dist = ((c[0] - gy)**2 + (c[1] - gx)**2) ** 0.5
                if dist < best:
                    best, gi = dist, k
            if best > 20:   # 真值离所有候选都太远，放弃
                continue
            records.append(dict(txt=int(zb['txt'][i]), ep=int(zb['ep'][i]),
                                ref=ref_patch, cands=cp, gi=gi))
        hd.close(); hr.close()
        if (fi + 1) % 20 == 0:
            log('采样 %d/%d 分片 (%.0fs)' % (fi + 1, len(files), time.time() - t0))

    log('采集 %d 帧，平均每帧 %.0f 候选' % (len(records), np.mean([len(r['cands']) for r in records])))

    # ---- 2) 提取所有 patch 特征（参考 + 候选）----
    dino = AutoModel.from_pretrained('facebook/dinov2-base').to(dev).eval()
    all_patches = []
    for r in records:
        r['refpos'] = len(all_patches)
        all_patches.append(r['ref'])
        r['cand_pos'] = list(range(len(all_patches), len(all_patches) + len(r['cands'])))
        all_patches.extend(r['cands'])
    X = np.stack(all_patches)
    log('提取特征 %d 个 patch (%.0fs)' % (len(X), time.time() - t0))
    with torch.no_grad():
        from native_probe import dino_feat
        FX = F.normalize(dino_feat(dino, X, bs=64), dim=1).cpu().numpy()

    # ---- 3) 每个txt的参考prototype（跨episode留一）----
    bytxt = {}
    for k, r in enumerate(records):
        bytxt.setdefault(r['txt'], []).append(k)
    log('目标类别(txt) %d' % len(bytxt))

    # ---- 4) 评估：候选识别 ----
    pos = 0
    refpos = 0
    ranks = []
    top1 = top3 = 0
    evaluated = 0
    for k, r in enumerate(records):
        if r['gi'] < 0:
            continue    # 真值没被候选覆盖
        peers = [q for q in bytxt[r['txt']] if records[q]['ep'] != r['ep']]
        if not peers:
            continue
        # 参考 prototype
        proto = FX[[records[q]['refpos'] for q in peers]].mean(0)
        proto = proto / (np.linalg.norm(proto) + 1e-8)
        # 该帧所有候选特征
        cs = r['cand_pos']
        sims = FX[cs] @ proto
        rank = int((sims > sims[r['gi']]).sum())
        ranks.append(rank)
        top1 += (rank == 0); top3 += (rank < 3)
        evaluated += 1
    log('---- 候选识别结果 ----')
    log('  可评估帧 %d' % evaluated)
    log('  top1 %.3f  top3 %.3f  中位排名 %.1f / ~23候选'
        % (top1 / max(evaluated, 1), top3 / max(evaluated, 1), np.median(ranks) if ranks else -1))

    np.savez(CACHE + '/fullchain.npz',
             n=len(records), evaluated=evaluated,
             top1=top1 / max(evaluated, 1), top3=top3 / max(evaluated, 1),
             ranks=np.array(ranks))
    log('总耗时 %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
