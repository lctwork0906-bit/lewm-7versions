"""监督式候选选择网络：从深度候选中挑出目标（核心方案）。

思路（针对"整图识别100%但局部14%"的诊断）：
  不孤立看候选patch，而是把【整图场景上下文】+【候选局部外观】+【候选位置/距离】
  一起喂给网络，端到端学会"在这个场景里，哪个候选是目标"。

数据：从 nav640 读 RGBD
  - 深度通用检测 → ~23个候选，每个有中心/框
  - 真值目标中心（gt_dist 找 blob）→ 匹配到最近候选 = 监督标签
  - 标注全程自动，无需人工
模型：每个候选算 score = MLP([候选CLS, 整图CLS, 位置(x,y,dep)])，候选间 softmax
划分：按 episode 80/20，防泄漏
评估：val top1 / top3（选中的候选是不是真值目标）

用法：python selectnet.py [每分片采样帧数] [epochs] [use_pos]
  use_pos=1 用位置(x,y,dep)；use_pos=0 位置置零（纯外观对照，检验位置捷径）
"""
import os
import sys
import glob
import time
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import h5py
from scipy import ndimage
from PIL import Image
from transformers import AutoModel

sys.path.insert(0, '/villa/lct25-srt/lewm-7versions/v10_ogs')
from native_probe import log, pre, dino_feat, dev

NAV = '/villa/lct25-srt/nav640/parts'
CACHE = '/villa/lct25-srt/lewm-7versions/v10_ogs/cache'
SAMPLE = int(sys.argv[1]) if len(sys.argv) > 1 else 8
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 40
USE_POS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
MAXC = 60   # 最大候选数（padding）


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
    valid = dep > 0.3; row = row_ground(dep)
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
    return float(ys.mean()), float(xs.mean())


def crop_patch(rgb, c):
    cy, cx, area, y0d, y1d, x0d, x1d, dep_val = c
    bh, bw = y1d - y0d + 1, x1d - x0d + 1
    pad = int(max(bh, bw) * 0.2) + 4
    x0 = max(0, (x0d - pad) * 2); x1 = min(640, (x1d + pad + 1) * 2)
    y0 = max(0, (y0d - pad) * 2); y1 = min(640, (y1d + pad + 1) * 2)
    if x1 <= x0 or y1 <= y0:
        return None
    return np.asarray(Image.fromarray(rgb[y0:y1, x0:x1]).resize((224, 224), Image.BILINEAR), np.uint8)


class SelectNet(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 2 + 3, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, 1))

    def forward(self, cand, scene, pos):
        # cand:(B,MAXC,768) scene:(B,768) pos:(B,MAXC,3)
        B, C, _ = cand.shape
        sc = scene.unsqueeze(1).expand(-1, C, -1)
        x = torch.cat([cand, sc, pos], dim=-1)
        return self.net(x).squeeze(-1)   # (B,MAXC)


def main():
    t0 = time.time()
    files = sorted(glob.glob(NAV + '/part_*_depth.h5'))
    rng = np.random.RandomState(0)
    records = []
    for fi, f in enumerate(files):
        zb = np.load(f.replace('_depth.h5', '_meta.npz'), allow_pickle=True)
        vis = np.where(np.asarray(zb['gt_visible']) == 1)[0]
        sel = rng.choice(vis, min(SAMPLE, len(vis)), replace=False)
        hd = h5py.File(f, 'r'); hr = h5py.File(f.replace('_depth.h5', '_rgb.h5'), 'r')
        for i in sel:
            d = float(zb['gt_dist'][i])
            if d > 20 or d < 0.5:
                continue
            dep = np.asarray(hd['depth'][i, 0], np.float32)
            rgb = np.asarray(hr['rgb'][i, 0], np.uint8)
            if rgb.ndim == 3 and rgb.shape[0] == 3:
                rgb = rgb.transpose(1, 2, 0)
            if rgb.shape[:2] != (640, 640):
                rgb = np.asarray(Image.fromarray(rgb).resize((640, 640), Image.BILINEAR))
            gt = gt_center(dep, d)
            cands = detect(dep)
            if gt is None or not cands:
                continue
            gy, gx = gt
            gi, best = -1, 1e9
            for k, c in enumerate(cands):
                dist = ((c[0] - gy)**2 + (c[1] - gx)**2) ** 0.5
                if dist < best:
                    best, gi = dist, k
            if best > 20:
                continue
            patches = []
            for c in cands[:MAXC]:
                p = crop_patch(rgb, c)
                patches.append(p if p is not None else np.zeros((224, 224, 3), np.uint8))
            if gi >= MAXC:
                continue
            records.append(dict(ep=int(zb['ep'][i]),
                                scene=np.asarray(Image.fromarray(rgb).resize((224, 224), Image.BILINEAR), np.uint8),
                                patches=patches,
                                pos=np.array([[c[1]/320, c[0]/320, min(c[7], 20)/20] for c in cands[:MAXC]], np.float32),
                                gi=gi, n=len(patches)))
        hd.close(); hr.close()
        if (fi + 1) % 20 == 0:
            log('采样 %d/%d 分片 (%.0fs)' % (fi + 1, len(files), time.time() - t0))

    N = len(records)
    log('采集 %d 帧，平均候选 %.0f' % (N, np.mean([r['n'] for r in records])))

    # 特征缓存（采样+提特征都贵，缓存后各对照实验秒级复用）
    cachefile = CACHE + '/selectnet_feat_%d.npz' % SAMPLE
    if os.path.exists(cachefile):
        log('载入特征缓存 %s' % os.path.basename(cachefile))
        cz = np.load(cachefile, allow_pickle=True)
        FS, FP = torch.tensor(cz['FS']), torch.tensor(cz['FP'])
        ep_arr, pos_arr, gi_arr, n_arr = cz['ep'], cz['pos'], cz['gi'], cz['n']
    else:
        dino = AutoModel.from_pretrained('facebook/dinov2-base').to(dev).eval()
        scenes = np.stack([r['scene'] for r in records])
        allp = np.concatenate([np.stack(r['patches']) for r in records])
        log('提特征：scene %d + patch %d (%.0fs)' % (N, len(allp), time.time() - t0))
        with torch.no_grad():
            FS = F.normalize(dino_feat(dino, scenes, bs=64), dim=1).cpu()
            FP = F.normalize(dino_feat(dino, allp, bs=64), dim=1).cpu()
        eps_arr = np.array([r['ep'] for r in records])
        pos_arr = np.stack([r['pos'] for r in records])
        gi_arr = np.array([r['gi'] for r in records])
        n_arr = np.array([r['n'] for r in records])
        np.savez(cachefile, FS=FS.numpy(), FP=FP.numpy(),
                 ep=eps_arr, pos=pos_arr, gi=gi_arr, n=n_arr)
        log('特征已缓存 %s' % os.path.basename(cachefile))
    # 用缓存的轻量 meta 重建 records 的划分所需字段
    records = [dict(ep=int(ep), pos=pos_arr[i], gi=int(gi), n=int(n))
               for i, (ep, gi, n) in enumerate(zip(ep_arr, gi_arr, n_arr))]
    log('开始组装 candF...')
    off = 0
    candF = []
    for r in records:
        n = r['n']
        block = FP[off:off + n]
        pad = torch.zeros(MAXC - n, 768)
        candF.append(torch.cat([block, pad], 0))
        off += n
    candF = torch.stack(candF)                       # (N,MAXC,768)
    log('candF 组装完成 %s' % str(candF.shape))
    posF = torch.zeros(N, MAXC, 3)
    mask = torch.zeros(N, MAXC, dtype=torch.bool)
    for i, r in enumerate(records):
        if USE_POS:
            posF[i, :r['n']] = torch.tensor(r['pos'])
        mask[i, :r['n']] = True
    log('USE_POS=%d（位置%s）' % (USE_POS, '启用' if USE_POS else '置零-纯外观'))
    y = torch.tensor([r['gi'] for r in records])

    # 按 episode 划分
    eps_u = np.unique([r['ep'] for r in records])
    rng.shuffle(eps_u)
    valeps = set(eps_u[:int(len(eps_u) * 0.2)])
    tr = np.array([i for i, r in enumerate(records) if r['ep'] not in valeps])
    va = np.array([i for i, r in enumerate(records) if r['ep'] in valeps])
    log('train %d val %d' % (len(tr), len(va)))

    model = SelectNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    FSd, Cd, Pd, Md, yd = [x.to(dev) for x in [FS, candF, posF, mask, y]]
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(tr)); tot = 0; correct = 0
        for s in range(0, len(perm), 64):
            b = tr[perm[s:s + 64]]
            logits = model(Cd[b], FSd[b], Pd[b]).masked_fill(~Md[b], -1e4)
            loss = F.cross_entropy(logits, yd[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
            correct += (logits.argmax(1) == yd[b]).sum().item()
        if (ep + 1) % 5 == 0 or ep == 0:
            model.eval()
            with torch.no_grad():
                vl = model(Cd[va], FSd[va], Pd[va]).masked_fill(~Md[va], -1e4)
            pred = vl.argmax(1)
            t1 = (pred == yd[va]).float().mean().item()
            t3 = (vl.topk(3, dim=1).indices == yd[va, None]).any(1).float().mean().item()
            log('  ep%02d loss=%.3f train=%.3f val_top1=%.3f val_top3=%.3f (%.0fs)'
                % (ep + 1, tot / len(tr), correct / len(tr), t1, t3, time.time() - t0))

    log('chance≈1/23=0.043 | 总耗时 %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
