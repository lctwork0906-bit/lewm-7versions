"""监督式条件定位头：最小可行性验证（881帧，跨episode划分）。

任务：给定场景图 + 目标参考，输出 16×16 目标中心热图。
输入：DINOv2 patch 特征（冻结），场景 (16,16,768) + 目标参考 (768,)
输出：16×16 热图，监督 = cx/cy 处的高斯峰
模型：条件定位头 —— 把参考特征 broadcast 到每个 patch，与场景 patch concat，
      过 1x1 conv 打分。轻量，验证"监督能否学会定位"。

划分：按 episode 分组，80% episode 训练 / 20% 验证（防泄漏）。
评估：val 上热图 argmax vs 真值中心的 patch 距离，hit≤2。
对照：patch_locate.py 免训练方法 hit≤2=0.087。

用法：python locate_train.py [epochs]
"""
import os
import sys
import time
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

V10 = '/villa/lct25-srt/lewm-7versions/v10_ogs'
CACHE = V10 + '/cache'
sys.path.insert(0, V10)

from native_probe import log, pre, dev
from strength_prep import build_plan

N = 1000
P = 16
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 60


def patch_feat(model, x, bs=48):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            h = model(pixel_values=pre(x[i:i + bs])).last_hidden_state[:, 1:, :]
            out.append(h)
    return F.normalize(torch.cat(out).view(-1, P, P, 768), dim=-1)


class LocateHead(nn.Module):
    def __init__(self, dim=768, hid=256):
        super().__init__()
        self.scene = nn.Linear(dim, hid)
        self.ref = nn.Linear(dim, hid)
        self.score = nn.Sequential(nn.ReLU(), nn.Linear(hid, 1))

    def forward(self, scene, ref):
        # scene:(B,P,P,768) ref:(B,768)
        s = self.scene(scene)
        r = self.ref(ref).unsqueeze(1).unsqueeze(2)
        return self.score(torch.relu(s + r)).squeeze(-1)   # (B,P,P)


def gaussian_heat(cx, cy, P=16, sigma=1.0):
    """(B,2) 像素中心 -> (B,P,P) 高斯热图。"""
    gy, gx = np.mgrid[0:P, 0:P]
    h = np.zeros((len(cx), P, P), np.float32)
    px = cx / 640 * P
    py = cy / 640 * P
    for i in range(len(cx)):
        h[i] = np.exp(-((gx - px[i])**2 + (gy - py[i])**2) / (2 * sigma**2))
    return h


def main():
    t0 = time.time()
    fz = np.load(CACHE + '/nat_frames_%d.npz' % N)
    blob, full = fz['blob'], fz['full']
    meta = json.load(open(CACHE + '/nat_meta_%d.json' % N))
    eps = json.load(open(CACHE + '/ep_index.json'))
    tab = json.load(open(CACHE + '/imogs_table.json'))
    plan = build_plan(eps, tab, 200)
    ei = np.array([q['ei'] for q in plan])
    cx = np.array([m['cx'] for m in meta])
    cy = np.array([m['cy'] for m in meta])
    px = np.array([m['px'] for m in meta])
    valid = (cx > 0) & (cy > 0) & (px > 0)

    dino = AutoModel.from_pretrained('facebook/dinov2-base').to(dev).eval()
    with torch.no_grad():
        Pb = patch_feat(dino, blob).cpu()
        Pf = patch_feat(dino, full).cpu()
    log('patch 特征就绪 (%.0fs)' % (time.time() - t0))

    objs = [m['obj'] for m in meta]
    obj_list = sorted(set(objs))
    oi = {o: i for i, o in enumerate(obj_list)}
    yobj = np.array([oi[o] for o in objs])

    # 参考 prototype：同 obj 跨 episode 留一（每帧独立，严格）
    SUM = torch.zeros((N, 768))
    CNT = np.zeros(N)
    for j in range(N):
        others = np.where((yobj == yobj[j]) & (ei != ei[j]))[0]
        if len(others):
            # 所有参考帧的 patch 全局平均 -> (768,)
            SUM[j] = Pb[others].mean(0).mean(0).mean(0)
            CNT[j] = len(others)
    okref = CNT > 0
    REF = SUM  # 已是均值，无需再除
    REF = F.normalize(REF, dim=-1)

    # 划分：按 episode 80/20
    eps_u = np.unique(ei)
    rng = np.random.RandomState(0)
    rng.shuffle(eps_u)
    valeps = set(eps_u[:int(len(eps_u) * 0.2)])
    isval = np.array([e in valeps for e in ei])
    trmask = valid & okref & ~isval
    vamask = valid & okref & isval
    log('train %d  val %d' % (trmask.sum(), vamask.sum()))

    H = gaussian_heat(cx[trmask], cy[trmask])
    Hv = gaussian_heat(cx[vamask], cy[vamask])
    Xs, Xr = Pf[trmask], REF[trmask]
    Xsv, Xrv = Pf[vamask], REF[vamask]
    gt = np.stack([cy[valid] / 640 * P, cx[valid] / 640 * P], 1)

    model = LocateHead().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xs, Xr, H = Xs.to(dev), Xr.to(dev), torch.tensor(H, device=dev)
    Xsv, Xrv = Xsv.to(dev), Xrv.to(dev)
    va_idx = np.where(vamask)[0]

    bs = 64
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xs))
        tot = 0
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            pred = model(Xs[b], Xr[b])
            loss = F.mse_loss(pred, H[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        if (ep + 1) % 10 == 0 or ep == 0:
            model.eval()
            with torch.no_grad():
                pv = torch.cat([model(Xsv[s:s+bs], Xrv[s:s+bs]) for s in range(0, len(Xsv), bs)]).cpu().numpy()
            predp = np.array([np.unravel_index(pv[i].argmax(), (P, P)) for i in range(len(pv))])
            d = np.sqrt((predp[:, 0] - gt[va_idx, 0])**2 + (predp[:, 1] - gt[va_idx, 1])**2)
            log('  ep%02d loss=%.4f  val中位=%.1fpatch hit≤2=%.3f (%.0fs)'
                % (ep + 1, tot / len(perm), np.median(d), (d <= 2).mean(), time.time() - t0))

    log('对照：免训练 patch 均值法 hit≤2=0.087')
    log('总耗时 %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
