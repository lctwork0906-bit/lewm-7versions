"""patch-token 空间定位：目标强度图能否定位画面里的目标。

CLS 全局特征已证伪（强度曲线是平的）。改用 DINOv2 patch tokens（16x16 局部特征），
保留空间信息。方法：
  参考 prototype = 同 obj 跨 episode 的【blob patch tokens】平均（留一，256×768 或池化）
  场景 patch = full 图的 patch tokens (16,16,768)
  强度图 H[p,q] = cos(场景patch[p,q], 参考prototype)
  峰值位置 ↔ 真值目标中心 (cx,cy)/640*16 的距离 = 定位误差

评估：
  - 像素级误差（peak 到真值的距离，patch 单位，1 patch=40px）
  - top-k 命中（真值附近 1/2 个 patch 内是否包含峰值）
  - 多参考变体：patch 均值 / 中心patch / 所有patch最大相似
真值用 cx/cy（深度切出的目标真实中心），不用 bear（噪声大）。

用法：python patch_locate.py
"""
import os
import sys
import time
import json

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel

V10 = '/villa/lct25-srt/lewm-7versions/v10_ogs'
CACHE = V10 + '/cache'
sys.path.insert(0, V10)

from native_probe import log, pre, dino_feat, dev
from strength_prep import build_plan

N = 1000
P = 16   # patch 网格

# ImageNet norm
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def patch_feat(model, x, bs=48):
    """返回 (N, 16, 16, 768) 的 patch tokens（不含CLS）。"""
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            z = pre(x[i:i + bs])
            h = model(pixel_values=z).last_hidden_state[:, 1:, :]   # (b,256,768)
            out.append(h)
    h = torch.cat(out).view(-1, P, P, 768)
    return F.normalize(h, dim=-1)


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
    dist = np.array([m['dist'] for m in meta])
    valid = (cx > 0) & (cy > 0) & (px > 0)
    log('有效目标中心 %d/%d' % (valid.sum(), N))

    dino = AutoModel.from_pretrained('facebook/dinov2-base').to(dev).eval()
    with torch.no_grad():
        Pb = patch_feat(dino, blob).cpu()    # (N,16,16,768) 目标 patch
        Pf = patch_feat(dino, full).cpu()    # (N,16,16,768) 场景 patch
    log('patch 特征就绪 %s (%.0fs)' % (str(Pb.shape), time.time() - t0))

    objs = [m['obj'] for m in meta]
    obj_list = sorted(set(objs))
    oi = {o: i for i, o in enumerate(obj_list)}
    yobj = np.array([oi[o] for o in objs])

    # ---- 参考 prototype：同 obj 跨 episode 的 blob patch 平均 (N,16,16,768) ----
    SUM = torch.zeros((N, P, P, 768))
    CNT = np.zeros(N)
    for j in range(N):
        others = np.where((yobj == yobj[j]) & (ei != ei[j]))[0]
        if len(others):
            SUM[j] = Pb[others].sum(0)
            CNT[j] = len(others)
    okref = CNT > 0
    PROTO = SUM / torch.tensor(np.maximum(CNT, 1), dtype=torch.float32).view(-1, 1, 1, 1)

    # ---- 场景 patch 与参考的相似：多种聚合 ----
    # 变体1：场景每 patch 与"参考.patch均值"比（参考压成单一向量）
    proto_mean = F.normalize(PROTO.mean(dim=(1, 2)), dim=-1)   # (N,768)
    sim1 = torch.einsum('nijh,nh->nij', Pf, proto_mean).numpy()  # (N,16,16)

    # 变体2：场景每 patch 与参考所有 patch 的最大相似（更贴合"找目标局部"）
    # 批量放 GPU 算：按 obj 分组，每组内用该 obj 的 prototype
    sim2 = np.zeros((N, P, P), np.float32)
    Pf_dev = Pf.to(dev)
    for c in range(len(obj_list)):
        members = np.where((yobj == c) & okref)[0]
        if len(members) == 0:
            continue
        r = F.normalize(PROTO[members[0]].view(-1, 768).to(dev), dim=-1)  # (256,768)
        s = Pf_dev[members].view(len(members), -1, 768)                    # (n,256,768)
        m = torch.bmm(s, r.unsqueeze(0).expand(len(members), -1, -1)
                      .transpose(1, 2)).max(2).values.view(-1, P, P)
        sim2[members] = m.cpu().numpy()
    log('  变体2 完成 (%.0fs)' % (time.time() - t0))

    def evaluate(sim, name):
        m = valid & okref
        pred = np.array([np.unravel_index(sim[j].argmax(), (P, P)) for j in range(N)])
        gt = np.stack([cy / 640 * P, cx / 640 * P], 1)   # (row,col)
        d = np.sqrt((pred[:, 0] - gt[:, 0])**2 + (pred[:, 1] - gt[:, 1])**2)
        # 基线：永远猜画面中心 (8,8)
        db = np.sqrt((8 - gt[:, 0])**2 + (8 - gt[:, 1])**2)
        log('  %-18s n=%d  中位误差=%.1f patch (%.0fpx)  hit≤2=%.3f | 猜中心中位=%.1f hit≤2=%.3f'
            % (name, m.sum(), np.median(d[m]), np.median(d[m]) * (640 / P),
               (d[m] <= 2).mean(), np.median(db[m]), (db[m] <= 2).mean()))

    log('---- patch 空间定位（真值=深度目标中心）----')
    evaluate(sim1, '参考patch均值')
    evaluate(sim2, '参考patch最大相似')

    np.savez(CACHE + '/patch_locate.npz', sim1=sim1, sim2=sim2,
             cx=cx, cy=cy, px=px, dist=dist, yobj=yobj, ei=ei, valid=valid)
    log('总耗时 %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
