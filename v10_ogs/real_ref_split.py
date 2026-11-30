"""泛化验证：实拍参考库的真正考验（单地图数据集，改用更有意义的划分）。

数据集只有 N_Island_0 一个地图，无法跨地图。改验证：
  1) train→test：用 train episode 的实拍 patch 作参考，识别 test episode 目标（部署设定）
  2) 距离跨度：近处(<5m)参考 → 远处(>10m)目标 / 反向
  3) 方位跨度：目标在正中 vs 边缘
若这些都高，说明"预建实拍参考库"方案可靠。

用法：python real_ref_split.py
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

from native_probe import log, dino_feat, dev
from strength_prep import build_plan

N = 1000


def main():
    t0 = time.time()
    z = np.load(CACHE + '/nat_frames_%d.npz' % N)
    blob, full = z['blob'], z['full']
    meta = json.load(open(CACHE + '/nat_meta_%d.json' % N))
    eps = json.load(open(CACHE + '/ep_index.json'))
    tab = json.load(open(CACHE + '/imogs_table.json'))
    plan = build_plan(eps, tab, 200)
    ei = np.array([q['ei'] for q in plan])
    split = np.array([eps[q['ei']]['split'] for q in plan])
    dist = np.array([m['dist'] for m in meta])
    bear = np.array([m['bear'] for m in meta])
    log('帧 %d  train/test=%d/%d' % (N, (split=='train').sum(), (split=='test').sum()))

    dino = AutoModel.from_pretrained('facebook/dinov2-base').to(dev).eval()
    with torch.no_grad():
        Fb = F.normalize(dino_feat(dino, blob), dim=1).cpu().numpy()
        Ff = F.normalize(dino_feat(dino, full), dim=1).cpu().numpy()
    log('特征就绪 (%.0fs)' % (time.time() - t0))

    objs = [m['obj'] for m in meta]
    obj_list = sorted(set(objs))
    oi = {o: i for i, o in enumerate(obj_list)}
    yobj = np.array([oi[o] for o in objs])
    K = len(obj_list)

    def evaluate(ref_mask_fn, name):
        """ref_mask_fn(j) -> bool：该帧的 blob 是否可作参考。测试帧用 full。"""
        SUM = np.zeros((N, K, 768), np.float64)
        CNT = np.zeros((N, K), np.float64)
        for j in range(N):
            c = yobj[j]
            # 参考：同 obj 且满足 ref_mask（如不同 split）
            cand = np.where((yobj == c) & ref_mask_fn(j))[0]
            if len(cand) == 0:
                continue
            SUM[j, c] = Fb[cand].sum(0)
            CNT[j, c] = len(cand)
        valid = CNT.sum(1) > 0
        PROTO = SUM / np.maximum(CNT[:, :, None], 1)
        PROTOn = F.normalize(torch.tensor(PROTO, device=dev, dtype=torch.float32), dim=2)
        Qt = torch.tensor(Ff, device=dev)
        Sim = (PROTOn @ Qt.unsqueeze(-1)).squeeze(-1).cpu().numpy()
        pred = Sim.argmax(1)
        top1 = float((pred[valid] == yobj[valid]).mean())
        top5 = float((torch.tensor(Sim[valid]).topk(5, dim=1).indices.numpy() == yobj[valid, None]).any(1).mean())
        log('  %-28s n=%4d top1 %.3f  top5 %.3f' % (name, valid.sum(), top1, top5))

    log('---- 泛化验证（实例79类，chance 0.013）----')
    # 1) 随机跨episode（之前做的，作为上界参照）
    evaluate(lambda j: ei != ei[j], '随机跨episode(参照)')
    # 2) train→test：测试帧的参考只来自 train split
    evaluate(lambda j: (split == 'train') if split[j] == 'test' else (split == 'test'),
             'train↔test 交叉')
    # 3) 距离跨度
    evaluate(lambda j: (dist < 5) if dist[j] >= 10 else (dist >= 10), '近↔远(5m/10m)')
    # 4) 方位跨度：正中(|bear|<10) vs 边缘(|bear|>30)
    evaluate(lambda j: (np.abs(bear) < 10) if np.abs(bear[j]) > 30 else (np.abs(bear) > 30),
             '正中↔边缘方位')

    log('总耗时 %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
