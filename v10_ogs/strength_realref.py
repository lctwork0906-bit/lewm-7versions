"""决定性验证：实拍参考库能否让强度场正确定位目标。

之前 strength_field.py 失败（MAE 26.9° 不如基线）有两个原因叠加：
  ① 用了 ImageOGS 照片 prototype（域差距）
  ② CLS 全局特征（位置不敏感）
现已解决 ①。本脚本验证：换成实拍 blob prototype 后，滑窗 CLS 强度场能否定位。

流程：
  参考 prototype = 同 obj 跨 episode 的 blob 特征平均（leave-one-episode-out）
  强度曲线 S[j,k] = cos(候选窗 CLS 特征[j,k], prototype[j])
  评估峰值角 vs 真值方位。
对照三种 prototype：ImageOGS noun / 实拍 obj blob / 实拍 obj full。

用法：python strength_realref.py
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

from native_probe import log, load_ref, dino_feat, dev
from strength_prep import build_plan

N = 1000


def main():
    t0 = time.time()
    wz = np.load(CACHE + '/strength_windows_%d.npz' % N, allow_pickle=True)
    W, Y, CAND = wz['W'], wz['Y'], wz['CAND']       # W:(1000,19,224,224,3)
    fz = np.load(CACHE + '/nat_frames_%d.npz' % N)
    blob, full = fz['blob'], fz['full']
    meta = json.load(open(CACHE + '/nat_meta_%d.json' % N))
    eps = json.load(open(CACHE + '/ep_index.json'))
    tab = json.load(open(CACHE + '/imogs_table.json'))
    plan = build_plan(eps, tab, 200)
    ei = np.array([q['ei'] for q in plan])
    log('载入 W=%s 帧=%d' % (str(W.shape), N))

    dino = AutoModel.from_pretrained('facebook/dinov2-base').to(dev).eval()
    with torch.no_grad():
        # 候选窗特征 (1000*19, 768)
        Wf = F.normalize(dino_feat(dino, W.reshape(-1, 224, 224, 3)), dim=1)
        Wf = Wf.view(N, len(CAND), -1).cpu().numpy()
        Bf = F.normalize(dino_feat(dino, blob), dim=1).cpu().numpy()
        FF = F.normalize(dino_feat(dino, full), dim=1).cpu().numpy()
    log('特征就绪 Wf=%s (%.0fs)' % (str(Wf.shape), time.time() - t0))

    objs = [m['obj'] for m in meta]
    obj_list = sorted(set(objs))
    oi = {o: i for i, o in enumerate(obj_list)}
    yobj = np.array([oi[o] for o in objs])
    K = len(obj_list)

    def evaluate(proto_per_frame, name):
        """proto_per_frame: (N,768) 每帧的参考 prototype。算强度曲线并评估。"""
        pf = F.normalize(torch.tensor(proto_per_frame, device=dev, dtype=torch.float32), dim=1)
        wt = torch.tensor(Wf, device=dev)
        S = (wt @ pf.unsqueeze(-1)).squeeze(-1).cpu().numpy()   # (N,19)
        pred = CAND[S.argmax(1)]
        err = np.abs(pred - Y)
        base = np.abs(0 - Y)
        log('  %-26s MAE=%.1f° hit±15=%.3f hit±30=%.3f | 基线MAE=%.1f° hit±15=%.3f  SNR=%.2f'
            % (name, err.mean(), (err <= 15).mean(), (err <= 30).mean(),
               base.mean(), (base <= 15).mean(),
               np.median(S.max(1) / (S.mean(1) + 1e-6))))

    def real_proto(ref_feat):
        """同 obj 跨 episode 留一的 prototype (N,768)。"""
        P = np.zeros((N, 768), np.float64)
        C = np.zeros(N)
        for j in range(N):
            c = yobj[j]
            others = np.where((yobj == c) & (ei != ei[j]))[0]
            if len(others):
                P[j] = ref_feat[others].sum(0)
                C[j] = len(others)
        ok = C > 0
        P[ok] /= C[ok, None]
        return P, ok

    log('---- 强度场定位（真值仅评估）----')
    # A) ImageOGS noun prototype（复现旧失败）
    man, names, FEAT_ref, noun_of, CLS, C2I = load_ref()
    FEATn = F.normalize(FEAT_ref, dim=1)
    P_img = np.zeros((N, 768), np.float64)
    for j, m in enumerate(meta):
        c = m['noun']
        take = np.array([i for i, n in enumerate(names) if noun_of[n] == c], int)
        if len(take):
            P_img[j] = FEATn[take].mean(0).cpu().numpy()
    evaluate(P_img, 'A: ImageOGS noun')

    # B) 实拍 blob prototype
    P_blob, ok = real_proto(Bf)
    evaluate(P_blob, 'B: 实拍 obj blob')

    # C) 实拍 full prototype
    P_full, ok = real_proto(FF)
    evaluate(P_full, 'C: 实拍 obj full')

    # D) 混合：blob+full 平均
    evaluate((P_blob + P_full) / 2, 'D: 实拍 blob+full')

    log('总耗时 %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
