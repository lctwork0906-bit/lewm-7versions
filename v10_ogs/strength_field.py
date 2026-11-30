"""阶段2（GPU）：目标强度场推理与验证。

读取 strength_prep.py 预裁好的滑窗缓存，提 DINOv2 特征，与目标 noun 的
参考 prototype 做余弦相似，得到 1D 强度曲线 S(u)，验证：
  1) 峰值位置 vs 真值方位的角度误差 / ±15° ±30° 命中率（对照恒答0°基线）
  2) 峰值强度是否随距离增大而衰减（越近越强）
  3) 峰值锐度（信噪比）

约束：不拿目标方位当输入，方位真值仅用于评估。
用法：python strength_field.py [N]   # 需先运行 strength_prep.py [N]
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel

ROOT = '/villa/lct25-srt'
V10 = ROOT + '/lewm-7versions/v10_ogs'
CACHE = V10 + '/cache'
sys.path.insert(0, V10)

from native_probe import log, load_ref, dino_feat, dev

N_ARG = int(sys.argv[1]) if len(sys.argv) > 1 else 200


def main():
    t0 = time.time()
    winfile = CACHE + '/strength_windows_%d.npz' % (N_ARG * 5)
    if not os.path.exists(winfile):
        raise SystemExit('缺少 %s，请先运行 strength_prep.py %d' % (winfile, N_ARG))
    z = np.load(winfile, allow_pickle=True)
    W, Y, D, NOUN = z['W'], z['Y'], z['D'], z['NOUN']
    CAND = z['CAND']
    log('载入滑窗缓存 %s  W=%s' % (winfile.split('/')[-1], str(W.shape)))

    # 参考图 prototype（按 noun 平均）
    man, names, FEAT, noun_of, CLS, C2I = load_ref()
    FEATn = F.normalize(FEAT, dim=1)
    PROTO = {}
    for c in CLS:
        take = np.array([i for i, n in enumerate(names) if noun_of[n] == c], int)
        if len(take):
            PROTO[c] = F.normalize(FEATn[take].mean(0).unsqueeze(0), dim=1)

    dino = AutoModel.from_pretrained('facebook/dinov2-base').to(dev).eval()

    ok = ~np.isnan(Y) & np.array([n in PROTO for n in NOUN])
    W, Y, D, NOUN = W[ok], Y[ok], D[ok], NOUN[ok]
    log('参与评测 %d 帧' % len(Y))

    nC = len(CAND)
    S = np.zeros((len(Y), nC), np.float32)
    B = 192   # 每帧19窗，192/19≈10帧一批
    for s in range(0, len(Y), B):
        e = min(s + B, len(Y))
        flat = W[s:e].reshape(-1, 224, 224, 3)
        with torch.no_grad():
            f = F.normalize(dino_feat(dino, flat), dim=1)   # ((e-s)*19, 768)
        f = f.view(e - s, nC, -1)
        protos = torch.stack([PROTO[n].squeeze(0) for n in NOUN[s:e]]).to(dev)
        S[s:e] = (f * protos.unsqueeze(1)).sum(-1).cpu().numpy()
        if (e) % 200 < B:
            log('  推理 %d/%d  (%.0fs)' % (e, len(Y), time.time() - t0))

    np.savez(CACHE + '/strength_field_%d.npz' % (N_ARG * 5),
             S=S, Y=Y, D=D, NOUN=NOUN, CAND=CAND)

    # ---------- 评估 ----------
    pred = CAND[S.argmax(1)]
    err = np.abs(pred - Y)
    log('---- 强度场峰值定位（可见帧，目标在 ±45°）----')
    log('  n=%d  MAE=%.1f°  median=%.1f°  hit±10°=%.3f  hit±15°=%.3f  hit±30°=%.3f'
        % (len(Y), err.mean(), np.median(err),
           (err <= 10).mean(), (err <= 15).mean(), (err <= 30).mean()))
    base = np.abs(0 - Y)
    log('  基线(恒答0°): MAE=%.1f°  hit±15°=%.3f'
        % (base.mean(), (base <= 15).mean()))

    peak = S.max(1)
    corr = np.corrcoef(peak, D)[0, 1]
    log('---- 峰值强度 vs 距离 ----')
    log('  Pearson corr = %.3f （期望为负：越近越强）' % corr)
    for lo, hi in [(0, 2), (2, 5), (5, 10), (10, 20), (20, 1e9)]:
        m = (D >= lo) & (D < hi)
        if m.sum() < 5:
            continue
        log('  %-8s n=%4d  峰值强度=%.3f  MAE=%.1f°'
            % ('%d-%dm' % (lo, hi), int(m.sum()), peak[m].mean(), err[m].mean()))

    snr = peak / (S.mean(1) + 1e-6)
    log('  峰值/均值 信噪比 中位数=%.2f' % np.median(snr))
    log('总耗时 %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
