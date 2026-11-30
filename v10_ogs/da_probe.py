"""无监督域对齐能不能救参考图路线？（修掉 sqrtm 的 float64 bug）
==============================================================================
方法族（全部不用任何实拍标签）：
  raw        直接用参考图特征训头
  center     参考图特征减去自身均值
  coral      白化参考图 + 重染成实拍帧二阶统计
  coral+ctr  CORAL 之后再各自去均值
  ncm        免训练：类均值最近邻（在 raw / CORAL 空间各测一次）
评测：参考图 val、实拍帧整幅/注视±20°/错位20°，以及"注视−错位"的目标级信号差。
"""
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import sqrtm

sys.path.insert(0, '/villa/lct25-srt/lewm-7versions/v10_ogs')
from native_probe import imogs_table, build_plan, load_ref, topk, log, CACHE, dev
from head_sweep import fit, acc

VARIANTS = ['整幅', '注视±20°', '注视±10°', '错位20°(±20°)']


def coral(Xs, Xt, eps=1e-2):
    ms, mt = Xs.mean(0), Xt.mean(0)
    d = Xs.shape[1]
    Cs = np.cov((Xs - ms).T) + eps * np.eye(d)
    Ct = np.cov((Xt - mt).T) + eps * np.eye(d)
    Ws, Wt = sqrtm(Cs).real, sqrtm(Ct).real
    return ((Xs - ms) @ np.linalg.inv(Ws) @ Wt + mt).astype(np.float32)


def ncm_acc(Xtr, ytr, Xte, yte, ncls):
    """类均值最近邻（余弦）"""
    C = np.zeros((ncls, Xtr.shape[1]), np.float32)
    for c in range(ncls):
        m = ytr == c
        if m.sum():
            C[c] = Xtr[m].mean(0)
    Z = Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-8)
    C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-8)
    pred = (Z @ C.T).argmax(1)
    return float((pred == yte).mean()), (Z @ C.T)


def main():
    tab = imogs_table()
    eps = json.load(open(CACHE + '/ep_index.json'))
    plan = build_plan(eps, tab)
    man, names, FEAT, noun, CLS, C2I = load_ref()
    idt = [n for n in names if 'ID_TRAINS' in man[n]['splits']]
    rng = np.random.RandomState(0)
    by = {}
    for n in idt:
        by.setdefault(noun[n], []).append(n)
    TRv, VAv = [], []
    for c, ns in by.items():
        ns = sorted(ns)
        rng.shuffle(ns)
        k = max(0, int(round(len(ns) * 0.2))) if len(ns) > 1 else 0
        VAv += ns[:k]
        TRv += ns[k:]
    IDX = {n: i for i, n in enumerate(names)}
    Y = np.array([C2I.get(noun[n], -1) for n in names])
    tri = np.array([IDX[n] for n in TRv])
    vai = np.array([IDX[n] for n in VAv])
    Xtr = FEAT[tri].cpu().numpy().astype(np.float32)
    ytr = Y[tri]
    vm = Y[vai] >= 0
    Xva = FEAT[vai].cpu().numpy().astype(np.float32)[vm]
    yva = Y[vai][vm]

    z = np.load(CACHE + '/nat_gaze_1000_v2.npz')
    use = [i for i, q in enumerate(plan)
           if eps[q['ei']].get('ref_obj') in IDX and C2I.get(eps[q['ei']].get('ref_noun'), -1) >= 0]
    yfl = np.array([C2I[eps[plan[i]['ei']]['ref_noun']] for i in use])
    FL = {v: z[v][use].astype(np.float32) for v in VARIANTS}
    Xt = np.concatenate([FL[v] for v in VARIANTS]).astype(np.float32)   # 无标签实拍特征
    log('train %d / val %d / 实拍 %d，名词 %d (chance %.2f%%)'
        % (len(ytr), len(yva), len(yfl), len(CLS), 100.0 / len(CLS)))

    def ev(Xs, tag, ncm=False):
        rows = []
        for v in VARIANTS:
            if ncm:
                a, _ = ncm_acc(Xs, ytr, FL[v], yfl, len(CLS))
            else:
                h = fit(F.normalize(torch.tensor(Xs, device=dev), dim=1), ytr, len(CLS), epochs=1500, lr=0.03)
                a = acc(h, F.normalize(torch.tensor(FL[v], device=dev), dim=1), yfl)
            rows.append(a)
        if ncm:
            va = float('nan')
        else:
            h = fit(F.normalize(torch.tensor(Xs, device=dev), dim=1), ytr, len(CLS), epochs=1500, lr=0.03)
            va = acc(h, F.normalize(torch.tensor(Xva, device=dev), dim=1), yva)
        gap = rows[1] - rows[3]
        log('  %-14s val %.3f | %s | 注视−错位 %+.3f'
            % (tag, va, '  '.join('%s %.3f' % (v, a) for v, a in zip(VARIANTS, rows)), gap))

    log('---- 无监督域对齐 ----')
    ev(Xtr, 'raw')
    ev(Xtr - Xtr.mean(0), 'center')
    Xc = coral(Xtr, Xt)
    ev(Xc, 'CORAL')
    ev(Xc - Xc.mean(0), 'CORAL+center')
    log('---- 免训练 NCM ----')
    ev(Xtr, 'ncm(raw)', ncm=True)
    ev(Xc, 'ncm(CORAL)', ncm=True)
    log('（对照：224 基线 gaze 0.100 / 原生640 注视±20° 0.160）')


if __name__ == '__main__':
    main()
