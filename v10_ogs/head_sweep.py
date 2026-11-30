"""头部大扫荡：训练量、容量、以及无监督域对齐（CORAL）
==============================================================================
用户提醒"可能只是没训够"。这笔账必须结清：
  · 训练轮数 400 / 1500 / 4000 / 8000，学习率衰减，标签平滑
  · 线性头 vs 两层 MLP（BN+dropout）
  · 特征域对齐：raw / 去均值 / CORAL（把参考图特征的白化统计重染成实拍帧统计，
    纯无监督，不用任何实拍标签）
评测：参考图 val（实例不重叠）+ 原生640 实拍帧（整幅/注视/错位），并单列
      "注视 − 同尺寸错位"这个真正衡量目标级信号的差。
全部复用已缓存特征，跑一轮几分钟。
"""
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import sqrtm

sys.path.insert(0, '/villa/lct25-srt/lewm-7versions/v10_ogs')
from native_probe import imogs_table, build_plan, load_ref, topk, log, CACHE, dev

VARIANTS = ['整幅', '注视±20°', '注视±10°', '注视±5°', '错位20°(±10°)', '错位20°(±20°)']


def fit(Xtr, ytr, ncls, epochs=400, lr=0.05, wd=1e-4, hidden=0, ls=0.0, drop=0.0):
    """hidden=0 -> 线性头；hidden>0 -> 两层 MLP。特征已 L2 归一化。"""
    d = Xtr.shape[1]
    if hidden:
        head = nn.Sequential(nn.Linear(d, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
                             nn.Dropout(drop), nn.Linear(hidden, ncls)).to(dev)
    else:
        head = nn.Linear(d, ncls).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(epochs, 10))
    yt = torch.tensor(ytr, device=dev)
    for _ in range(epochs):
        head.train()
        opt.zero_grad()
        F.cross_entropy(head(Xtr), yt, label_smoothing=ls).backward()
        opt.step()
        sch.step()
    return head


def acc(head, Z, y, k=1):
    head.eval()
    with torch.no_grad():
        p = head(Z).topk(k, dim=1).indices.cpu().numpy()
    return float((p == np.asarray(y)[:, None]).any(1).mean())


def coral(Xs, Xt, eps=1e-2):
    """把源特征的分布重染到目标域的二阶统计上（无监督）"""
    ms, mt = Xs.mean(0), Xt.mean(0)
    d = Xs.shape[1]
    Cs = np.cov((Xs - ms).T) + eps * np.eye(d)
    Ct = np.cov((Xt - mt).T) + eps * np.eye(d)
    Ws = sqrtm(Cs).real
    Wt = sqrtm(Ct).real
    return (Xs - ms) @ np.linalg.inv(Ws) @ Wt + mt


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
    m = Y[vai] >= 0
    Xtr = FEAT[tri]
    ytr = Y[tri]
    Xva = FEAT[vai][torch.tensor(m, device=dev)]
    yva = Y[vai][m]
    log('参考图 train %d / val %d，名词 %d' % (len(tri), int(m.sum()), len(CLS)))

    z = np.load(CACHE + '/nat_gaze_1000_v2.npz')
    use = [i for i, q in enumerate(plan)
           if eps[q['ei']].get('ref_obj') in IDX and C2I.get(eps[q['ei']].get('ref_noun'), -1) >= 0]
    yfl = np.array([C2I[eps[plan[i]['ei']]['ref_noun']] for i in use])
    FL = {v: torch.tensor(z[v][use], device=dev) for v in VARIANTS}
    log('实拍帧 %d 张（chance %.2f%%）' % (len(use), 100.0 / len(CLS)))

    zt = torch.cat([FL[v] for v in VARIANTS]).cpu().numpy()
    cfgs = []
    for ep in [400, 1500, 4000, 8000]:
        cfgs.append(('线性 %dep' % ep, dict(epochs=ep)))
    cfgs += [('线性 4k ls0.1', dict(epochs=4000, ls=0.1)),
             ('线性 4k lr0.01', dict(epochs=4000, lr=0.01)),
             ('MLP512 4k', dict(epochs=4000, hidden=512, drop=0.3, lr=0.02))]
    log('---- 训练量/容量扫荡（参考图特征，raw）----')
    log('  %-16s %8s %8s %8s %8s %8s' % ('配置', 'val', '整幅', '注视20', '错位20', '注视−错位'))
    best = None
    for nm, kw in cfgs:
        h = fit(F.normalize(Xtr, dim=1), np.asarray(ytr), len(CLS), **kw)
        a_va = acc(h, F.normalize(Xva, dim=1), yva)
        a_fl = {v: acc(h, F.normalize(FL[v], dim=1), yfl) for v in VARIANTS}
        gap = a_fl['注视±20°'] - a_fl['错位20°(±20°)']
        log('  %-16s %8.3f %8.3f %8.3f %8.3f %+8.3f'
            % (nm, a_va, a_fl['整幅'], a_fl['注视±20°'], a_fl['错位20°(±20°)'], gap))
        if best is None or a_fl['注视±20°'] > best[1]:
            best = (nm, a_fl['注视±20°'], kw)
    log('  最佳配置: %s (注视±20° %.3f)' % (best[0], best[1]))

    log('---- 无监督域对齐（CORAL：参考图特征重染到实拍帧统计）----')
    log('  %-16s %8s %8s %8s %8s %8s' % ('配置', 'val', '整幅', '注视20', '错位20', '注视−错位'))
    for cnm, Xs_, Xv_ in [('去均值', Xtr.cpu().numpy() - Xtr.mean(0).cpu().numpy(), None)]:
        h = fit(F.normalize(torch.tensor(Xs_, device=dev), dim=1), np.asarray(ytr), len(CLS), **best[2])
        a_va = acc(h, F.normalize(Xva, dim=1), yva)
        a_fl = {v: acc(h, F.normalize(FL[v], dim=1), yfl) for v in VARIANTS}
        log('  %-16s %8.3f %8.3f %8.3f %8.3f %+8.3f'
            % (cnm, a_va, a_fl['整幅'], a_fl['注视±20°'], a_fl['错位20°(±20°)'],
               a_fl['注视±20°'] - a_fl['错位20°(±20°)']))
    Xc = coral(Xtr.cpu().numpy(), zt)
    h = fit(F.normalize(torch.tensor(Xc, device=dev), dim=1), np.asarray(ytr), len(CLS), **best[2])
    a_va = acc(h, F.normalize(Xva, dim=1), yva)
    a_fl = {v: acc(h, F.normalize(FL[v], dim=1), yfl) for v in VARIANTS}
    log('  %-16s %8.3f %8.3f %8.3f %8.3f %+8.3f'
        % ('CORAL', a_va, a_fl['整幅'], a_fl['注视±20°'], a_fl['错位20°(±20°)'],
           a_fl['注视±20°'] - a_fl['错位20°(±20°)']))
    log('  CORAL 各切口 top1: ' + '  '.join('%s %.3f' % (v, a_fl[v]) for v in VARIANTS))


if __name__ == '__main__':
    main()
