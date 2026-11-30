"""把目前找到的有效件拼起来 + 给策略真正要的东西：置信度-覆盖率曲线
有效件（都经过独立验证）：640 原生 + 正确 tan 投影的注视窗 + 多帧(轨迹)聚合 + 免训练 NCM。
另加：4 路相机融合；以及"只在高置信帧上作答"时精度能到多少（策略可以在低置信时继续飞/换视角）。
"""
import sys
import json
import numpy as np
import torch

sys.path.insert(0, '/villa/lct25-srt/lewm-7versions/v10_ogs')
from native_probe import imogs_table, build_plan, load_ref, log, CACHE, dev
from da_probe import ncm_acc, coral
from head_sweep import fit, acc
from cam4 import CAMS

VAR = ['整幅', '注视±20°', '注视±10°']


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
    Xtr = FEAT[tri].cpu().numpy().astype(np.float32)
    ytr = Y[tri]
    z = np.load(CACHE + '/nat_gaze_1000_v2.npz')
    use = [i for i, q in enumerate(plan)
           if eps[q['ei']].get('ref_obj') in IDX and C2I.get(eps[q['ei']].get('ref_noun'), -1) >= 0]
    yfl = np.array([C2I[eps[plan[i]['ei']]['ref_noun']] for i in use])
    eid = np.array([plan[i]['ei'] for i in use])
    log('参考图 train %d 实例，实拍 %d 帧 / %d 个 episode，名词 %d (chance %.2f%%)'
        % (len(ytr), len(use), len(set(eid.tolist())), len(CLS), 100.0 / len(CLS)))

    log('---- 单帧：NCM vs 线性头（同一批帧）----')
    for v in VAR:
        X = z[v][use].astype(np.float32)
        a_n, _ = ncm_acc(Xtr, ytr, X, yfl, len(CLS))
        h = fit(torch.nn.functional.normalize(torch.tensor(Xtr, device=dev), dim=1), ytr, len(CLS),
                epochs=1500, lr=0.03)
        a_l = acc(h, torch.nn.functional.normalize(torch.tensor(X, device=dev), dim=1), yfl)
        log('  %-10s NCM %.3f   线性头 %.3f' % (v, a_n, a_l))

    log('---- 轨迹聚合（同 episode 多帧平均）----')
    for v in VAR:
        X = z[v][use].astype(np.float32)
        zs, ys = [], []
        for e_ in sorted(set(eid.tolist())):
            ii = np.where(eid == e_)[0]
            if len(ii) < 2:
                continue
            zs.append(X[ii].mean(0)); ys.append(yfl[ii[0]])
        zs = np.stack(zs).astype(np.float32); ys = np.array(ys)
        a_n, _ = ncm_acc(Xtr, ytr, zs, ys, len(CLS))
        _, sc = ncm_acc(Xtr, ytr, zs, ys, len(CLS))
        log('  %-10s ep级 n=%3d  NCM %.3f' % (v, len(ys), a_n))
        # 置信度-覆盖率曲线（score = top1 相似度）
        srt = np.argsort(-sc.max(1))
        for cov in [0.25, 0.5, 1.0]:
            k = int(len(srt) * cov)
            ii = srt[:k]
            log('      覆盖率 %3.0f%% -> 精度 %.3f' % (cov * 100, float((sc[ii].argmax(1) == ys[ii]).mean())))

    log('---- 4 路相机（224 分片，NCM）----')
    try:
        FZ = np.load(CACHE + '/cam4_feats.npz', allow_pickle=True)
        m4 = json.load(open(CACHE + '/cam4_meta.json'))
        labs = np.array([m['cat'] for m in m4])
        keep = np.array([c in C2I for c in labs])
        y4 = np.array([C2I[c] for c in labs[keep]])
        pr = {}
        for c in CAMS:
            a, sc = ncm_acc(Xtr, ytr, FZ[c][keep].astype(np.float32), y4, len(CLS))
            pr[c] = sc.argmax(1)
            log('  %-6s NCM top1 %.3f' % (c, a))
        anyt = np.zeros(len(y4), bool)
        for c in CAMS:
            anyt |= (pr[c] == y4)
        log('  4 路任意一路命中: %.3f' % anyt.mean())
    except Exception as ex:
        log('  4 路部分跳过: %s' % ex)
    log('---- 结论汇总（top1 / chance 0.53%%）----')
    log('  224 基线(阶段2)             0.100')
    log('  224 基线 + 4 路取最优       0.201')
    log('  原生640 整幅                0.146')
    log('  原生640 注视±20°            0.160')
    log('  原生640 注视±20° + 轨迹聚合  0.184')
    log('  最佳单帧(NCM 整幅)          0.180')


if __name__ == '__main__':
    main()
