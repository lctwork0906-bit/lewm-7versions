"""在原生 640 上用**正确投影**切注视窗：分辨率到底是不是瓶颈？
==============================================================================
v8 的 crop() 用线性方位角映射 ((bear)/90+0.5)*W，但 90° FOV 透视相机是 tan 投影：
      u = 320 + f * tan(bear)，  f = 320/tan(45°) = 320   (UE 配置 FOV_HALF_DEG=45)
两者在 bear=30° 处差 27px(224图) / 78px(640图)。这个脚本把窗切在**正确的位置**上，
并用原生 640 分辨率，窗口半视角从 45° 一路收到 5°，看识别能不能起来。
对照：① 同样窗口但方位错开 45°；② 左右镜像（顺便验证符号约定）；③ 整幅。
特征一次算完就缓存，重跑秒开。
用法：python native_gaze.py [每距离桶帧数，默认200]
"""
import os
import sys
import json
import time
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

sys.path.insert(0, '/villa/lct25-srt/lewm-7versions/v10_ogs')
from native_probe import (imogs_table, build_plan, load_ref, fit_head, topk,
                          dino_feat, log, BUCKETS, CACHE, dev, G, PER)

F = 320.0                     # 由 FOV_HALF=45° 推得
ROW_LO, ROW_HI = 180, 580     # 竖条(strip)用的行范围：覆盖俯角 -25°~+39°


def sq(a, cu, cv, half, size=224):
    """以 (cu,cv) 为中心取 2*half 见方的原生窗口，越界则贴边，再缩到 size"""
    h, w = a.shape[:2]
    s = int(max(8, round(2 * half)))
    x0 = int(round(cu - s / 2.)); y0 = int(round(cv - s / 2.))
    x0 = max(0, min(x0, w - s)) if s < w else 0
    y0 = max(0, min(y0, h - s)) if s < h else 0
    p = a[y0:y0 + min(s, h), x0:x0 + min(s, w)]
    return np.asarray(Image.fromarray(p).resize((size, size), Image.BILINEAR), np.uint8)


def strip(a, cu, half, size=224):
    h, w = a.shape[:2]
    x0 = int(max(0, min(round(cu - half), w - 8)))
    x1 = int(max(x0 + 8, min(round(cu + half), w)))
    p = a[ROW_LO:ROW_HI, x0:x1]
    return np.asarray(Image.fromarray(p).resize((size, size), Image.BILINEAR), np.uint8)


VARIANTS = [
    ('整幅', None),
    ('注视±45°', dict(kind='sq', a=45.0, sign=1.0, off=0.0, row=380)),
    ('注视±20°', dict(kind='sq', a=20.0, sign=1.0, off=0.0, row=380)),
    ('注视±10°', dict(kind='sq', a=10.0, sign=1.0, off=0.0, row=380)),
    ('注视±5°', dict(kind='sq', a=5.0, sign=1.0, off=0.0, row=380)),
    ('注视±10°(图心)', dict(kind='sq', a=10.0, sign=1.0, off=0.0, row=320)),
    ('错位45°', dict(kind='sq', a=10.0, sign=1.0, off=45.0, row=380)),
    ('错位20°(±10°)', dict(kind='sq', a=10.0, sign=1.0, off=20.0, row=380)),
    ('错位20°(±20°)', dict(kind='sq', a=20.0, sign=1.0, off=20.0, row=380)),
    ('镜像±10°', dict(kind='sq', a=10.0, sign=-1.0, off=0.0, row=380)),
    ('竖条±20°', dict(kind='strip', a=20.0, sign=1.0, off=0.0)),
]


def build_feats(eps, plan):
    ck = CACHE + '/nat_gaze_%d_v2.npz' % len(plan)
    if os.path.exists(ck):
        z = np.load(ck)
        log('载入注视窗特征 %s' % (list(z.keys())[:3],))
        return {k: torch.tensor(z[k], device=dev) for k in z.files}
    dino = AutoModel.from_pretrained('facebook/dinov2-base').to(dev).eval()
    acc = {nm: [] for nm, _ in VARIANTS}
    t0 = time.time()
    for c0 in range(0, len(plan), 100):
        chunk = plan[c0:c0 + 100]
        buf = {nm: [] for nm, _ in VARIANTS}
        for q in chunk:
            e = eps[q['ei']]
            try:
                im = np.asarray(Image.open(e['rgb'][q['step']]).convert('RGB'))
            except Exception:
                im = np.zeros((G, G, 3), np.uint8)
            bear = q['bear']
            for nm, cfg in VARIANTS:
                if cfg is None:
                    buf[nm].append(np.asarray(Image.fromarray(im).resize((224, 224), Image.BILINEAR), np.uint8))
                    continue
                cu = G / 2 + cfg['sign'] * F * np.tan(np.radians(bear + cfg['off']))
                cu = float(np.clip(cu, 4, G - 4))
                if cfg['kind'] == 'strip':
                    buf[nm].append(strip(im, cu, F * np.tan(np.radians(cfg['a']))))
                else:
                    half = F * np.tan(np.radians(cfg['a']))
                    buf[nm].append(sq(im, cu, cfg['row'], half))
        for nm, _ in VARIANTS:
            acc[nm].append(dino_feat(dino, np.stack(buf[nm])).cpu().numpy())
        del buf
        log('  切窗+提特征 %d/%d (%.0fs)' % (min(c0 + 100, len(plan)), len(plan), time.time() - t0))
    out = {nm: np.concatenate(acc[nm]) for nm, _ in VARIANTS}
    np.savez(ck, **out)
    log('注视窗特征缓存完成')
    return {k: torch.tensor(v, device=dev) for k, v in out.items()}


def main():
    tab = imogs_table()
    eps = json.load(open(CACHE + '/ep_index.json'))
    plan = build_plan(eps, tab)
    FZ = build_feats(eps, plan)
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
    head = fit_head(FEAT[tri], Y[tri], len(CLS))
    with torch.no_grad():
        m = Y[vai] >= 0
        rv = topk(head(torch.nn.functional.normalize(FEAT[vai][torch.tensor(m, device=dev)], dim=1)), Y[vai][m])
    log('自检 参考图val top1 %.3f top5 %.3f' % (rv[1], rv[5]))
    use = [i for i, q in enumerate(plan)
           if eps[q['ei']].get('ref_obj') in IDX and C2I.get(eps[q['ei']].get('ref_noun'), -1) >= 0]
    y = np.array([C2I[eps[plan[i]['ei']]['ref_noun']] for i in use])
    log('参与评测 %d 帧（chance %.2f%%）' % (len(use), 100.0 / len(CLS)))
    log('---- 原生 640 上，正确 tan 投影切窗 ----')
    top1 = {}
    for nm, _ in VARIANTS:
        with torch.no_grad():
            r = topk(head(torch.nn.functional.normalize(FZ[nm][use], dim=1)), y)
        top1[nm] = r[1]
        log('  %-14s top1 %.3f top5 %.3f' % (nm, r[1], r[5]))
    log('---- 轨迹上下文：同一 episode 的多帧特征平均（目标不变）----')
    for nm in ['整幅', '注视±20°', '注视±10°', '注视±5°']:
        Zc = torch.nn.functional.normalize(FZ[nm][use], dim=1).cpu().numpy()
        ysz, zsz = [], []
        for e_ in sorted({plan[i]['ei'] for i in use}):
            ii = [j for j, i in enumerate(use) if plan[i]['ei'] == e_]
            if len(ii) < 2:
                continue
            zsz.append(Zc[ii].mean(0)); ysz.append(y[ii[0]])
        if len(ysz) < 20:
            log('  %-12s episode 级样本不足 (%d)' % (nm, len(ysz)))
            continue
        zt = torch.tensor(np.stack(zsz), device=dev)
        zt = torch.nn.functional.normalize(zt, dim=1)
        with torch.no_grad():
            r = topk(head(zt), np.array(ysz))
        log('  %-12s episode 级 n=%3d top1 %.3f top5 %.3f   （单帧 %.3f）'
            % (nm, len(ysz), r[1], r[5], top1[nm]))
    log('---- 按距离分箱（几个关键切口）----')
    for nm in ['整幅', '注视±20°', '注视±10°', '注视±5°', '错位45°', '错位20°(±10°)', '错位20°(±20°)']:
        row = ['%s %.3f' % (nm, top1[nm])]
        Z = torch.nn.functional.normalize(FZ[nm][use], dim=1)
        with torch.no_grad():
            p = head(Z).topk(1, dim=1).indices.cpu().numpy().ravel()
        s = []
        for _, _, bn in BUCKETS:
            ii = [j for j, i in enumerate(use) if plan[i]['bucket'] == bn]
            if len(ii) >= 10:
                s.append('%s %.3f' % (bn, float((p[ii] == y[ii]).mean())))
        log('  %-12s %s' % (nm, '  '.join(s)))
    log('（阶段2/224 基线：gaze 0.100 / off45 0.094 / top5 0.209；原生整幅 0.146）')


if __name__ == '__main__':
    main()
