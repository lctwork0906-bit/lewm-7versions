"""阶段1（纯CPU，零torch/transformers依赖）：预裁强度场滑窗并落盘。

关键：绝不 import torch/transformers —— 那会探测CUDA、碰NVIDIA死锁锁、卡进D态。
所有逻辑只用 numpy + json + PIL。

在 640 原图上沿水平方向 19 个候选方位（-45..45 每5度）各裁一个 224x224 窗，
存盘供 strength_field.py（GPU阶段）直接读取。

输出：cache/strength_windows_<N>.npz
  W    (n_use, 19, 224, 224, 3) uint8
  Y    (n_use,) float32   真值方位（度）
  D    (n_use,) float32   真值距离
  NOUN (n_use,) UTF8
用法：python strength_prep.py [N]   # 默认 N=200 → 1000帧缓存
"""
import os
import sys
import json
import time

import numpy as np
from PIL import Image

V10 = '/villa/lct25-srt/lewm-7versions/v10_ogs'
CACHE = V10 + '/cache'

N_ARG = int(sys.argv[1]) if len(sys.argv) > 1 else 200
BUCKETS = [(0, 2, '<2m'), (2, 5, '2-5m'), (5, 10, '5-10m'),
           (10, 20, '10-20m'), (20, 1e9, '>20m')]

CAND = np.arange(-45, 46, 5)
CAND_U = np.clip(np.round(320 + 320 * np.tan(np.deg2rad(CAND))).astype(int), 0, 639)
ROW = 380
HALF_PX = 117
WSZ = 224


def log(*a):
    print('[prep]', *a, flush=True)


def yaw_of(q):
    x, y, z, w = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def build_plan(eps, tab, per_bucket):
    cand = {nm: [] for _, _, nm in BUCKETS}
    for ei, e in enumerate(eps):
        if e['split'] != 'test':
            continue
        k = '%s|%s|%s|%s' % (e['map'], e['sid'], e['typ'], e['split'])
        g = tab.get(k)
        if g is None:
            continue
        G3 = np.array(e['goal'], float)
        for i in range(len(e['rgb'])):
            p = np.array(e['pos'][i], float)
            d = G3 - p
            dist = float(np.linalg.norm(d))
            dh = float(np.hypot(d[0], d[1]))
            if dh < 1.0 or dist < 0.3:
                continue
            b = np.arctan2(d[1], d[0]) - yaw_of(e['quat'][i])
            bear = np.degrees((b + np.pi) % (2 * np.pi) - np.pi)
            if abs(bear) > 45:
                continue
            for lo, hi, nm in BUCKETS:
                if lo <= dist < hi:
                    cand[nm].append((ei, i, dist, bear))
                    break
    plan = []
    for _, _, nm in BUCKETS:
        cc = cand[nm]
        if len(cc) > per_bucket:
            cc = [cc[j] for j in np.linspace(0, len(cc) - 1, per_bucket).astype(int)]
        for ei, i, dist, bear in cc:
            plan.append(dict(ei=ei, step=i, bucket=nm, dist=dist, bear=bear))
    return plan


def load_cls():
    """从 manifest.json 复现 load_ref 的闭集名词表（纯CPU）。"""
    man = json.load(open(CACHE + '/manifest.json'))
    names = sorted(man)
    noun = {n: man[n]['noun'] for n in names}
    idt = [n for n in names if 'ID_TRAINS' in man[n]['splits']]
    rng = np.random.RandomState(0)
    by = {}
    for n in idt:
        by.setdefault(noun[n], []).append(n)
    TR = []
    for _, ns in by.items():
        ns = sorted(ns)
        rng.shuffle(ns)
        k = max(0, int(round(len(ns) * 0.2))) if len(ns) > 1 else 0
        TR += ns[k:]
    CLS = sorted({noun[n] for n in TR})
    return set(CLS)


def window_at(im, u):
    x0, y0 = int(u) - HALF_PX, ROW - HALF_PX
    out = np.zeros((WSZ, WSZ, 3), np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(640, x0 + WSZ), min(640, y0 + WSZ)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = im[sy0:sy1, sx0:sx1]
    return out


def main():
    t0 = time.time()
    CLS = load_cls()
    log('闭集名词 %d 类' % len(CLS))

    tab = json.load(open(CACHE + '/imogs_table.json'))
    eps = json.load(open(CACHE + '/ep_index.json'))
    plan = build_plan(eps, tab, N_ARG)
    log('plan %d 帧（期望 %d）' % (len(plan), N_ARG * 5))

    metaf = CACHE + '/nat_meta_%d.json' % len(plan)
    if not os.path.exists(metaf):
        raise SystemExit('缺少 %s' % metaf)
    pmeta = json.load(open(metaf))
    if len(pmeta) != len(plan):
        raise SystemExit('meta 长度 %d != plan 长度 %d，顺序可能不一致' % (len(pmeta), len(plan)))

    use = [i for i, m in enumerate(pmeta)
           if m['ok'] and m['noun'] in CLS and abs(m['bear']) <= 45]
    log('待裁帧 %d 张 × %d 窗 = %d 张' % (len(use), len(CAND), len(use) * len(CAND)))

    W = np.zeros((len(use), len(CAND), WSZ, WSZ, 3), np.uint8)
    Y = np.zeros(len(use), np.float32)
    D = np.zeros(len(use), np.float32)
    NOUN = []
    fail = 0
    for j, i in enumerate(use):
        e = eps[plan[i]['ei']]
        png = e['rgb'][plan[i]['step']]
        try:
            im = np.asarray(Image.open(png).convert('RGB'))
        except Exception as ex:
            log('读图失败 idx=%d %s' % (i, str(ex)[:50]))
            Y[j], D[j] = np.nan, np.nan
            NOUN.append('')
            fail += 1
            continue
        for k, u in enumerate(CAND_U):
            W[j, k] = window_at(im, u)
        Y[j] = pmeta[i]['bear']
        D[j] = pmeta[i]['dist']
        NOUN.append(pmeta[i]['noun'])
        if (j + 1) % 100 == 0:
            log('  裁剪 %d/%d  (%.0fs)' % (j + 1, len(use), time.time() - t0))

    out = CACHE + '/strength_windows_%d.npz' % len(plan)
    np.savez(out, W=W, Y=Y, D=D, NOUN=np.array(NOUN),
             CAND=CAND, CAND_U=CAND_U)
    log('完成：%s  W=%s  失败=%d  耗时 %.0fs'
        % (os.path.basename(out), str(W.shape), fail, time.time() - t0))


if __name__ == '__main__':
    main()
