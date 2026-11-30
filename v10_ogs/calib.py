"""用地面平面标定前置相机：从原始 640 深度图反推 焦距 f 与 下俯角 ψ
==============================================================================
原理：无人机在地面之上 h_eff（用目标高度当参考面），像素行 v 的射线下俯角
      δ(v) = ψ + atan((v-320)/f)，该像素打到地面的透视距离 ρ = h_eff / sin(δ)。
      深度图给的就是透视距离，于是对每一行拿"行中位数深度"，拟合 (ψ, f)。
有了 (f, ψ) 就能把"目标真实三维坐标"投到像素上：
      u = 320 + f*tan(bear)          （bear>0 = 目标在右侧）
      v = 320 + f*tan(俯角 - ψ)
据此可以回答：目标到底落没落在画面内（v8 的 gt_visible 只看水平方位角，没看俯仰！）。
用法：python calib.py [episode数] [每个episode取几帧]
"""
import os
import sys
import json
import numpy as np

ROOT = '/villa/lct25-srt/lewm-7versions/v10_ogs'
CACHE = ROOT + '/cache'
G = 640
C = G // 2


def log(*a):
    print('[calib]', *a, flush=True)


def quat_to_yaw(q):
    """与 v8 preprocess_rgbd_nav.py 保持一致"""
    x, y, z, w = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def row_profile(path):
    """读 640 深度 npy，返回逐行中位数深度与有效像素数"""
    a = np.load(path).astype(np.float32)
    if a.shape[0] != G:
        return None
    v = a > 1e-3
    a = np.where(v, a, np.nan)
    with np.errstate(all='ignore'):
        med = np.nanmedian(a, axis=1)
        cnt = v.sum(axis=1)
    return med, cnt


def main():
    nep = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    per = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    eps = [e for e in json.load(open(CACHE + '/ep_index.json')) if e['split'] == 'test']
    rng = np.random.RandomState(0)
    sel = [eps[i] for i in rng.choice(len(eps), min(nep, len(eps)), replace=False)]
    prof, meta = [], []
    for e in sel:
        gz = e['goal'][2]
        idx = np.linspace(0, len(e['rgb']) - 1, per).astype(int)
        for i in idx:
            h = gz - e['pos'][i][2]                  # 目标面以上的高度
            if h <= 0.5:
                continue
            p = e['dep'][i]
            if not os.path.exists(p):
                continue
            r = row_profile(p)
            if r is None:
                continue
            med, cnt = r
            prof.append((med, cnt, h))
            meta.append((h, i, e))
    log('采到 %d 帧有地面剖面的深度图' % len(prof))
    rows = np.arange(G)
    lo = np.isfinite(np.nanmedian(np.stack([p[0] for p in prof]), axis=0))

    best = None
    for psi in np.arange(-40, 41, 1.0):
        for f in np.arange(120, 900, 10.0):
            dlt = np.radians(psi) + np.arctan((rows - C) / f)
            s = np.sin(dlt)
            with np.errstate(all='ignore'):
                pred = 1.0 / np.maximum(s, 1e-3)
            err, w = 0.0, 0.0
            for med, cnt, h in prof:
                m = (cnt > 20) & (rows > C) & (s > 0.05) & np.isfinite(med) & (med < 31)
                if not m.any():
                    continue
                e_ = np.log(med[m] / h) - np.log(pred[m])
                err += float((e_ ** 2).sum()); w += float(m.sum())
            if w > 0:
                sc = err / w
                if best is None or sc < best[0]:
                    best = (sc, psi, f, w)
    if best is None:
        log('拟合失败')
        return
    sc, psi0, f0, w = best
    for psi in np.arange(psi0 - 1, psi0 + 1.01, 0.25):
        for f in np.arange(f0 - 10, f0 + 10.1, 2.0):
            dlt = np.radians(psi) + np.arctan((rows - C) / f)
            s = np.sin(dlt)
            with np.errstate(all='ignore'):
                pred = 1.0 / np.maximum(s, 1e-3)
            err, w = 0.0, 0.0
            for med, cnt, h in prof:
                m = (cnt > 20) & (rows > C) & (s > 0.05) & np.isfinite(med) & (med < 31)
                if not m.any():
                    continue
                e_ = np.log(med[m] / h) - np.log(pred[m])
                err += float((e_ ** 2).sum()); w += float(m.sum())
            if w > 0 and err / w < sc:
                sc, psi0, f0 = err / w, psi, f
    log('标定结果: 下俯角 ψ = %.2f°  焦距 f = %.1f px  → 水平/垂直 FOV = %.1f°  (log残差RMS %.3f)'
        % (psi0, f0, np.degrees(2 * np.arctan(C / f0)), np.sqrt(sc)))
    log('  对比: v8 代码假设 FOV_HALF=45° (等价 f=320, 线性映射, 无俯仰)')

    # 目标是否真的落在画面内
    inside = out = 0
    cols, rws = [], []
    for e in sel:
        gz = e['goal'][2]
        for i in range(len(e['rgb'])):
            pos = e['pos'][i]
            h = gz - pos[2]
            g = np.array(e['goal']) - np.array(pos)
            yaw = quat_to_yaw(e['quat'][i])
            bear = np.arctan2(g[1], g[0]) - yaw
            bear = (bear + np.pi) % (2 * np.pi) - np.pi
            dh = np.hypot(g[0], g[1])
            if dh < 1e-3:
                continue
            u = C + f0 * np.tan(bear)
            dep = np.degrees(np.arctan2(h, dh)) - psi0      # 相对光轴的下俯角
            v = C + f0 * np.tan(np.radians(dep))
            cols.append(u); rws.append(v)
            if -1 <= u - C <= C and -1 <= v - C <= C:
                inside += 1
            else:
                out += 1
    log('按真值坐标投影：目标落在前置相机画面内 %d 帧 / 画面外 %d 帧（%.1f%% 在画面内）'
        % (inside, inside + out, 100.0 * inside / max(1, inside + out)))
    if cols:
        cols = np.array(cols); rws = np.array(rws)
        m = (np.abs(cols - C) <= C) & (np.abs(rws - C) <= C)
        log('  画面内目标的像素位置: 列 5/50/95%% = %.0f/%.0f/%.0f，行 5/50/95%% = %.0f/%.0f/%.0f'
            % (np.percentile(cols[m], 5), np.percentile(cols[m], 50), np.percentile(cols[m], 95),
               np.percentile(rws[m], 5), np.percentile(rws[m], 50), np.percentile(rws[m], 95)))
        log('  逐帧越界类型: 只在列方向越界 %d，只在行方向越界 %d，两者都越界 %d'
            % (((np.abs(cols - C) > C) & (np.abs(rws - C) <= C)).sum(),
               ((np.abs(cols - C) <= C) & (np.abs(rws - C) > C)).sum(),
               ((np.abs(cols - C) > C) & (np.abs(rws - C) > C)).sum()))
    json.dump(dict(psi=float(psi0), f=float(f0), n=len(prof)), open(CACHE + '/calib.json', 'w'))


if __name__ == '__main__':
    main()
