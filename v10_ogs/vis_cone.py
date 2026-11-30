"""目标到底在不在画面里？—— 纯几何分析（不需要相机标定）
v8 的 gt_visible 只看水平方位角 |bear|<=45°，完全没看俯仰：
目标停在离地 6~10 m 的地面上，而前视相机大体水平，
于是"水平在视野内、垂直在视野外"这一大片帧被错标成了可见。
"""
import json
import numpy as np

ROOT = '/villa/lct25-srt/lewm-7versions/v10_ogs'
BUCKETS = [(0, 2, '<2m'), (2, 5, '2-5m'), (5, 10, '5-10m'), (10, 20, '10-20m'), (20, 1e9, '>20m')]


def yaw_of(q):
    x, y, z, w = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main():
    eps = [e for e in json.load(open(ROOT + '/cache/ep_index.json')) if e['split'] == 'test']
    dep, dh, hh, bear, alt, dist = [], [], [], [], [], []
    for e in eps:
        g = np.array(e['goal'], float)
        for i in range(len(e['rgb'])):
            p = np.array(e['pos'][i], float)
            h = g[2] - p[2]
            d = g - p
            dhl = float(np.hypot(d[0], d[1]))
            if dhl < 0.5:
                continue
            dep.append(np.degrees(np.arctan2(h, dhl)))
            dh.append(dhl); hh.append(h); alt.append(-p[2])
            b = np.arctan2(d[1], d[0]) - yaw_of(e['quat'][i])
            bear.append(np.degrees((b + np.pi) % (2 * np.pi) - np.pi))
            dist.append(float(np.linalg.norm(d)))
    dep = np.array(dep); dh = np.array(dh); hh = np.array(hh)
    bear = np.array(bear); alt = np.array(alt); dist = np.array(dist)
    print('[cone] test 共 %d 帧' % len(dep))
    print('  目标相对无人机的俯角 10/50/90%%: %.1f / %.1f / %.1f 度'
          % tuple(np.percentile(dep, [10, 50, 90])))
    print('  无人机离地高度   10/50/90%%: %.1f / %.1f / %.1f m'
          % tuple(np.percentile(alt, [10, 50, 90])))
    print('  目标水平距离     10/50/90%%: %.1f / %.1f / %.1f m'
          % tuple(np.percentile(dh, [10, 50, 90])))
    yo = np.abs(bear) <= 45
    print()
    print('  v8 gt_visible(只看 |bear|<=45°) 占比 %.1f%%' % (100 * yo.mean()))
    for half in [45, 60, 75]:
        print('    若垂直半视角 %2d° 且相机水平：真在画面内 %.1f%%' % (half, 100 * (yo & (dep <= half)).mean()))
    print('    水平在视野内但垂直在视野外（=其实看不见）: %.1f%%' % (100 * (yo & (dep > 45)).mean()))
    print()
    print('  按距离分桶：')
    for lo, hi, nm in BUCKETS:
        m = (dist >= lo) & (dist < hi)
        if m.sum():
            print('    %-6s n=%5d  俯角中位 %5.1f°  俯角<=45°占 %5.1f%%  水平方位|bear|<=45°占 %5.1f%%  高度中位 %5.1f m'
                  % (nm, m.sum(), np.median(dep[m]), 100 * (dep[m] <= 45).mean(),
                     100 * np.abs(bear[m]).mean() * 0 + 100 * (np.abs(bear[m]) <= 45).mean(),
                     np.median(alt[m])))
    print()
    m = yo & (dep <= 45)
    print('  真正"水平+垂直都在画面内"的帧占全体 %.1f%%' % (100 * m.mean()))
    if m.sum():
        print('    这些帧里 距离中位 %.1f m，高度中位 %.1f m，俯角中位 %.1f°'
              % (np.median(dist[m]), np.median(alt[m]), np.median(dep[m])))


if __name__ == '__main__':
    main()
