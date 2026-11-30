"""把"原始 640 录制数据"接起来：jsonl(帧路径+位姿+动作) × Task.json(目标三维坐标+名词)
==============================================================================
为什么：h5 里的帧只有 224×224，是预处理从 640×640 压下来的——目标少了 2.86 倍线性分辨率。
原始目录 /DATA/DATANAS1/UE_EXE/TASKS_Record_5GPU/ 里有 640 PNG(4 路) + 640 深度 npy，
还有 collected_episodes.jsonl 给出每一步的真实位姿与动作名。
产出（缓存在共享盘 cache/）：
  ep_index.json  每条 episode: map/obj/描述/目标坐标/帧路径列表/位姿/动作/split
"""
import os
import sys
import json
import glob
import time
import numpy as np

ROOT = '/villa/lct25-srt/lewm-7versions/v10_ogs'
CACHE = ROOT + '/cache'
REC = '/DATA/DATANAS1/UE_EXE/TASKS_Record_5GPU'
SEM = '/DATA/DATANAS1/AerialDojo/SemanticOGS'
IDX = CACHE + '/ep_index.json'


def log(*a):
    print('[nat]', *a, flush=True)


def task_table():
    """(map_name, str(episode_id), 任务类型, train|test) -> 目标信息
    注意：jsonl 的 episode_id/index 是 int，Task.json 的是 str；map_name 也不带 _B/_S/_L 后缀，
    所以两边都归一化，并用 任务类型+split 消歧（同名地图有 3 个任务文件）。
    """
    ck = CACHE + '/task_table.json'
    if os.path.exists(ck):
        tab = json.load(open(ck))
        return tab, len({v['src'] for v in tab.values()})
    tab = {}
    fs = []
    for sub in ['ID_TRAINS', 'ID_TESTS', 'OOD_TRAINS', 'OOD_TESTS']:
        fs += glob.glob(SEM + '/' + sub + '/**/Task.json', recursive=True)
    for f in fs:
        try:
            d = json.load(open(f))
        except Exception:
            continue
        parts = f.split('/')
        tdir = parts[-2]                                   # N_Island_0_B_Train
        typ = parts[-3].split('_', 1)[1]                   # BaseTasks
        sp = 'test' if tdir.endswith('_Test') else 'train'
        for e in d:
            gp = (e.get('goal_pose') or {}).get('goal_position')
            if not gp or e.get('episode_id') is None:
                continue
            k = '%s|%s|%s|%s' % (e.get('map_name'), str(e.get('episode_id')), typ, sp)
            tab[k] = dict(obj=e.get('goal_object_name'), noun=e.get('goal_true_name'),
                          cat=e.get('category'), goal=list(gp), src=f)
    json.dump(tab, open(ck, 'w'))
    return tab, len(fs)


def main():
    t0 = time.time()
    tab, nf = task_table()
    log('Task.json %d 个，索引 %d 条 (%.0fs)' % (nf, len(tab), time.time() - t0))
    eps = []
    miss = 0
    with open(REC + '/collected_episodes.jsonl') as f:
        for line in f:
            d = json.loads(line)
            st = d.get('source_task') or {}
            k = '%s|%s|%s|%s' % (d.get('map_name'), str(st.get('index')),
                                 st.get('task_directory'), d.get('split'))
            g = tab.get(k)
            if g is None:
                miss += 1
                continue
            steps = d['steps']
            eps.append(dict(ep=d['episode_id'], map=d['map_name'], split=d['split'],
                            sid=str(st.get('index')), typ=st.get('task_directory'),
                            task=d.get('task'), obj=g['obj'], noun=g['noun'], cat=g['cat'],
                            goal=g['goal'], desc=d.get('description'),
                            rgb=[s['rgb']['front'] for s in steps],
                            dep=[s['depth']['front'] for s in steps],
                            pos=[s['position'] for s in steps],
                            quat=[s['quaternion'] for s in steps],
                            act=[s['action'] for s in steps]))
    log('episode 总数 %d，能对上目标坐标的 %d（缺 %d）' % (len(eps) + miss, len(eps), miss))
    log('  拆成 train %d / test %d' % (sum(e['split'] == 'train' for e in eps),
                                       sum(e['split'] == 'test' for e in eps)))
    log('  test 里按任务类型: %s' % {t: sum(1 for e in eps if e['split'] == 'test' and e['task'] == t)
                                    for t in sorted({e['task'] for e in eps if e['split'] == 'test'})})
    log('  目标名词种类数 %d，实例数 %d' % (len({e['noun'] for e in eps}), len({e['obj'] for e in eps})))
    ok = [e for e in eps if e['rgb'] and os.path.exists(e['rgb'][0])]
    log('  首帧 PNG 实际存在: %d/%d' % (len(ok), len(eps)))
    if ok:
        e = ok[0]
        log('  样例: %s 目标 %s(%s) 步数 %d 动作 %s' % (e['map'], e['obj'], e['noun'],
                                                       len(e['rgb']), sorted(set(e['act']))[:8]))
        log('        目标坐标 %s  首帧位置 %s' % (np.round(e['goal'], 2), np.round(e['pos'][0], 2)))
    json.dump(eps, open(IDX, 'w'))
    log('已缓存 %s (%.0fs)' % (IDX, time.time() - t0))


if __name__ == '__main__':
    main()
