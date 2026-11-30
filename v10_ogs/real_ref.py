"""实拍参考库 vs ImageOGS：域差距诊断（严格跨episode留一，防泄漏）。

上次按帧留一得到 1.000 是泄漏：同 obj 的连续帧画面几乎一样。
本版按 episode 留一：测试帧的参考库只含【不同 episode】的同目标帧。

数据：nat_frames_1000.npz 的 blob(深度切目标) / full(整幅)。
参考库 B(实拍)：每帧用"同 obj 且不同 ei"的 blob 特征平均作 prototype。
参考库 A(ImageOGS)：2022 张参考图 noun prototype。
评估：1000 帧 full 特征识别，实例79类 / 名词27类 + A 的 noun级。

用法：python real_ref.py
"""
import os
import sys
import time
import json
import collections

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
    z = np.load(CACHE + '/nat_frames_%d.npz' % N)
    blob, full = z['blob'], z['full']
    meta = json.load(open(CACHE + '/nat_meta_%d.json' % N))
    eps = json.load(open(CACHE + '/ep_index.json'))
    tab = json.load(open(CACHE + '/imogs_table.json'))
    plan = build_plan(eps, tab, 200)
    assert len(plan) == N
    ei = np.array([q['ei'] for q in plan])   # 每帧的 episode 索引
    log('实拍帧 %d  跨 %d 个 episode' % (N, len(set(ei))))

    dino = AutoModel.from_pretrained('facebook/dinov2-base').to(dev).eval()
    with torch.no_grad():
        Fb = F.normalize(dino_feat(dino, blob), dim=1).cpu().numpy()
        Ff = F.normalize(dino_feat(dino, full), dim=1).cpu().numpy()
    log('特征就绪 (%.0fs)' % (time.time() - t0))

    objs = [m['obj'] for m in meta]
    nouns = [m['noun'] for m in meta]
    obj_list = sorted(set(objs))
    noun_list = sorted(set(nouns))
    oi = {o: i for i, o in enumerate(obj_list)}
    ni = {n: i for i, n in enumerate(noun_list)}
    yobj = np.array([oi[o] for o in objs])
    ynoun = np.array([ni[n] for n in nouns])

    def top5(S, y):
        return float((torch.tensor(S).topk(5, dim=1).indices.numpy() == y[:, None]).any(1).mean())

    # ============ 参考库 B：实拍，跨 episode 留一 ============
    def eval_leave_episode(ref_feat, query_feat, y, classes, name, shuffle=False):
        K = len(classes)
        yy = y.copy()
        if shuffle:
            rng = np.random.RandomState(0)
            yy = rng.permutation(yy)   # 负对照：打乱标签
        SUM = np.zeros((N, K, 768), np.float64)
        CNT = np.zeros((N, K), np.float64)
        for c in range(K):
            members = np.where(yy == c)[0]
            for j in members:
                others = members[ei[members] != ei[j]]
                if len(others) == 0:
                    continue
                SUM[j, c] = ref_feat[others].sum(0)
                CNT[j, c] = len(others)
        PROTO = SUM / np.maximum(CNT[:, :, None], 1)
        valid = CNT.sum(1) > 0
        PROTOn = F.normalize(torch.tensor(PROTO, device=dev, dtype=torch.float32), dim=2)
        Qt = torch.tensor(query_feat, device=dev)
        Sim = (PROTOn @ Qt.unsqueeze(-1)).squeeze(-1).cpu().numpy()
        pred = Sim.argmax(1)
        log('  %-22s n=%d top1 %.3f  top5 %.3f  chance %.3f'
            % (name, valid.sum(), float((pred[valid] == y[valid]).mean()),
               top5(Sim[valid], y[valid]), 1.0 / K))

    log('---- 参考库 B（实拍, 跨episode留一）----')
    eval_leave_episode(Fb, Ff, yobj, obj_list, 'blob→full 实例79类')
    eval_leave_episode(Fb, Ff, ynoun, noun_list, 'blob→full 名词27类')
    log('---- 关键对照：同模态 blob→blob（排背景线索）----')
    eval_leave_episode(Fb, Fb, yobj, obj_list, 'blob→blob 实例79类')
    eval_leave_episode(Fb, Fb, ynoun, noun_list, 'blob→blob 名词27类')
    log('---- 负对照：标签打乱（应掉到chance）----')
    eval_leave_episode(Fb, Ff, yobj, obj_list, 'blob→full 打乱标签', shuffle=True)

    # ============ 参考库 A：ImageOGS noun prototype ============
    log('---- 参考库 A（ImageOGS 照片, noun级）----')
    man, names, FEAT, noun_of, CLS, C2I = load_ref()
    FEATn = F.normalize(FEAT, dim=1)
    PROTO_A = {}
    for c in CLS:
        take = np.array([i for i, n in enumerate(names) if noun_of[n] == c], int)
        if len(take):
            PROTO_A[c] = F.normalize(FEATn[take].mean(0).unsqueeze(0), dim=1)
    use = np.array([n in PROTO_A for n in nouns])
    Ft = torch.tensor(Ff[use], device=dev)
    ALLP = torch.stack([PROTO_A[c].squeeze(0) for c in CLS]).to(dev)
    SimA = (Ft @ ALLP.T).cpu().numpy()
    predA = np.array([CLS[k] for k in SimA.argmax(1)])
    log('  full→ImageOGS参考: n=%d top1 %.3f  chance %.3f'
        % (use.sum(), float((predA == np.array(nouns)[use]).mean()), 1.0 / len(CLS)))

    log('总耗时 %.0fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
