"""监督式候选选择 V2：补上关键输入"候选与目标参考的相似度"。

V1 只给了 [候选CLS, 整图CLS, 位置]，缺了最直接的"这个候选像不像目标"。
V2 显式计算 cos(候选特征, 目标参考特征) 作为强输入。
目标参考 = 同 txt 跨 episode 的真值目标候选特征平均（留一）。

同时验证免训练基线：直接用该相似度排序候选的 top1（看信号本身强度）。

缓存：selectnet2_feat_<SAMPLE>.npz 存 scenes/patches 特征 + txt/gi/ep/n，
     之后所有模型/超参实验秒级复用。

用法：python selectnet2.py [每分片采样帧数] [epochs]
"""
import os
import sys
import glob
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import h5py
from scipy import ndimage
from PIL import Image
from transformers import AutoModel

sys.path.insert(0, '/villa/lct25-srt/lewm-7versions/v10_ogs')
from native_probe import log, pre, dino_feat, dev

NAV = '/villa/lct25-srt/nav640/parts'
CACHE = '/villa/lct25-srt/lewm-7versions/v10_ogs/cache'
SAMPLE = int(sys.argv[1]) if len(sys.argv) > 1 else 15
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 30
MAXC = 60


def row_ground(dep):
    valid = dep > 0.3
    with np.errstate(all='ignore'):
        row = np.nanmedian(np.where(valid, dep, np.nan), axis=1)
    idx = np.where(np.isfinite(row))[0]
    if len(idx) > 10:
        row = np.interp(np.arange(dep.shape[0]), idx, row[idx])
    else:
        row = np.full(dep.shape[0], np.nanmedian(dep[valid]) if valid.any() else 0)
    return row


def detect(dep, min_area=20):
    valid = dep > 0.3; row = row_ground(dep)
    protrude = valid & (dep < 0.88 * row[:, None])
    lab, n = ndimage.label(protrude, structure=np.ones((3, 3), int))
    out = []
    for c in range(1, n + 1):
        ys, xs = np.where(lab == c)
        if len(ys) < min_area: continue
        out.append((float(ys.mean()), float(xs.mean()), len(ys),
                    int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()),
                    float(np.median(dep[lab == c]))))
    return out


def gt_center(dep, d):
    valid = dep > 0.3; tol = max(0.6, 0.12 * d); row = row_ground(dep)
    m = valid & (np.abs(dep - d) < tol) & (dep < 0.88 * row[:, None])
    lab, n = ndimage.label(m, structure=np.ones((3, 3), int))
    if n == 0: return None
    sz = np.bincount(lab.ravel()); sz[0] = 0; k = int(sz.argmax())
    if sz[k] < 16: return None
    ys, xs = np.where(lab == k)
    return float(ys.mean()), float(xs.mean())


def crop_patch(rgb, c):
    cy, cx, area, y0d, y1d, x0d, x1d, dep_val = c
    bh, bw = y1d - y0d + 1, x1d - x0d + 1
    pad = int(max(bh, bw) * 0.2) + 4
    x0 = max(0, (x0d - pad) * 2); x1 = min(640, (x1d + pad + 1) * 2)
    y0 = max(0, (y0d - pad) * 2); y1 = min(640, (y1d + pad + 1) * 2)
    if x1 <= x0 or y1 <= y0:
        return None
    return np.asarray(Image.fromarray(rgb[y0:y1, x0:x1]).resize((224, 224), Image.BILINEAR), np.uint8)


class SelectNet2(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        # 输入: cand(768) + scene(768) + sim(1) + pos(3)
        self.net = nn.Sequential(
            nn.Linear(dim * 2 + 4, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 1))

    def forward(self, cand, scene, sim, pos):
        B, C, _ = cand.shape
        sc = scene.unsqueeze(1).expand(-1, C, -1)
        x = torch.cat([cand, sc, sim.unsqueeze(-1), pos], dim=-1)
        return self.net(x).squeeze(-1)


def main():
    t0 = time.time()
    cachefile = CACHE + '/selectnet2_feat_%d.npz' % SAMPLE
    if os.path.exists(cachefile):
        log('载入缓存 %s' % os.path.basename(cachefile))
        cz = np.load(cachefile, allow_pickle=True)
        FP, FS = torch.tensor(cz['FP']), torch.tensor(cz['FS'])
        cpos = cz['cpos']; gi = cz['gi']; txt = cz['txt']; ep = cz['ep']; n_arr = cz['n']
        N = len(gi)
    else:
        files = sorted(glob.glob(NAV + '/part_*_depth.h5'))
        rng = np.random.RandomState(0)
        records = []
        for fi, f in enumerate(files):
            zb = np.load(f.replace('_depth.h5', '_meta.npz'), allow_pickle=True)
            vis = np.where(np.asarray(zb['gt_visible']) == 1)[0]
            sel = rng.choice(vis, min(SAMPLE, len(vis)), replace=False)
            hd = h5py.File(f, 'r'); hr = h5py.File(f.replace('_depth.h5', '_rgb.h5'), 'r')
            for i in sel:
                d = float(zb['gt_dist'][i])
                if d > 20 or d < 0.5: continue
                dep = np.asarray(hd['depth'][i, 0], np.float32)
                rgb = np.asarray(hr['rgb'][i, 0], np.uint8)
                if rgb.ndim == 3 and rgb.shape[0] == 3: rgb = rgb.transpose(1, 2, 0)
                if rgb.shape[:2] != (640, 640):
                    rgb = np.asarray(Image.fromarray(rgb).resize((640, 640), Image.BILINEAR))
                gt = gt_center(dep, d); cands = detect(dep)
                if gt is None or not cands: continue
                gy, gx = gt
                bi, best = -1, 1e9
                for k, c in enumerate(cands):
                    dd = ((c[0]-gy)**2 + (c[1]-gx)**2)**0.5
                    if dd < best: best, bi = dd, k
                if best > 20 or bi >= MAXC: continue
                patches = []
                for c in cands[:MAXC]:
                    p = crop_patch(rgb, c)
                    patches.append(p if p is not None else np.zeros((224,224,3),np.uint8))
                records.append(dict(ep=int(zb['ep'][i]), txt=int(zb['txt'][i]),
                    scene=np.asarray(Image.fromarray(rgb).resize((224,224),Image.BILINEAR),np.uint8),
                    patches=patches,
                    pos=np.array([[c[1]/320,c[0]/320,min(c[7],20)/20] for c in cands[:MAXC]],np.float32),
                    gi=bi, n=len(patches)))
            hd.close(); hr.close()
            if (fi+1)%20==0: log('采样 %d/%d (%.0fs)'%(fi+1,len(files),time.time()-t0))
        N=len(records)
        log('采集 %d 帧，平均候选 %.0f' % (N, np.mean([r['n'] for r in records])))
        dino = AutoModel.from_pretrained('facebook/dinov2-base').to(dev).eval()
        scenes = np.stack([r['scene'] for r in records])
        allp = np.concatenate([np.stack(r['patches']) for r in records])
        log('提特征 scene %d + patch %d (%.0fs)'%(N,len(allp),time.time()-t0))
        with torch.no_grad():
            FS = F.normalize(dino_feat(dino, scenes, bs=64), dim=1).cpu()
            FP = F.normalize(dino_feat(dino, allp, bs=64), dim=1).cpu()
        cpos = np.zeros((N, MAXC, 3), np.float32)
        for j, r in enumerate(records):
            cpos[j, :r['n']] = r['pos']
        gi = np.array([r['gi'] for r in records]); txt = np.array([r['txt'] for r in records])
        ep = np.array([r['ep'] for r in records]); n_arr = np.array([r['n'] for r in records])
        np.savez(cachefile, FP=FP.numpy(), FS=FS.numpy(), cpos=cpos,
                 gi=gi, txt=txt, ep=ep, n=n_arr)
        log('缓存已写 %s' % os.path.basename(cachefile))

    # 组装每帧候选特征块 + 参考特征（同txt跨episode真值候选，留一）
    offsets = np.concatenate([[0], np.cumsum(n_arr)])
    cand_blocks = []
    ref = torch.zeros(N, 768)
    for j in range(N):
        s, e = offsets[j], offsets[j+1]
        cb = torch.zeros(MAXC, 768)
        cb[:n_arr[j]] = FP[s:e]
        cand_blocks.append(cb)
        # 同 txt 不同 episode 的真值候选特征作参考
        peers = np.where((txt==txt[j]) & (ep!=ep[j]))[0]
        if len(peers):
            refs = torch.stack([FP[offsets[q]+gi[q]] for q in peers])
            ref[j] = refs.mean(0)
    candF = torch.stack(cand_blocks)   # (N,MAXC,768)
    ref = F.normalize(ref, dim=-1)
    # 候选-参考相似度 (N,MAXC)
    sim = torch.einsum('nch,nh->nc', candF, ref)
    # 位置
    posF = torch.zeros(N, MAXC, 3)
    posF[:, :] = torch.tensor(cpos)
    mask = torch.arange(MAXC)[None,:] < torch.tensor(n_arr)[:,None]
    y = torch.tensor(gi)

    # ==== 免训练基线：直接用 sim 排序 ====
    sim_np = sim.numpy()
    okref = ref.norm(dim=1) > 0
    ranks = np.array([(sim_np[j] > sim_np[j,gi[j]]).sum() for j in range(N) if okref[j]])
    nok = okref.sum()
    log('---- 免训练：cos(候选,目标参考) 排序 ----')
    log('  n=%d top1=%.3f top3=%.3f 中位排名%.1f (chance≈1/%.0f)'
        % (nok, (ranks==0).mean(), (ranks<3).mean(), np.median(ranks)+1, np.mean(n_arr)))

    # ==== 训练 ====
    eps_u = np.unique(ep); rng = np.random.RandomState(0); rng.shuffle(eps_u)
    valeps = set(eps_u[:int(len(eps_u)*0.2)])
    tr = np.array([j for j in range(N) if ep[j] not in valeps and okref[j]])
    va = np.array([j for j in range(N) if ep[j] in valeps and okref[j]])
    log('train %d val %d' % (len(tr), len(va)))

    model = SelectNet2().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    CF, SF, SM, PF, MD, YD, RF = [x.to(dev) for x in [candF,FS,sim,posF,mask,y,ref]]
    best = 0
    for e in range(EPOCHS):
        model.train(); perm = torch.randperm(len(tr)); tot=0
        for s in range(0,len(perm),64):
            b = tr[perm[s:s+64]]
            lg = model(CF[b],SF[b],SM[b],PF[b]).masked_fill(~MD[b],-1e4)
            loss = F.cross_entropy(lg,YD[b])
            opt.zero_grad(); loss.backward(); opt.step(); tot+=loss.item()*len(b)
        if (e+1)%5==0 or e==0:
            model.eval()
            with torch.no_grad():
                vl = model(CF[va],SF[va],SM[va],PF[va]).masked_fill(~MD[va],-1e4)
            t1=(vl.argmax(1)==YD[va]).float().mean().item()
            t3=(vl.topk(3,1).indices==YD[va,None]).any(1).float().mean().item()
            best=max(best,t1)
            log('  ep%02d loss=%.3f val_top1=%.3f val_top3=%.3f (%.0fs)'%(e+1,tot/len(tr),t1,t3,time.time()-t0))
    log('最佳 val_top1=%.3f | 总耗时 %.0fs'%(best,time.time()-t0))


if __name__=='__main__':
    main()
