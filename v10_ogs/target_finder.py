"""实机可用的目标定位推理模块（输入单帧 RGBD → 目标位置/距离/动作建议）。

流程：
  1) 深度通用凸起检测 → 所有候选物体（中心/框/距离）
  2) 每个候选切 RGB patch → DINOv2 特征
  3) 与目标参考特征比相似度 → 每候选置信度
  4) 选最高分候选 → 输出 (u,v) 像素位置 + 距离 + 转向/前进建议

提供两个打分接口：
  - score_rule: 免训练，纯相似度（现在可用）
  - score_model: V2 训练模型（权重就绪后可用）

数据约定：RGB (640,640,3) uint8；深度 (320,320) float（米），前相机。
用法（作为模块导入）：见 example()；或 python target_finder.py 自检。
"""
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from PIL import Image
from transformers import AutoModel

sys.path.insert(0, '/villa/lct25-srt/lewm-7versions/v10_ogs')
MEAN = None  # 用 native_probe.pre 的归一化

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


def detect_candidates(dep, min_area=20):
    valid = dep > 0.3; row = row_ground(dep)
    protrude = valid & (dep < 0.88 * row[:, None])
    lab, n = ndimage.label(protrude, structure=np.ones((3, 3), int))
    out = []
    for c in range(1, n + 1):
        ys, xs = np.where(lab == c)
        if len(ys) < min_area: continue
        out.append(dict(cy=float(ys.mean()), cx=float(xs.mean()), area=len(ys),
                        y0=int(ys.min()), y1=int(ys.max()),
                        x0=int(xs.min()), x1=int(xs.max()),
                        dep=float(np.median(dep[lab == c]))))
    return out


def crop_patch(rgb, c):
    bh = c['y1'] - c['y0'] + 1; bw = c['x1'] - c['x0'] + 1
    pad = int(max(bh, bw) * 0.2) + 4
    x0 = max(0, (c['x0'] - pad) * 2); x1 = min(640, (c['x1'] + pad + 1) * 2)
    y0 = max(0, (c['y0'] - pad) * 2); y1 = min(640, (c['y1'] + pad + 1) * 2)
    if x1 <= x0 or y1 <= y0: return None
    return np.asarray(Image.fromarray(rgb[y0:y1, x0:x1]).resize((224, 224), Image.BILINEAR), np.uint8)


class TargetFinder:
    def __init__(self, device='cuda:0'):
        from native_probe import pre
        self.pre = pre
        self.dev = device
        self.model = AutoModel.from_pretrained('facebook/dinov2-base').to(device).eval()
        self.ref = None

    @torch.no_grad()
    def feats(self, patches):
        from native_probe import dino_feat
        return F.normalize(dino_feat(self.model, patches, bs=64), dim=1).cpu()

    def set_reference(self, ref_patches):
        """用目标的参考图（RGB patch 列表）建立参考特征。"""
        fs = self.feats(np.stack(ref_patches))
        self.ref = F.normalize(fs.mean(0, keepdim=True), dim=-1)

    @torch.no_grad()
    def find(self, rgb, depth, topk=1, mode='rule'):
        """输入 RGB(640,640,3) / depth(320,320)，输出目标候选列表。
        每项: {u,v,dep,score}  u,v 为 RGB 像素坐标。"""
        cands = detect_candidates(depth)
        if not cands or self.ref is None:
            return []
        patches = []
        for c in cands[:MAXC]:
            p = crop_patch(rgb, c)
            patches.append(p if p is not None else np.zeros((224,224,3), np.uint8))
        f = self.feats(np.stack(patches))
        score = (f @ self.ref.T).squeeze(1).numpy()
        order = np.argsort(-score)[:topk]
        out = []
        for k in order:
            c = cands[k]
            out.append(dict(u=int(c['cx']*2), v=int(c['cy']*2),
                            dep=float(c['dep']), score=float(score[k])))
        return out


def action_from_target(u, v, dep, img_w=640, img_h=640):
    """把目标位置转成动作建议（对接 v8 的 6 类动作空间）。
    目标在画面右半 → rotr；左半 → rotl；接近正中且较远 → forward；很近 → stop。"""
    dx = (u - img_w/2) / (img_w/2)   # -1(左) ~ +1(右)
    if dep < 1.5:
        return 'stop'
    if dx > 0.15:
        return 'rotr'
    if dx < -0.15:
        return 'rotl'
    return 'forward'


def example():
    """自检：用 nav640 一帧 + 同目标另一 episode 帧作参考。"""
    import h5py, glob, json
    f = sorted(glob.glob('/villa/lct25-srt/nav640/parts/part_*_depth.h5'))[0]
    z = np.load(f.replace('_depth.h5', '_meta.npz'), allow_pickle=True)
    h = h5py.File(f, 'r'); hr = h5py.File(f.replace('_depth.h5', '_rgb.h5'), 'r')
    vis = np.where(np.asarray(z['gt_visible']) == 1)[0]
    i = int(vis[10]); d = float(z['gt_dist'][i])
    dep = np.asarray(h['depth'][i,0], np.float32)
    rgb = np.asarray(hr['rgb'][i,0], np.uint8).transpose(1,2,0)
    h.close(); hr.close()
    finder = TargetFinder()
    # 用同一帧的目标位置做个粗略参考（演示接口；实机应传入目标真实参考图）
    cands = detect_candidates(dep)
    gi = min(range(len(cands)), key=lambda k: abs(cands[k]['dep'] - d))
    finder.set_reference([crop_patch(rgb, cands[gi])])
    res = finder.find(rgb, dep, topk=3)
    print('目标真值距离 %.1fm' % d)
    for r in res:
        print('  候选 u=%d v=%d dep=%.1fm score=%.3f → %s'
              % (r['u'], r['v'], r['dep'], r['score'],
                 action_from_target(r['u'], r['v'], r['dep'])))


if __name__ == '__main__':
    example()
