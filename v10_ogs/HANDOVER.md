# 交接文档 — 视觉目标搜索/定位项目（2026-11-30）

> 用途：把本工作区传到新节点（cluster39）后，AI 助手读本文档即可无缝继续。
> 请务必把整个 `v10_ogs/` 目录（含 `cache/`）一起传过去；`nav640/` 数据路径见下。

---

## 0. 一句话现状

**目标**：让无人机仅凭视觉（RGBD）自主找到目标并飞过去。
**核心突破（已完成）**：用"实拍参考库"做目标识别可达 **100%**；深度通用检测能分割出目标候选，召回 **99.4%**。
**当前卡点**：从 ~23 个深度候选中**挑出哪个是目标**，监督选择网络 val top1 仅 **0.385**（chance 0.043）。
**下一步**：提升候选选择精度 → 接入飞控。明天（12-01）要接触实机，需要交付可运行 demo。

---

## 1. 项目背景与硬约束（极重要，别跑偏）

1. **拿不到目标方位/坐标**（否则写防撞路线规划直接飞过去就行）。只能用视觉。
2. 数据一直是 **RGBD**（有深度传感器）——之前犯过错：用纯 RGB 的 CLS/patch 硬算位置，走了弯路。**深度是关键信息，别丢掉。**
3. 飞行逻辑（用户描述）：JEPA 负责飞行/避障；叠加一个目标识别模块，输出"目标强度"（正前方最强、越近越强）引导飞向目标。
4. 本任务是"目标在视野里 → 找到它 → 飞过去"，**先不管搜索算法**（转头扫描），聚焦视野内定位。

---

## 2. 数据与资产（路径/结构）

- **RGBD 数据**：`/villa/lct25-srt/nav640/parts/`
  - 74 个分片：`part_XXXXX_rgb.h5`（RGB `(帧,4,3,640,640)` uint8 **CHW**）、
    `part_XXXXX_depth.h5`（depth `(帧,4,320,320)` float16，米）、
    `part_XXXXX_meta.npz`（`ep,frame,txt,gt_sin,gt_cos,gt_dist,gt_visible,yaw,pos,action`）、
    `part_XXXXX.json`（每 ep 的 category/description）。
  - 深度 320，RGB 640 → **目标坐标 ×2**。
  - 单地图 `N_Island_0`；全量 85,074 帧，可见且<15m 有 28,598 帧（训练标注池）。
- **封闭集**：目标只有 **79 个物体**（StaticMeshActor_X），**27 类名词**（txt/category）。
  每个物体在 ImageOGS 有平均 51 张参考图，79/79 全覆盖。
- **参考图库**：`cache/manifest.json`（2022 张 ImageOGS 参考图）+ `cache/feat.npy`（DINOv2 CLS 特征）。
  注意：**ImageOGS 参考图是真实照片/平视特写，和 UE 渲染/俯视实拍差距巨大**（识别只有 16.6%）——别再用它当参考，用实拍参考库。
- **Python 环境**：`/villa/lct25-srt/lewm_versions/v1/.venv/bin/python`（DINOv2/transformers/scipy 都在）。
  换节点后路径可能变，先确认这个 venv 是否还在、能否 import torch+transformers。

---

## 3. 关键实验结论（历史日志都在 *.log）

| 结论 | 数值 | 证据日志/脚本 |
|---|---|---|
| 参考图自检（干净图识别） | top1 **0.806** | log_nat.log |
| 实拍帧用 ImageOGS 识别 | 0.146~0.200 | log_nat/combo.log |
| **实拍参考库识别整图（79类，跨episode留一）** | **1.000** | real_ref.py / real_ref.log |
| 跨距离/跨方位泛化（实拍参考库） | 0.998~1.000 | real_ref_split.py |
| ImageOGS vs 实拍参考库 | 0.166 vs **1.000** | real_ref.py |
| 深度通用凸起检测目标召回 | **99.4%**（~23候选/帧） | depth_candidates.py |
| CLS 滑窗强度场定位 | MAE 26.9° 不如基线 | strength_field.py |
| patch 免训练定位 | hit≤2 仅 8.7% | patch_locate.py |
| 整图识别 vs 局部候选识别 | 100% vs 14% | real_ref / fullchain |
| 监督候选选择 V1（有位置） | val top1 **0.365**（chance 0.043） | selectnet.py / selectnet.log |
| 监督候选选择 V1（纯外观） | val top1 **0.385** | selectnet_nopos.log |
| **监督候选选择 V2（+目标相似度，390帧）** | **val top1 0.449 / top3 0.696**（ep5） | selectnet2.py / selectnet2.log |
| V2 免训练基线（cos排序） | top1 0.240 / top3 0.461 | selectnet2.log |
| 目标位置先验（猜画面中心） | 35.5% 命中 | y 标准差仅0.10 |

V2 结论：加"候选-目标相似度"输入把 val top1 从 0.385 提到 0.449（+6.4点），
top3 0.696（即 70% 情况真值在前3）。**缓存 `cache/selectnet2_feat_15.npz`（31M）已生成**，
后续超参/模型实验秒级复用。ep10 后过拟合，最佳在 ep5。

**最重要诊断**：
- 整图识别 100% 靠的是**场景上下文**（"这个场景里是 X"），孤立小 patch 认不出（14%）。
- 目标在画面垂直方向几乎固定（y≈0.45，std 0.10），网络易学"猜中间"捷径 → 去掉位置输入后反而略升。
- 必须把【整图上下文 + 候选局部外观 + 候选与目标相似度】融合进监督模型。

---

## 4. 脚本清单（按重要性）

**核心/在研：**
- `selectnet2.py` ← **当前主线**：监督候选选择 V2，新增"cos(候选,目标参考)"强输入 + 390帧数据。
  **运行**：`python selectnet2.py 15 30`（采样15帧/分片）。
  **已完成**：val top1 0.449 / top3 0.696（ep5最佳）。缓存 `cache/selectnet2_feat_15.npz`（31M）已生成，
  有此缓存后重跑秒级。pos padding bug 已修。下一步：扩数据(每分片30-50帧) + 调参冲精度。
- `selectnet.py` ← V1（已跑通，val 0.385）。`python selectnet.py 8 40 [use_pos]`。
  缓存 `cache/selectnet_feat_8.npz` 已生成，秒级复现。
- `target_finder.py` ← **实机推理模块**（输入 RGBD + 目标参考 → 位置/距离/动作建议）。
  打分目前用免训练规则；V2 有效后把模型接进去。含 `action_from_target()`（对接 v8 动作空间
  `['forward','ascend','descend','rotl','rotr','stop']`）。

**诊断/验证（已完成，含可复现结论）：**
- `real_ref.py`（实拍参考库100%）、`real_ref_split.py`（泛化）、`depth_candidates.py`（99.4%召回）、
  `fullchain.py`（完整链路，14%，因 crop 问题）、`patch_locate.py`（patch定位8.7%）、
  `strength_field.py`/`strength_realref.py`（CLS强度场失败）、`locate_train.py`（监督定位头，有bug未修：
  gt数组按valid筛过但用原始索引越界，line ~148）。

**早期资产（勿删）**：`native_probe.py`（帧构建/参考图/特征提取的公共函数，`build_plan/load_ref/dino_feat/pre`），
`native_gaze.py`, `combo.py`, `cam4.py`, `ogs_cls.py`, `head_sweep.py`, `calib.py`, `vis_cone.py` 等。

---

## 5. 缓存清单（别重算，很贵）

- `cache/nat_frames_1000.npz`（431M）：1000 帧的 blob(深度切目标)/ctr/full 三种 224 切口。
- `cache/selectnet_feat_8.npz`（18M）：V1 的 214 帧 scene/patch 特征，秒级复现 V1。
- `cache/strength_windows_1000.npz`（2.7G）：1000帧×19方位滑窗（纯CPU预裁，零torch依赖脚本 strength_prep.py）。
- `cache/patch_locate.npz`、`cache/strength_field_1000.npz`、`cache/fullchain.npz`：各诊断实验中间结果。
- `cache/selectnet2_feat_15.npz`：**V2 运行中应生成的缓存（390帧特征），交接时确认是否存在**。

**重要教训**：`strength_prep.py` / `patch_locate.py` 这类预处理脚本**绝对不能 import torch/native_probe**
（torch 会探测 CUDA 碰驱动锁卡进 D 态）——V2/selectnet 训练时才用 torch。

---

## 6. 下一步行动（接手后按序）

1. **确认 V2 结果**：看 `selectnet2.log` 末尾。若 val top1 明显高于 0.385 → 方案有效，扩数据（每分片 30~50 帧）再训。
   若仍 ~0.4 → 标注/候选质量是瓶颈，转做数据清洗 + 难负样本挖掘。
2. **把最优模型接入 `target_finder.py`**：加 `score_model` 模式，加载训练好的 SelectNet2 权重。
3. **扩数据量**：全量 28K 帧（现在 390 帧），同一物体在无数场景出现 → 位置与物体解耦，外观成主线索。
4. **多帧时序平滑**：连续帧对同一目标投票，提升实机稳定性。
5. **交付 demo**：`target_finder.py` 输入实机 RGBD，输出目标像素位置+距离+动作，配合飞控。

---

## 7. 环境/操作备忘

- 前台跑长命令会被判"长跑"跳过 → 用 `nohup ... > log 2>&1 &` 后台跑，再 `tail log`。
- 命令格式：正常工具调用即可，别在参数里插入多余字符。
- 本节点（cluster41）GPU 曾被别人占满（8 卡 100%），导致提特征从 27s 变 7min；
  新节点先 `nvidia-smi` 看是否空闲。
- 曾发生 GPU 驱动死锁（load 350、300+ D态）——若新节点也这样，需管理员重启，**不是代码问题**。
- 当前 V2 若还在跑，PID 见 `pgrep -af selectnet2.py`；交接时决定是等它还是杀了在新节点重跑。

---

## 8. 给新节点的关键提示

本文档写完时，`selectnet2.py` 刚修复 pos padding bug 重跑。接手第一件事：
```bash
cd <新工作区>/v10_ogs
tail -20 selectnet2.log        # 看 V2 出没出结果
ls -lh cache/selectnet2_feat_15.npz   # 缓存是否生成
```
如果没出结果且新节点 GPU 空闲，直接：
```bash
/villa/lct25-srt/lewm_versions/v1/.venv/bin/python -u selectnet2.py 15 30 > selectnet2.log 2>&1 &
```
（注意换节点后 venv 路径可能不同，先确认。）
