# 目标强度场验证 — 运行说明

## 背景与约束
- 拿不到目标方位/坐标，只能用视觉识别。
- 本实验验证"可见范围内，视觉识别能否产出可用的目标强度场"：
  滑窗 → DINOv2 特征 → 与目标 noun 参考 prototype 的余弦相似 → 1D 强度曲线。
- 峰值应落在真值目标方位；峰值强度应随接近而增强。
- 方位真值（Y）仅用于评估，绝不进模型。

## 当前进度（2026-11-24）
- 阶段1（纯CPU预裁）：**已完成**。
  - `cache/strength_windows_1000.npz`（2.7G）= 1000帧 × 19方位窗 × 224×224×3。
  - 1000/1000 有效，0 失败。生成脚本 `strength_prep.py`（零 torch 依赖）。
- 阶段2（GPU推理）：**待运行**，等 GPU 驱动恢复。

## GPU 恢复后，只需执行阶段2
```bash
cd /villa/lct25-srt/lewm-7versions/v10_ogs
/villa/lct25-srt/lewm_versions/v1/.venv/bin/python -u strength_field.py 200 > strength_field.log 2>&1
tail -40 strength_field.log
```
预期输出三段：
1. **峰值定位**：MAE / 中位误差 / ±10° ±15° ±30° 命中率，及"恒答0°"基线。
2. **峰值强度 vs 距离**：Pearson 相关（期望负值=越近越强）+ 各距离桶的强度与误差。
3. **峰值锐度**：峰值/均值信噪比中位数。

结果存 `cache/strength_field_1000.npz`（S, Y, D, NOUN, CAND）。

## 若需重新预裁（换了数据或参数）
```bash
# 注意：strength_prep.py 绝对不能 import torch/transformers/native_probe
#      否则会碰 NVIDIA 死锁驱动、卡进 D 态（已踩坑）。
/villa/lct25-srt/lewm_versions/v1/.venv/bin/python -u strength_prep.py 200
```
`strength_field.py` 依赖 `native_probe`（含 torch），只能在 GPU 正常时用。

## 判据（实验是否通过）
- 定位：hit±15° 明显 > 恒答0° 基线 → 强度场能指示方向。
- 距离：Pearson corr 显著 < 0 → 越近越强的假设成立。
- 若两项都成立，说明视觉识别可产出可用强度场，可进入下一步（接入 JEPA 动作头）。
