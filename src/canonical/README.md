# `src/canonical` — 锁定的唯一真值定义（single source of truth）

本包锁定跨细胞绝缘评分（IS）偏差基准的全部定义，**废弃**先前所有 deviation/M0/metric 实现
（`mapping_transfer/transfer_metrics.py` Def B、`mapping_transfer/deviation_eval.py` Def A、
`scripts/statistics/*`）。下游一律从本包导入。

## 锁定定义

- **M0(locus)** = 在该位点对 source 细胞真值 raw IS 取均值。train/val 角色用 source 内留一
  （leave-one-out）；test 角色用完整 source 均值（target 不参与），且 test 位点**仅当在全部 3 个
  source 细胞均存在时纳入**（`count == n_source`）。实现见 `consensus.py`。
- **所有模型预测 raw IS**（`normalization.py`：无 target 变换，输入 clip ±5）。
- **deviation** = `pearson(pred − M0, y − M0)`，逐细胞，NaN 保护（`metrics.deviation_pearson`）。
- **m0_pearson** = `pearson(M0, y)`：膨胀量（pooled 看着高的来源）。
- 划分冻结：val=chr8；test=chr11,16,22；train=其余。LOCO：source=其余 3 细胞，target 留出，
  target 标签从不进入 train/val/early-stop/model-selection。seeds=42/43/44（`splits.py`）。
- 统计：block-bootstrap 95% CI（B=2000，≥50-bin 连续块，不跨染色体）+ AR(1) n_eff + Fisher CI +
  跨"方法×细胞"网格 BH-FDR（`stats.py`）。

## 辅助诊断：affine-M0 floor 与 partial correlation

对常数（或任意 affine-in-M0）预测子 `pred = a·M0 + b`，有
`pred − M0 = (a−1)·M0 + const`，于是
`deviation = pearson((a−1)M0, y − M0) = sign(a−1)·corr(M0, y − M0)`，
其上确界为 **deviation_floor = |corr(M0, y − M0)|**——**完全不含细胞特异信息**，纯粹来自
regression-to-mean 几何。实测 test 集（`results/canonical/m0_null_table.json`）：

| 细胞 | m0_pearson 膨胀 | deviation_FLOOR |
|---|---|---|
| H1-hESC | 0.823 | 0.224 |
| GM12878 | 0.845 | **0.492** |
| IMR-90 | 0.842 | 0.299 |
| K562 | 0.823 | 0.310 |

这些量用于诊断模型是否利用了 regression-to-mean 方向，但**不替换用户锁定的 headline**：

- **deviation_floor**（`metrics.deviation_floor`）：M0-only 预测子的 deviation 上确界。
- **deviation_gain**（`metrics.deviation_gain`）= deviation − floor：raw deviation 是否超过平凡 M0-收缩。
  注意：当 floor 很高时，即便模型捕获了正交细胞信号，gain 也可能≈0（见下），故 gain 仅作次级 lens。
- **partial_deviation**（`metrics.partial_deviation`）= `partial_corr(pred−M0, y−M0 | M0)`：
  控制 M0 后的偏相关，**直接度量"超出共识的细胞特异技能"**——affine-in-M0 预测子 → ≈0；
  捕获正交细胞信号的预测子 → 显著>0。这是最干净、抗审稿的 beyond-M0 技能度量。

## 锁定的 “broadly beats M0” 判据

四细胞全部使用 raw `deviation_pearson = corr(pred-M0, y-M0)`，并满足：

1. point deviation >= 0.10；
2. block-bootstrap 95% CI lower >= 0.05；
3. BH-FDR < 0.05。

M0 的预测 deviation 为零。`partial_deviation` 和 `deviation_floor` 仅作辅助诊断，
不得用于替代 headline 或宣布通过。

### 现有残差模型在该判据下的实测（`results/canonical/prior_model_vs_floor.json`，3-seed 均值，canonical M0）

| 细胞 | raw deviation | floor | partial_deviation (CI-lo) | (1) partial>0 | (2) dev>floor |
|---|---|---|---|---|---|
| H1-hESC | 0.490 | 0.224 | +0.464 (+0.431) | ✓ | ✓ |
| GM12878 | 0.331 | 0.492 | +0.351 (+0.296) | ✓ | **✗（低于 floor）** |
| IMR-90 | 0.518 | 0.299 | +0.617 (+0.588) | ✓ | ✓ |
| K562 | 0.385 | 0.310 | +0.241 (+0.164) | ✓ | ✓（margin 小）|

即：现有模型在**判据 (1)** 已 4/4 正（含 GM12878 +0.35），但在**判据 (2)** 仅 3/4——GM12878 的
raw deviation 低于其 0.49 floor（模型捕获了正交信号，却未利用 GM 巨大的 regression-to-mean 方向）。
这与项目历史"仅 2/4"的 pooled-gain lens 在符号上一致。**PHASE C 的攻坚目标 = 让 GM12878 越过其 floor
并在四细胞维持清晰 margin；若不可达则按 goal 给出严格证据。**
