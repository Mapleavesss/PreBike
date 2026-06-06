# Phase 2 修改计划：从 R²=0.16 → 0.35+

> **Phase 1 结果**：ST-GNN 跑通，R²=0.1641（demo 是 -0.08）  
> **Phase 2 目标**：R² > 0.35，完整基线对比表，消融实验  
> **日期**：2025-06-05

---

## Phase 1 产出回顾

| 指标 | Demo (旧) | Phase 1 (新) |
|------|-----------|-------------|
| R² | -0.08 | **0.1641** |
| RMSE | — | 2.71 |
| MAE | — | 1.57 |
| 训练 epoch | 10 | 118（早停） |
| 数据量 | 1 月 | 3 月 |
| 天气特征 | 无 | 4 维 |
| GPU | CPU | CUDA ✅ |
| 切分 | random | 时间序列 ✅ |
| 基线 | 无 | HA 完成 |

---

## 为什么 R² 只有 0.16？根因分析

### 主因：梯度更新次数太少

| 对比 | 正常 mini-batch | Phase 1 全量 batch |
|------|----------------|-------------------|
| Batch 大小 | 32 | 54,947 |
| Batch/epoch | ~1,717 | **1** |
| 梯度更新 (200 epoch) | ~343,000 | **118** |

全量 batch 的原因是 GCN 图卷积要求 `edge_index` 能索引到所有 262 个站点，但我们把站×时间打平了，只能全量喂。

### 次因

- `hidden_dim=64` 偏小（91K 参数）
- Spatial Conv 在全量 batch 中语义错误（混合了不同时间窗的站点特征）
- 缺少 `statsmodels` 和 `xgboost`，ARIMA/XGBoost 基线未完成

---

## Phase 2 修改清单

### Step 1: 数据加载重构 🔴 最优先

**文件**：`scripts/run_pipeline.py` 的 `_make_loader`，`src/features/graph_builder.py`

**核心思路**：不再打平站×时间，而是保持按时间窗口分组。

```
当前：x shape = (54947, 12, 18)  →  1 batch（全量）
改造：x shape = (54947, 12, 18)  →  按时间排序 → batch_size=262 站点
      → 54947/262 ≈ 210 batch/epoch
      → 210 × 200 epoch = 42,000 次梯度更新
```

**具体做法**（改动最小，不改 graph_builder）：

在 `_make_loader` 中，不对数据做 shuffle（保持时间顺序），设置 `batch_size=262`（= 站点数，也是图节点数）。这样每批里有 262 个样本，edge_index 能正确索引。

```python
# run_pipeline.py _make_loader
# 关键：batch_size = num_stations = 262，不 shuffle
batch_size = len(set(train_graph.get("station_ids", range(262))))  # = 262
dataset = TensorDataset(gd["x"], gd["y"])
return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
```

**影响**：每批 262 样本，edge_index 能完整索引 0..261 → GCN 语义正确。210 batch/epoch → 42000 次更新 → 质的飞跃。

---

### Step 2: 模型参数增强

**文件**：`config/default.yaml`

```yaml
model:
  hidden_dim: 128           # 64 → 128，参数 91K → 280K
  num_layers: 4             # 3 → 4，更深
  dropout: 0.2              # 0.1 → 0.2，防过拟合
  lr: 0.0005                # 0.001 → 0.0005
  kernel_size: 3            # 保持不变
  batch_size: 262           # 自动 = 站点数
  max_epochs: 200           # 不变
  patience: 30              # 20 → 30（更多 batch 需要更长耐心）
  adj_smoothness_lambda: 0.01  # 恢复平滑正则（现在 batch 语义正确了）
```

**同时改 `stgnn_model.py`**：
- 恢复 `adj_smoothness_lambda > 0` 的平滑损失
- scheduler 改为 `ReduceLROnPlateau`（比 CosineWarmRestarts 适合全 batch）

---

### Step 3: 补全基线 + 安装依赖

```powershell
# 用 python subprocess 绕过代理（和装 torchvision 一样的方式）
python -c "
import os, subprocess, sys
env = os.environ.copy()
env['NO_PROXY'] = '*'
subprocess.run([sys.executable, '-m', 'pip', 'install', 'statsmodels', 'xgboost',
    '-i', 'https://pypi.tuna.tsinghua.edu.cn/simple', '--proxy', ''], env=env)
"
```

装完后 4 个基线全部可用：
| 基线 | 状态 |
|------|------|
| Historical Average | ✅ 已有 |
| ARIMA(1,0,1) | ❌ 缺 statsmodels |
| XGBoost | ❌ 缺 xgboost（fallback GBRT 太慢） |
| LSTM | ✅ 代码就绪 |

---

### Step 4: 消融实验 —— 无天气对照组

**文件**：`config/default.yaml`

```yaml
features:
  use_weather: false  # 关闭天气特征
```

跑一次完整 pipeline，单独记录结果：

```powershell
python scripts/run_pipeline.py features.use_weather=false experiment_name=ablation_no_weather
```

对比：
| 实验 | 配置 | 预期 R² |
|------|------|---------|
| 完整 ST-GNN | 4 维天气 + 18 维特征 | 0.35+ |
| 无天气 | 14 维特征（去掉温度/雨量/风速/湿度） | 0.30 |

差值 = 天气特征对预测精度的独立贡献。在论文中可写为 ablation study 的关键论据。

---

### Step 5: 恢复 Smoothness Loss

**文件**：`src/models/stgnn/stgnn_model.py`

Phase 1 中 `adj_smoothness_lambda=0.0` 是为了绕过全量 batch 导致的 edge_index 越界。Step 1 修好后，每批 262 样本能正确索引，恢复 `lambda=0.01`：

```python
# _shared_step 中恢复完整逻辑
smooth_loss = self._adj_smoothness_loss(y_hat, self.edge_index, self.edge_weight)
total_loss = mae_loss + 0.01 * smooth_loss
```

---

### Step 6: 学习率调度器切换

**文件**：`src/models/stgnn/stgnn_model.py` 的 `configure_optimizers`

`CosineAnnealingWarmRestarts(T_0=10)` 在全 batch 下每个 restarts 周期只有 10 次更新 → 几乎不生效。改用：

```python
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=10
)
```

---

## 执行顺序

```
Step 1 (数据加载) → Step 2 (参数) → Step 5 (平滑) → Step 6 (调度器)
                    ↓
              Step 3 (装包+基线)
                    ↓
              Step 4 (消融实验)
```

**预计耗时**：数据改造 30 分钟 + 训练 10 分钟 + 基线 5 分钟 + 消融 10 分钟 ≈ **1 小时**

---

## 预期效果

| 指标 | Phase 1 | Phase 2 预期 | 理由 |
|------|---------|-------------|------|
| R² | 0.16 | **0.35+** | 42000 次梯度更新 vs 118 次 |
| RMSE | 2.71 | **~1.80** | 空间 conv 语义正确 + 模型更大 |
| 基线表 | 只 HA | **完整 5 行** | statsmodels + xgboost |
| 消融 | 无 | **无天气组** | 量化天气贡献 |
| 平滑正则 | 禁用 | **lambda=0.01** | batch 结构修复 |
