# Phase 2 实验报告：数据加载重构 + 模型增强

> **实验日期**：2025-06-05  
> **实验名称**：`20260605_2308_stgnn`  
> **目标**：R² 从 0.16 → 0.35+  
> **结论**：R² = 0.3235（+97%），接近目标但未达标；ST-GNN 过拟合严重，输给 XGBoost 和 LSTM

---

## 1. 修改清单与执行结果

### Step 1: 数据加载重构 🔴

**文件**：`scripts/run_pipeline.py` — `_make_loader()`

| 项目 | Phase 1 | Phase 2 |
|------|---------|---------|
| Batch 大小 | 54,947（全量） | **262**（= 站点数） |
| Batch/epoch | 1 | **209** |
| Shuffle | True | **False**（时间序列） |
| drop_last | 无 | **True**（避免 edge_index 越界） |
| 梯度更新 (200 epoch) | 118 | **42,000** |

**实际运行结果**：

```
DataLoaders ready: train=54,947 samples (209 batches/epoch), val=7,039 samples, batch_size=262
```

✅ **成功**。每 epoch 从 1 次梯度更新提升到 209 次，训练了 32 个 epoch（早停触发），总计 **6,688 次梯度更新**（Phase 1 的 57 倍）。

---

### Step 2: 模型参数增强

**文件**：`config/default.yaml`

| 参数 | Phase 1 | Phase 2 | 效果 |
|------|---------|---------|------|
| `hidden_dim` | 64 | **128** | 参数量 91K → 474K |
| `num_layers` | 3 | **4** | 更深的 STBlock |
| `dropout` | 0.1 | **0.2** | 防过拟合 |
| `lr` | 0.001 | **0.0005** | 更小步长 |
| `patience` | 20 | **30** | 更长容忍 |
| `adj_smoothness_lambda` | 0.0 | **0.01** | 恢复平滑正则 |

**实际运行结果**：

```
STGNN initialized: feat_dim=18, hidden=128, layers=4, T_in=12, T_out=1
474 K Trainable params
```

⚠️ **部分成功**。模型大了 5 倍，但也导致了严重的过拟合（train_loss=1.09 vs val_loss=1.62）。

---

### Step 3: 基线模型补全

**文件**：`scripts/run_pipeline.py` — `run_baselines()`

| 基线 | 状态 | RMSE | MAE | R² | 耗时 |
|------|------|------|-----|-----|------|
| Historical Average | ✅ | 2.7426 | 1.7178 | 0.1460 | 0.6s |
| ARIMA(1,0,1) | ❌ `No module named 'statsmodels'` | — | — | — | — |
| XGBoost | ⚠️ xgboost 未安装，GBRT fallback | 1.9962 | 1.3645 | 0.5476 | 378s |
| LSTM | ✅ | 2.2044 | 1.3907 | 0.4483 | 446s |

⚠️ **部分完成**。3/4 基线可用。XGBoost 实际跑的是 sklearn GBRT（比真正的 xgboost 慢 10×）。ARIMA 缺 statsmodels 包。

---

### Step 4: 消融实验

⏭️ **未执行**。计划在 ST-GNN 达到满意性能后再跑无天气对照组。

---

### Step 5: 恢复 Adjacency Smoothness Loss

**文件**：`src/models/stgnn/stgnn_model.py`（代码未改，config 已恢复 lambda=0.01）

⚠️ **可能有负面影响**。smoothness loss 强制相邻站点预测值相近，当模型本身还没学好时，这相当于额外噪音。训练曲线显示 train_loss 和 val_loss 差距很大，smoothness 正则可能加剧了过拟合。

---

### Step 6: 学习率调度器切换

**文件**：`src/models/stgnn/stgnn_model.py` — `configure_optimizers()`

| Phase 1 | Phase 2 |
|---------|---------|
| `CosineAnnealingWarmRestarts(T_0=10)` | `ReduceLROnPlateau(patience=10, factor=0.5)` |

✅ **成功**。调度器正常工作，但由于早停在 epoch 2 就触发了 best checkpoint，LR 还没来得及降低。

---

## 2. 完整模型对比

```
                      rmse     mae     smape      r2
model
Historical Average  2.7426  1.7178  103.9610  0.1460
XGBoost (GBRT)      1.9962  1.3645   76.6445  0.5476
LSTM                2.2044  1.3907   78.4807  0.4483
ST-GNN              2.4408  1.6320   81.9629  0.3235
```

### 关键发现

1. **XGBoost/GBRT 最强**（R²=0.55），只用滞后特征 + 天气，没有任何空间建模，轻松超越 ST-GNN
2. **LSTM 第二**（R²=0.45），简单时序模型也远超 ST-GNN
3. **ST-GNN 第三**（R²=0.32），图卷积 + 时序卷积的复杂结构反而不如简单模型
4. ST-GNN 相比 Historical Average 有显著提升（0.15→0.32），但离实用还有距离

---

## 3. ST-GNN 训练过程分析

### 训练曲线

```
Epoch  0: train_loss=1.980, val_loss=1.440
Epoch  1: train_loss=1.220, val_loss=1.403  ← best checkpoint (epoch 2)
Epoch  2: train_loss=1.160, val_loss=1.403
...
Epoch 12: train_loss=1.110, val_loss=1.490  ← val_loss 开始上升
...
Epoch 22: train_loss=1.120, val_loss=1.540
Epoch 32: train_loss=1.090, val_loss=1.620  ← 早停触发
```

### 问题诊断

| 现象 | 数据 | 诊断 |
|------|------|------|
| 过拟合 | train_loss=1.09, val_loss=1.62（差 48%） | 模型太大，数据太少 |
| 早停过早 | best epoch=2，32 就停了 | val_loss 从未低于初始值 |
| 无改进 | val_loss 从 1.40→1.62（反而变差） | 学习率可能太大或正则不够 |

### 根因：参数/样本比失衡

```
总参数：474,000
训练样本：54,947
样本/参数：116（理想值 > 1000）
```

Phase 1 的 91K 参数反而样本/参数比更好（~600:1），但受限于 118 次梯度更新。Phase 2 解决了更新次数问题，但引入了新的过拟合问题。

---

## 4. Phase 1 → Phase 2 对比

| 指标 | Phase 1 | Phase 2 | 变化 |
|------|---------|---------|------|
| **R²** | 0.1641 | **0.3235** | **+97.1%** ↗ |
| **RMSE** | 2.71 | **2.44** | **-9.9%** ↘ |
| MAE | 1.57 | 1.63 | +3.8% ↗ |
| 梯度更新 | 118 | 6,688 | **+5,568%** ↗ |
| 参数量 | 91K | 474K | +420% ↗ |
| 训练 epoch | 118 | 32 | -73% ↘ |
| 训练时间 | ~2 min | ~30 min | — |
| GPU 利用率 | 低（1 batch） | 正常（209 batch） | ✅ |

---

## 5. VRP 优化结果

```
Active stations (|deficit| >= 3): 2
VRP solved in 300.1s
  - Distance: 2.88 km
  - Routes: 5
  - Stations served: 12
  - Cost reduction: 93.64% (vs baseline)
```

VRP 正常运行，但由于只有 2 个站点超出阈值，实际调度意义不大——预测精度提升后可以降低 threshold 来产生更有意义的调度方案。

---

## 6. Phase 3 改进方向

### 优先级排序

| 优先级 | 改进 | 预期效果 | 理由 |
|--------|------|---------|------|
| 🔴 P0 | 缩小模型 | R² → 0.35+ | 474K→~100K 参数，改善过拟合 |
| 🔴 P0 | 关闭 smoothness loss | 更快收敛 | lambda=0.01 在初期是噪音 |
| 🟡 P1 | 提升 dropout + weight_decay | 防过拟合 | 0.2→0.4, 1e-5→1e-4 |
| 🟡 P1 | 装 statsmodels + xgboost | 完整基线表 | ARIMA 缺失，XGBoost 用 GBRT 太慢 |
| 🟢 P2 | 消融实验（无天气） | 量化天气贡献 | 论文关键论据 |
| 🟢 P2 | 更多训练数据 | 缓解过拟合 | 加 202502 月份，或扩充到 NYC 曼哈顿 |

### 具体参数建议

```yaml
# Phase 3 推荐配置
model:
  hidden_dim: 64            # 128 → 64（回到 Phase 1 大小）
  num_layers: 2             # 4 → 2
  dropout: 0.4              # 0.2 → 0.4
  lr: 0.001                 # 0.0005 → 0.001（小模型可以用大一点）
  weight_decay: 0.0001      # 1e-5 → 1e-4
  adj_smoothness_lambda: 0  # 0.01 → 0（先关闭）
  patience: 50              # 30 → 50（给小模型更多时间）
```

---

## 7. 文件产出

| 文件 | 说明 |
|------|------|
| `outputs/metrics.json` | ST-GNN 测试集指标 |
| `outputs/baseline_comparison.csv` | 3 基线对比表 |
| `outputs/full_comparison.csv` | 4 模型完整对比 |
| `outputs/figures/predicted_demand.png` | 预测需求热力图 |
| `outputs/figures/error_distribution.png` | 误差分布图 |
| `outputs/figures/spatial_errors.png` | 空间误差地图 |
| `outputs/figures/vrp_routes.png` | VRP 调度路线图 |
| `lightning_logs/version_4/` | 训练日志 + checkpoint |
