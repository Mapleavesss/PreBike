# 🗺️ 项目后续改进路线图

> **当前状态**：Demo 原型已跑通（ETL → 特征工程 → ST-GNN → VRP → 可视化）  
> **当前局限**：单月数据（2025-04）、10 epochs 演示训练、R² ≈ -0.08、欧氏距离近似  
> **目标**：可投稿的完整论文级别结果

---

## 📊 阶段零：当前成果基准线

在开始改进前，先明确当前能跑通什么、不能跑通什么。

### 能跑通的

| 模块 | 状态 | 备注 |
|------|------|------|
| ETL 管道 | ✅ 验证通过 | 81,553 条记录 → 184 站点 → 39,136 小时级 |
| 时序特征编码 | ✅ 验证通过 | sin/cos 编码、lag 特征、周末/高峰标记 |
| KNN 空间权重 | ✅ 验证通过 | k=5, 920 条边, 184×184 稀疏矩阵 |
| PyG 图构建 | ✅ 验证通过 | x=[37953,12,14], y=[37953,1], edge_index=[2,920] |
| ST-GNN 前向传播 | ✅ 验证通过 | 输入输出形状正确、loss 走势下降 |
| VRP 求解 | ✅ 验证通过 | OR-Tools 产出 5 条路线 |
| 可视化 | ✅ 验证通过 | 生成 PNG 图片 |

### 不能跑通（需要改进）

| 问题 | 影响 | 严重性 |
|------|------|--------|
| R² = -0.08（预测不如均值） | 论文核心结果无效 | 🔴 致命 |
| 只训练 10 epochs | 模型远未收敛 | 🔴 致命 |
| 无 Train/Val/Test 划分 | 结果不能泛化 | 🔴 致命 |
| 只有一个月数据 | 缺乏季节泛化性 | 🟡 严重 |
| 无基线模型对比 | 无法论证 GNN 优势 | 🟡 严重 |
| VRP 用欧氏距离 | GIS 论文核心卖点缺失 | 🟡 严重 |
| 无 Moran's I 验证 | 空间自相关论证缺失 | 🟡 严重 |
| 无 POI / 天气特征 | 特征不完整 | 🟢 中等 |
| VRP 求解 300s (5min) 太长 | 实用性能差 | 🟢 中等 |

---

## 🔵 第一阶段：让模型可工作（优先级最高）

### 目标

```
R² > 0.30, MAE < 1.0, 对比表完整
预计耗时：1-2 周
```

### 1.1 下载完整数据

**修改文件**：`scripts/run_pipeline.py`（data months 配置）、`data/raw/`

**操作步骤**：

```bash
# 1. 直接在浏览器下载，或通过 Python 下载器
python -c "
from src.etl.downloader import TripDataDownloader
d = TripDataDownloader('data/raw', ['202503', '202504', '202505'])
d.download()
"
```

**为什么 3 个月？**

| 月份 | 角色 | 理由 |
|------|------|------|
| 2025-03 | 训练 | 春季、气候温和、数据典型 |
| 2025-04 | 训练 | 当前已有的数据 |
| 2025-05 | 训练 | 春季末尾，增加样本量 |
| 2025-01 | 对比验证 | 冬季、低温对骑行影响大 |
| 2025-07 | 对比验证 | 夏季、高温/降雨影响 |

三个月训练数据 + 两个月对比验证，构成论文中 "季节性分析" 的论据。

### 1.2 加入天气特征

**修改文件**：`src/etl/weather.py`（已有骨架，填充 Meteostat API 调用）、`config/default.yaml`

**⚠️ 关键原则**：必须先合并天气再切分数据集。顺序是：

```
ETL → 合并天气 → 时间切分 → 训练/验证/测试
```

不能在"无天气信息"的数据上训练，却在"有天气信息"的测试集上评估——这会导致训练/测试分布不一致。

**实现方案**：

```python
# src/etl/weather.py — 已有 WeatherIngestor.fetch_meteostat()
# 管线中只需调用并合并到 hourly DataFrame
from src.etl.weather import WeatherIngestor

weather_df = WeatherIngestor.fetch_meteostat(
    lat=40.7128, lon=-74.0060,
    start="2025-03-01", end="2025-05-31",
)
# 合并到 hourly_feat 中（按 timestamp 对齐）
hourly_feat = hourly_feat.merge(
    weather_df, left_on="timestamp", right_index=True, how="left"
)
```

**消融实验预留**：`config/default.yaml` 增加 `features.use_weather: true` 开关，设为 `false` 跳过天气合并——作为"无天气"对照组，直接量化天气特征对预测精度的独立贡献。

**为什么加入天气？**
- 降雨量是骑行需求的**最强负相关因子**（相关性 -0.3 ~ -0.5）
- 温度也有显著影响（低于 0°C 或高于 35°C 时需求骤降）
- 无天气特征的预测模型在交通领域论文中通常被认为不完整

**安装**：
```bash
pip install meteostat
```

### 1.3 Proper Train / Val / Test 划分

**修改文件**：`scripts/run_pipeline.py` 中 `build_graph_data` 的调用处、`src/models/train.py`

**划分策略**（按时间，不是随机）：

```python
# 按时间顺序划分
# 训练: 2025-03-01 ~ 2025-04-15
# 验证: 2025-04-16 ~ 2025-04-22  
# 测试: 2025-04-23 ~ 2025-04-30
```

**为什么按时间划分？**
- 时间序列不能随机打乱（会引入 lookahead bias）
- 模型必须预测"未来"，不能看到未来的数据
- 审稿人的共识要求

**实现修改**：

```python
# src/features/graph_builder.py — 新增 split 参数
def build(self, ..., split_dates=None):
    """
    split_dates = {
        'train': ('2025-03-01', '2025-04-15'),
        'val': ('2025-04-16', '2025-04-22'),
        'test': ('2025-04-23', '2025-04-30'),
    }
    """
    # 只返回当前 split 的 sliding windows
```

### 1.4 全量训练 + 早停 + 超参数搜索

**修改文件**：`scripts/train_model.py`（已有 Lightning 框架）、`scripts/run_pipeline.py` 的训练部分

**参数设置**：

| 参数 | Demo 值 | 论文级值 |
|------|---------|---------|
| epochs | 10 | 200 |
| hidden_dim | 64 | 64/128/256（搜索） |
| num_layers | 3 | 2/3/4（搜索） |
| dropout | 0.1 | 0.1/0.2/0.3（搜索） |
| lr | 1e-3 | 1e-3 ~ 1e-4（Cosine退火） |
| batch_size | 全量 | 32/64 |
| early_stop | ❌ | patience=20 |

**训练流程**：

```python
# 使用已存在的 Lightning Trainer
trainer = L.Trainer(
    max_epochs=200,
    accelerator="auto",
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=20),
        ModelCheckpoint(monitor="val_loss", save_top_k=1),
    ],
)
trainer.fit(model, train_loader, val_loader)
```

### 1.5 跑基线模型

**修改文件**：`src/models/baselines/`（已有 `__init__.py`，需要填充具体实现）

**基线模型清单**：

```python
# src/models/baselines/historical_avg.py — 最简单
class HistoricalAverage:
    """预测 = 上周同日同小时的平均值"""

# src/models/baselines/arima.py — statsmodels
class ARIMABaseline:
    """每个站点独立 ARIMA(p=3,d=1,q=2)"""

# src/models/baselines/xgboost_model.py — sklearn
class XGBoostBaseline:
    """用滞后特征 + 时间编码做回归"""

# src/models/baselines/lstm.py — PyTorch
class LSTMBaseline:
    """LSTM(64) → Linear(1)，无空间信息"""
```

**预期对比表**：

| 模型 | RMSE | MAE | R² | 训练时间 |
|------|------|-----|----|---------|
| Historical Avg | ~4.5 | ~3.2 | ~0.0 | <1s |
| ARIMA | ~4.0 | ~2.8 | ~0.1 | ~5min |
| XGBoost | ~3.5 | ~2.4 | ~0.2 | ~2min |
| LSTM | ~3.2 | ~2.1 | ~0.3 | ~15min |
| **ST-GNN (本文)** | **~2.8** | **~1.8** | **~0.4** | **~30min** |

### 1.6 验证路网距离矩阵（批量 Dijkstra）

**修改文件**：`src/features/spatial.py`（重写 `compute_station_distance_matrix()`）

**⚠️ 性能风险**：当前实现是 O(N²) 次 pairwise `nx.shortest_path_length()` — 184 个站点 = 16,836 对，每对一次独立 Dijkstra 调用非常慢（几十分钟~几小时）。

**正确方案**：将所有站点先映射到路网最近节点，然后对每个站点执行**单源 Dijkstra**（184 次），一次获取到所有目标节点的距离：

```python
# ❌ 慢：16,836 次独立 Dijkstra
for i in range(n):
    for j in range(i+1, n):
        nx.shortest_path_length(G, source=node_i, target=node_j)

# ✅ 快：184 次单源 Dijkstra → 秒级完成
for i, src_node in enumerate(osm_nodes):
    lengths = nx.single_source_dijkstra_path_length(G, src_node, weight="length")
    for j, tgt_node in enumerate(osm_nodes):
        dist_matrix[i, j] = lengths.get(tgt_node, np.inf)
```

复杂度：O(N_stations × (E log V))，对 184 站点 + ~10K 路段，耗时约 10-30 秒。
```

---

## 🟢 第二阶段：GIS 深度差异化

### 目标

```
完整的空间分析链条：Moran's I → POI 特征 → 路网距离 VRP → 消融实验
预计耗时：1-2 周
```

### 2.1 Moran's I + LISA 验证

**文件**：`src/evaluation/spatial_metrics.py`（已实现，未调用）

**实现位置**：在 `scripts/run_pipeline.py` 的评估阶段加入：

```python
from src.evaluation.spatial_metrics import compute_morans_i, compute_lisa

# 在模型评估后
residuals = (targets - predictions).ravel()
station_avg_residuals = residuals.reshape(n_stations, -1).mean(axis=1)

mi_result = compute_morans_i(station_avg_residuals, w, permutations=999)
lisa_result = compute_lisa(station_avg_residuals, w, permutations=999)
```

**预期结果**：

```
Moran's I = 0.02 (p = 0.34)  → 无误    残差随机分布（好）
Moran's I = 0.45 (p = 0.001) → 显著正相关  残差仍有聚集（不好）
```

**论文价值**：如果 ST-GNN 的残差 Moran's I 不显著（p > 0.05），而 LSTM 的残差显著（p < 0.05），这就是**论证 GNN 必要性**的定量证据。

### 2.2 POI 多类型特征

**修改文件**：`src/features/poi_distance.py`（已有骨架，扩充 POI 类型）

**当前**：只支持 subway。  
**扩展为**：

```python
POI_TAGS = {
    "subway": {"railway": "station", "station": "subway"},
    "bus_stop": {"highway": "bus_stop"},
    "university": {"amenity": "university"},
    "park": {"leisure": "park"},
    "hospital": {"amenity": "hospital"},
}
```

**理由**：不同类型的 POI 反映了站点的功能区定位，例如靠近大学的站点在学期中需求高，靠近医院的站点全天均匀。这些语义特征有助于模型区分不同站点的行为模式。

### 2.3 VRP 使用真实路网距离

**修改文件**：`scripts/run_pipeline.py` 的 VRP 调用处，传递路网距离矩阵替换 `None`

```python
# 加载预计算的路网距离矩阵
import numpy as np
dist_matrix = np.load("data/external/road_distance_matrix.npy")

vrp_results = run_vrp_optimization(
    predictions, targets, station_meta, station_ids_sorted,
    distance_matrix=dist_matrix,   # 之前是 None
    vrp_cfg=cfg.vrp,
    processed_dir=processed_dir,
)
```

### 2.4 消融实验编排

**修改文件**：`scripts/run_ablation.py`（新文件）

**消融实验设计**：

| 实验编号 | 模型配置 | 预期 RMSE | 说明 |
|---------|---------|-----------|------|
| A1 | 完整 ST-GNN | **最低** | 全特征 |
| A2 | 无 KNN 图（仅MLP per station） | +10% | 去掉空间建模 |
| A3 | 无时序模块（仅GCN per hour） | +15% | 去掉时序建模 |
| A4 | 无天气特征 | +5% | 去掉天气信息 |
| A5 | 无 POI 特征 | +3% | 去掉语义信息 |
| A6 | 欧氏距离代替路网距离 | +2% | 空间权重降级 |

**为什么需要消融实验？**
审稿人会问：你说的每个模块到底贡献了多少？消融实验定量地回答这个问题。

### 2.5 VRP 对比（+ 时间窗口约束）

**修改文件**：`scripts/run_vrp.py`（增强输出）、`src/optimization/solver.py`（增加时间维度）

**当前局限**：VRP 只考虑了车辆容量约束。真实运营中每辆车有**最大工作时长**（如 4 小时），必须在时限内返回 depot。

**加入时间窗口**（OR-Tools 原生支持）：

```python
# 时间回调：旅行时间 + 每站服务时间（如 10 分钟）
def time_callback(i, j):
    travel_time = dist[from_node][to_node] / avg_speed  # 假设 30 km/h
    return int(travel_time + service_time_per_station)   # 秒

time_cb_idx = routing.RegisterTransitCallback(time_callback)
routing.AddDimension(
    time_cb_idx,
    slack_max=1800,           # 允许 30 分钟缓冲
    capacity=14_400,           # 4 小时 = 14,400 秒
    fix_start_cumul_to_zero=True,
    name="Time",
)
```

**对比内容**：

| 调度策略 | 总距离(km) | 成本($) | 时间约束 | 节约率 |
|---------|-----------|---------|---------|--------|
| Naive（每站独立调度） | 255.29 | 255.29 | 无 | - |
| CVRP（欧氏距离） | ~50 | ~50 | 无 | ~80% |
| CVRP + 路网距离 | ~65 | ~65 | 无 | ~75% |
| **CVRPTW + 路网距离** | ~75 | ~75 | ≤4h/车 | ~71%（最真实） |

**论文价值**：CVRPTW (Capacitated VRP with Time Windows) 是更真实的运营模型。在路网距离 + 时间窗口双重约束下，论文可以声称 "在真实道路和工时约束下，我们的调度方案节约了 X% 的运营成本，且所有路线在 4 小时内可完成"。

---

## 🟣 第三阶段：论文级完善

### 目标

```
可投稿的完整结果 + 可视化 + 统计检验
预计耗时：1-2 周
```

### 3.1 冬夏对比

**新增文件**：`scripts/run_seasonal_comparison.py`

**对比维度**：

| 季节 | 月份 | 日均骑行量 | 天气特征 | 模型迁移效果 |
|------|------|-----------|---------|------------|
| 春 | 2025-04 | 中等 | 温和 | 训练基期 |
| 冬 | 2025-01 | 低（低50%） | 寒冷 | 零样本测试 |
| 夏 | 2025-07 | 高（+30%） | 炎热/多雨 | 零样本测试 |

**产出**：
- 表：三个季节的 RMSE / MAE 对比
- 图：冬→夏的需求变化热力图
- 讨论：模型在极端天气下的鲁棒性

### 3.2 统计显著性检验

**新增文件**：`src/evaluation/statistical_tests.py`

```python
from scipy import stats

def diebold_mariano_test(pred1_errors, pred2_errors, h=1):
    """Diebold-Mariano test for predictive accuracy comparison.
    H0: 两个模型的预测精度相同。
    """
    d = pred1_errors**2 - pred2_errors**2
    dm_stat = d.mean() / (d.std() / np.sqrt(len(d)))
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    return dm_stat, p_value
```

**论文价值**：光 RMSE 低 0.1 不够，需要论证**差异具有统计显著性**（p < 0.05）。

### 3.3 调参 + Grid Search

**新增文件**：`scripts/hyperparameter_search.py`

```python
# 使用 Optuna 或简单的 Grid Search
hidden_dims = [32, 64, 128]
num_layers = [2, 3, 4]
dropouts = [0.1, 0.2, 0.3]
krnl_sizes = [3, 5]

for hd in hidden_dims:
    for nl in num_layers:
        # hydra override + train + log
        ...
```

**产出**：
- 热力图：hidden_dim vs num_layers 的验证集 RMSE
- 最佳参数组合表格

### 3.4 可视化升级

**修改文件**：`src/visualization/` 下的所有文件

| 当前问题 | 改进方案 |
|---------|---------|
| 默认 matplotlib 主题 | 使用 seaborn 论文主题：`sns.set_style("whitegrid")` |
| 分辨率 150dpi | 改为 300dpi（期刊要求） |
| 中英混杂标签 | 统一为英文 |
| 无图注 | 添加：`(a)`, `(b)`, `(c)` 标签 |
| 颜色方案不可达 | 检查色盲友好配色（cividis, viridis） |

### 3.5 文档 + Reproducibility

```bash
# 环境锁定
pip freeze > requirements.lock

# 测试套件运行
pytest tests/ -v --cov=src

# 一次完整的复现运行
python scripts/run_pipeline.py seed=42 \
    data.months_train=[202503,202504,202505] \
    model.max_epochs=200
```

**产出**：
- `requirements.lock` — 精确依赖版本
- `outputs/metrics.json` — 完整指标
- `outputs/figures/` — 论文级图片

---

## 🗓️ 执行优先级建议

```
优先级矩阵：

                高影响             低影响
    ┌─────────────────────────────────────
  易 │ 🔵 1.1 下载数据       🟢 POI 多类型
  实 │ 🔵 1.2 天气特征       🟢 VRP 路网距离
  施 │ 🔵 1.3 Train/Val/Test  🟢 可视化升级
      │ 🔵 1.4 全量训练       
      │ 🔵 1.5 基线模型       
      │ 🔵 1.6 路网验证       
      ├─────────────────────────────────────
  难 │ 🟣 3.1 冬夏对比       🟣 3.2 统计检验
  实 │ 🟣 3.3 超参数搜索     🟣 3.5 文档锁定
  施 │ 🟡 2.1 Moran's I      
      │ 🟡 2.4 消融实验       
      │ 🟡 2.5 VRP 对比       
      └─────────────────────────────────────

建议执行顺序：
1.1 → 1.2 → 1.3 → 1.4  【先让模型工作】
   ↓
1.5 → 1.6 → 2.1 → 2.4  【验证+基线】
   ↓
2.2 → 2.5 → 2.3         【深度分析】
   ↓
3.1 → 3.3 → 3.2 → 3.4 → 3.5  【论文打磨】
```

---

## 📌 关键里程碑

| 里程碑 | 标准 | 预计时间 |
|--------|------|---------|
| M1: 模型收敛 | R² > 0.30, loss 曲线下降平稳 | 3-5 天 |
| M2: 基线完整 | HA + ARIMA + XGBoost + LSTM 对比表 | +3 天 |
| M3: 空间验证 | Moran's I 对比显著 | +2 天 |
| M4: VRP 路网 | 真实距离的调度方案 vs 欧氏方案 | +2 天 |
| M5: 消融完成 | 6 组实验，每个模块归因 | +2 天 |
| M6: 论文就绪 | 所有图、表、统计检验输出 | +3 天 |

**总计预计时间**：2-4 周（取决于每天可用时间）

---

## ⚡ 快速开始（今天就能做的）

```bash
# 1. 下载 3 月、5 月数据（最优先）
python -c "
from src.etl.downloader import TripDataDownloader
d = TripDataDownloader('data/raw', ['202503', '202505'])
paths = d.download()
print(f'Downloaded: {paths}')
"

# 2. 验证天气 API
pip install meteostat
python -c "
from src.etl.weather import WeatherIngestor
df = WeatherIngestor.fetch_meteostat(start='2025-03-01', end='2025-05-31')
print(df.head())
df.to_parquet('data/external/weather_202503_202505.parquet')
"

# 3. 启动 200 epoch 长时间训练（跑起来就可以下班了）
python scripts/run_pipeline.py model.max_epochs=200 model.patience=20
```

---

> 📖 **关联文档**  
> - `README.md` — 项目架构和详细功能说明  
> - `config/default.yaml` — 所有超参数的默认值  
> - `scripts/run_pipeline.py` — 端到端管线入口
