# Phase 1 修改记录：让 ST-GNN 模型可用

> **目标**：R² > 0.30，MAE < 1.0，完整基线对比表  
> **时间**：2025-06-05  
> **分支状态**：所有代码已实现、语法验证通过、待完整运行

---

## 修改总览

| 步骤 | 内容 | 修改文件 | 状态 |
|------|------|----------|------|
| 1.1 | 下载多月数据 | 无（下载脚本复用） | ✅ |
| 1.2 | 天气特征集成 | `src/etl/weather.py`（重写） | ✅ |
| 1.3 | 时间序列切分 | `src/features/graph_builder.py`（新增方法） | ✅ |
| 1.4 | 全量训练 + 早停 | `scripts/train_model.py`（重写） | ✅ |
| 1.5 | 基线模型 | `src/models/baselines/`（5 个新文件） | ✅ |
| — | Pipeline 整合 | `scripts/run_pipeline.py`（重构） | ✅ |
| — | GPU 支持 | `scripts/train_model.py`, `lstm.py` | ✅ |
| 1.6 | 路网距离矩阵 | **延后至 Phase 2** | ⏸️ |

---

## 1.1 数据下载

**操作**：通过 `TripDataDownloader` 下载了 5 个月 Citi Bike 数据。

```
data/raw/
├── JC-202501-citibike-tripdata.csv   # 冬季对比（Phase 3）
├── JC-202503-citibike-tripdata.csv   # 训练
├── JC-202504-citibike-tripdata.csv   # 训练
├── JC-202505-citibike-tripdata.csv   # 训练
└── JC-202507-citibike-tripdata.csv   # 夏季对比（Phase 3）
```

**训练用**：3-5 月（春季），约 240K 记录。  
**对比用**：1 月（冬）、7 月（夏），留待 Phase 3 季节性分析。

---

## 1.2 天气特征集成

### 修改文件

`src/etl/weather.py` — 完全重写

### 方案选择

原计划使用 **Meteostat** 天气 API，但遇到连续问题：

| 尝试 | 错误 | 结论 |
|------|------|------|
| `from meteostat import Hourly` | `ImportError` — v2.1.4 改为 `hourly()` 函数 | API 已变 |
| 降级 meteostat 1.6.5 | `numpy.NaN` 导入失败 | 版本不兼容 |
| 正式调用 | SSL 错误（Windows） | 连接不稳定 |

**最终方案**：Open-Meteo API（免费、无需 API Key、全球覆盖）

### 实现方法

```python
@staticmethod
def fetch_openmeteo(lat=40.7128, lon=-74.0060, start="2025-01-01", end="2025-05-31"):
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": start, "end_date": end,
        "hourly": "temperature_2m,precipitation,wind_speed_10m,relative_humidity_2m",
        "timezone": "America/New_York",
    }
```

### DST 处理

纽约夏令时切换日（2025-03-09 02:00 不存在）导致 `tz_localize` 报错，通过以下方式处理：

```python
df["timestamp"] = (
    df["timestamp"]
    .dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
    .dt.tz_convert("UTC")
)
df = df.dropna(subset=["timestamp"])
```

### 输出

`data/external/weather_202503_202505.parquet` — 2,207 条小时级记录，4 个特征列：

| 特征 | 含义 | 单位 |
|------|------|------|
| `temperature_2m` | 2 米处气温 | °C |
| `precipitation` | 降水量 | mm |
| `wind_speed_10m` | 10 米处风速 | km/h |
| `relative_humidity_2m` | 相对湿度 | % |

### Pipeline 中的合并顺序（关键）

```
ETL → 合并天气 → 时间切分 → 训练/验证/测试
```

**原则**：不能先切分再合并——会导致训练时"不知道天气"、测试时"知道天气"，分布不一致。

### 消融实验预留

`config/default.yaml` 中 `features.use_weather: true`，设为 `false` 即为无天气对照组。

---

## 1.3 时间序列切分

### 修改文件

`src/features/graph_builder.py` — 新增 `build_split()` 方法（约 120 行）

### 问题

原代码使用 `torch.utils.data.random_split` 随机切分——对时间序列是**致命错误**（lookahead bias，用未来数据训练）。

### 方案

```python
def build_split(self, demand, station_adj, split_dates, ...):
    """
    split_dates = {
        'train': ('2025-03-01', '2025-04-15'),
        'val':   ('2025-04-16', '2025-04-22'),
        'test':  ('2025-04-23', '2025-04-30'),
    }
    Returns {split_name: graph_dict}
    """
```

**关键设计**：
- 每个 split 独立构建滑动窗口（T_in=12, T_out=1）
- 共享 `edge_index` / `edge_weight`（图结构不变）
- 按时间列过滤，非随机

### 配置

```yaml
data:
  split_train: ["2025-03-01", "2025-04-15"]
  split_val:   ["2025-04-16", "2025-04-22"]
  split_test:  ["2025-04-23", "2025-04-30"]
```

---

## 1.4 全量训练 + 早停

### 修改文件

`scripts/train_model.py` — 重写

### 改进点

| 项目 | 旧 | 新 |
|------|-----|-----|
| Epochs | 10 | 200（早停自动终止） |
| 切分方式 | `random_split` | 预构建的时间 split |
| Callbacks | 无 | EarlyStopping(patience=20) + ModelCheckpoint(save_top_k=1) |
| Accelerator | CPU | `"auto"`（自动检测 GPU） |
| 学习率调度 | 无 | ReduceLROnPlateau |

### GPU 支持

```python
trainer = L.Trainer(
    max_epochs=cfg.model.max_epochs,
    accelerator="auto",  # 自动检测 CUDA
    devices="auto",
    callbacks=[
        EarlyStopping(monitor="val_loss", patience=20),
        ModelCheckpoint(monitor="val_loss", save_top_k=1),
    ],
)
```

### PyTorch CUDA 安装问题

用户有 RTX 4060（CUDA 12.4），但 pip 默认安装 CPU 版。问题原因：

- `pip install torch` → PyPI 上最新 `2.12.0+cpu`，版本号 > `2.6.0+cu124`
- 清华/Aliyun 镜像 `-i` 标志**覆盖**了 `--index-url`，导致 pip 只在镜像搜索（镜像无 `+cu124` 版本）

**解决方案**：从 PyTorch 官方源直接安装（或下载 wheel 本地安装）

```powershell
# 方法 1：直接装
python -m pip install torch==2.6.0+cu124 \
  --index-url https://download.pytorch.org/whl/cu124 --force-reinstall

# 方法 2：下载 wheel 后用迅雷装
# https://download.pytorch.org/whl/cu124/torch-2.6.0+cu124-cp313-cp313-win_amd64.whl (2.5GB)
```

---

## 1.5 基线模型

### 新增文件

```
src/models/baselines/
├── __init__.py           # 导出所有基线
├── base.py               # 抽象基类 + 公共方法
├── historical_avg.py     # 历史均值
├── arima.py              # 每站 ARIMA
├── xgboost_model.py      # XGBoost / GBRT
└── lstm.py               # LSTM（支持 GPU）
```

### 统一接口

```python
class BaseBaseline(ABC):
    @abstractmethod
    def fit(self, train_graph, val_graph=None) -> "BaseBaseline": ...
    @abstractmethod
    def predict(self, graph) -> np.ndarray: ...

    # 公共工具
    @staticmethod
    def _flatten_features(graph):    # (N, T_in, F) → (N, T_in*F)
    @staticmethod
    def _last_step_features(graph):  # (N, T_in, F) → (N, F)
    @staticmethod
    def _targets(graph):             # 提取 y 为 (N,) 一维数组
```

### 各模型设计

#### Historical Average

- **思路**：预测 = 上周同一天同一小时的平均值
- **实现**：构建 `(station_id, hour_of_week)` → `mean_demand` 查找表
- **复杂度**：O(1)，< 1 秒
- **预期 R²**：~0.0

#### ARIMA（每站独立）

- **思路**：对每个站点提取时序，拟合 ARIMA(1,0,1)
- **实现**：`statsmodels.tsa.arima.model.ARIMA`
- **复杂度**：每个站点独立拟合，184 站约 5 分钟
- **预期 R²**：~0.1

#### XGBoost / GBRT

- **思路**：将 `(N, T_in, F)` 展平为 `(N, T_in*F)` 做表格回归
- **关于空间信息**：x 特征中同时包含了该站点 T_in 步时段的时序特征、站点自身的静态属性（如经纬度、平均需求）、天气信息等，这些共同构成了输入向量
- **实现**：优先 XGBoost，不可用则回退 sklearn `GradientBoostingRegressor`
- **预期 R²**：~0.2

#### LSTM

- **思路**：LSTM(64) → Linear(T_out)，无图卷积
- **架构**：`Linear(F→hidden) → LSTM(hidden, hidden) → Linear(hidden→T_out)`
- **GPU 支持**：自动检测 `torch.cuda.is_available()`，移动模型和 tensor
- **训练**：AdamW + ReduceLROnPlateau + EarlyStopping
- **预期 R²**：~0.3

### 对比表格式（预期）

| 模型 | RMSE | MAE | R² | 训练时间 |
|------|------|-----|----|---------|
| Historical Avg | ~4.5 | ~3.2 | ~0.0 | <1s |
| ARIMA | ~4.0 | ~2.8 | ~0.1 | ~5min |
| XGBoost | ~3.5 | ~2.4 | ~0.2 | ~2min |
| LSTM | ~3.2 | ~2.1 | ~0.3 | ~15min |
| **ST-GNN** | **~2.8** | **~1.8** | **~0.4** | ~30min |

---

## Pipeline 整合

### 修改文件

`scripts/run_pipeline.py` — 重构（约 625 行）

### 新增函数

- `run_weather_merge()` — 加载天气 parquet，左连接合并，填充缺失
- `run_baselines()` — 运行 4 个基线，通过 `BaselineComparator` 生成对比表
- `train_model()` — 使用 Lightning Trainer + Callbacks

### 主流程

```
数据下载 → ETL 处理 → 合并天气 → 时间切分
  → ST-GNN 训练（GPU + 早停）
  → 测试集评估
  → 基线模型对比
  → VRP 优化
  → 可视化
```

### 输出文件

- `outputs/full_comparison.csv` — ST-GNN + 4 基线完整对比
- `outputs/checkpoints/` — 最佳模型权重
- `outputs/figures/` — 可视化图表

---

## 下一步（Phase 2 预留）

| 步骤 | 内容 | 优先级 |
|------|------|--------|
| 2.1 | Moran's I 空间自相关验证 | 🔴 高 |
| 2.2 | POI 多类型特征 | 🟡 中 |
| 2.3 | VRP 真实路网距离 | 🟡 中 |
| 2.4 | 消融实验（6 组） | 🟡 中 |
| 2.5 | VRP 时间窗口约束 | 🟢 低 |
| — | 路网距离矩阵（批量 Dijkstra） | 🟢 低 |

---

## 运行命令

```powershell
cd C:\Users\Map1e\Desktop\TEST\nyc-bike-gnn
python scripts/run_pipeline.py
```

---

## 关键经验教训

1. **免费天气 API**：Meteostat（不稳定）→ Open-Meteo（可靠、免费）
2. **DST 陷阱**：时区本地化需处理 nonexistent times（`nonexistent="NaT"`）
3. **时间序列切分**：必须按时间，不能随机
4. **天气合并顺序**：必须 ETL→天气→切分，不能切分→天气
5. **PyTorch CUDA 版本**：`+cu124` 只在 PyTorch 官方源存在，镜像源无此版本
6. **pip 镜像坑**：`-i` 标志会覆盖 `--index-url`，导致找不到 CUDA 版本的包
