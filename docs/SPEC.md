# 数值契约与接口规格 (`xylitol_hydro`)

## 1. 核心工艺数据模型

### 1.1 采样记录 (`SyrupSample`)

| 字段 | 类型 | 工艺含义与约束 |
| --- | --- | --- |
| `sample_id` | `str` | 唯一采样编号，作为确定性归约排序键 |
| `syrup_lot` | `str` | 木糖母液进料批次号 |
| `reactor_no` | `str` | 加氢精制塔编号（如 `HT-01`、`HT-02`） |
| `bed_zone` | `str` | 催化剂床层分区（`TOP` / `MID` / `BOT`） |
| `sampled_at_s` | `int` | 采样 UNIX 秒级时间戳 |
| `h2_mpa` | `float` | 塔内氢气分压（MPa） |
| `brix_pct` | `float` | 折光固形物浓度（%） |
| `bed_temp_c` | `float` | 镍床催化温度（℃） |
| `feed_ph` | `float` | 母液进料 pH 值 |
| `raney_age_h` | `float` | 雷尼镍催化剂累计运行工时（h） |
| `reducing_sugar_ppm` | `float` | 母液还原糖残量实测值（ppm） |
| `valve_open` | `bool` | `True` 为有效采样，`False` 为闭阀填充空槽 |
| `titrator_code` | `str` | 滴定仪状态码，`OK` 为正常，其余视为传感器故障 |

### 1.2 反应时段边界规则

反应窗口 `ReactionWindow(window_id, start_s, end_s)` 采用严格左闭右开区间：
- 仅保留满足 `start_s <= sample.sampled_at_s < end_s` 的记录。
- 相邻两个首尾衔接的班次窗口 `[t0, t1)` 与 `[t1, t2)` 不会重复计入边界秒 `t1`，也不会漏采。

## 2. 数值稳定与批不变契约

1. **哨兵与掩码零贡献**：
   - 凡 `valve_open == False`、`titrator_code != "OK"`、或任一特征/目标值为 `NaN`、`Inf`、绝对值大于 `1e5` 或等于 `-999.0` 的记录，标准化后掩码置为 `0.0`，所有特征与目标置零，且完全不计入有效样本计数与均值分母。
2. **大偏置防抵消与零方差保护**：
   - 标准化统计以首条有效样本为平移原点并在 28 位十进制精度下计算二阶中心矩，避免特征均值为 $10^7$ 量级、方差极小时出现浮点抵消归零或负方差。
   - 若某特征标准差小于 `1e-12`，标记为恒定特征并将其缩放分母安全钳制为 `1.0`，禁止除以零。
3. **跨微批与跨床层归约不变性**：
   - 线性回归残量模型参数包含 4 维特征权重 `(w_h2, w_brix, w_temp, w_ph)` 与偏置 `bias`。
   - 梯度归约在合并前按 `sample_id` 规范序整理，并使用 28 位十进制精确求和；微批累积器先累加所有有效微批的原始梯度和与有效计数，待整批归约完成后再计算全局均值梯度并执行单次 L2 范数裁剪（`max_grad_norm`）。
   - 由此确保逐条、微批、整批、乱序、多床层分片含闭阀填充五种模式的梯度与更新后权重最大绝对误差 `<= 1e-12`。
4. **雷尼镍工龄衰减调度**：
   - 有效学习率按 $\eta_{\text{eff}} = \eta_0 / (1 + \alpha \cdot \text{raney\_age\_h} / 240.0)$ 单调衰减并受 `min_lr` 下界保护。
5. **漂移、中毒隔离与迟到撤回**：
   - 批间还原糖残量中位或均值偏移超过 `DriftPolicy` 阈值时给出 `ALERT` 或 `BLOCK` 裁决。
   - 某催化剂床层分片平均还原糖残量超出安全上限或梯度范数异常时，将该分片标记为中毒并降权至 `0.0`，隔离写入 SQLite `poisoned_shards` 表。
   - 实验室 HPLC 迟到复测要求撤回历史异常采样时，按样本精确梯度贡献计算撤回修正量，并通过 `retracted_lots` 唯一键保证重复撤回不会造成二次扣减。

## 3. CLI 命令规格

| 命令 | 说明 | 输出格式 |
| --- | --- | --- |
| `python3 -m xylitol_hydro.cli demo` | 运行完整加氢塔批次处理、漂移检测与对账演示 | JSON（含 `active_version`、`batch_drift_ppm`、`quarantined_shards`、`reconcile_digest`） |
| `python3 -m xylitol_hydro.cli bench --items 1000 --batch-size 32` | 测量吞吐（items/s）、P95 延迟（ms）与 `tracemalloc` 峰值内存（KB） | JSON |
| `python3 -m xylitol_hydro.cli fault-replay` | 执行五态等价对拍与版本回滚脏批隔离验证 | JSON |
| `python3 -m xylitol_hydro.cli serve --host 0.0.0.0 --port 18613` | 启动标准库 HTTP API 服务 | 日志与 HTTP JSON |

## 4. HTTP API 规格

- `GET /healthz` -> `200 OK`: `{"status": "ok", "active_version": "...", "db_path": "..."}`
- `GET /routes` -> `200 OK`: `{"routes": [...]}`
- `POST /api/reactors/batches` -> `200 OK` / `409 Conflict`（版本不匹配或乐观锁冲突）：接收 `batch_key`、`version_id`、`reactor_no`、`microbatch_size` 与 `samples`，返回步进结果、漂移裁决与检查点版本。
- `GET /api/reactors/checkpoints?reactor_no=HT-01` -> `200 OK`: 返回塔釜当前激活版本的检查点权重、修订号 `revision` 与梯度摘要。
- `POST /api/reactors/versions/rollback` -> `200 OK`: 接收 `target_version_id` 与 `reason`，原子回滚激活工艺版本并返回隔离报告。
- `POST /api/reactors/reconcile` -> `200 OK`: 接收可选 `sample_count` 与 `microbatch_size`，运行批前后对账与五态等价校验并返回汇总报告。
