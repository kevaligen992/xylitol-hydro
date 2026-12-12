# 架构设计：木糖醇镍床加氢精制母液还原糖微批梯度累积系统

## 1. 业务背景与工程目标

在木糖醇固定床雷尼镍催化加氢精制工艺中，母液经过上/中/下三段催化剂床层（`TOP`、`MID`、`BOT`）进行高压氢化，目标是将出料母液中的还原糖残量（`reducing_sugar_ppm`）稳定控制在目标阈值以下。现场在线折光仪、氢压传感器、热电偶与自动滴定仪以不同频率推送多釜次采样，同时存在采样阀关闭产生的空槽填充、滴定仪故障输出哨兵值、催化剂床层局部中毒以及实验室高效液相色谱（HPLC）迟到复测等复杂工况。

本系统的核心工程目标是实现**数值批不变的在线还原糖残量回归梯度累积**：
- 同一反应时段窗口内的有效采样，在逐条输入、微批切分、整批合算、乱序到达、多床层分片加空槽填充五种调度方式下，归约梯度与更新后的模型权重完全一致。
- 工艺规则版本切换或回滚时，严格隔离旧版本累积缓冲与脏批次，确保新版本检查点不被污染。
- 全链路仅依赖 Python 3.11 标准库与 SQLite WAL，具备线性时间复杂度 $O(N)$ 与有界常驻内存开销。

## 2. 子包划分与无环依赖拓扑（DAG）

项目源码位于 `src/xylitol_hydro/`，按职责划分为 7 个物理隔离的子包，跨子包仅允许通过公开门面（`contracts.py`、`service.py`、`__init__.py`）协作，禁止访问同级子包内部核文件：

```text
reactor_log (SQLite WAL 版本/检查点/幂等/隔离台账)
syrup_ingester (微批打包/闭阀掩码/半开时段边界)
   │
   ├──► sugar_scaler (防抵消标准化/哨兵隔离/零方差保护) ◄── reactor_log.contracts
   │       │
   │       └──► bed_reducer (规范键排序与高精度跨床层归约)
   │               │
   │               └──► nickel_stepper (雷尼镍失活调度/全局裁剪/乐观锁步进) ◄── reactor_log
   │                       │
   │                       └──► residue_guard (漂移裁决/中毒隔离/迟到撤回/版本回滚) ◄── bed_reducer, reactor_log
   │
   └──► xylitol_probe (全链路对账/五态对拍/线性吞吐与内存基准) ◄── 全部 6 个子包公开门面
```

各子包职责边界如下：
- `reactor_log`：零同级依赖；封装 `reactor_wal.py`，维护 SQLite WAL 模式下的工艺版本表、批次幂等表、塔釜检查点表（带 `revision` 乐观锁）、中毒床层隔离表与迟到复测撤回台账。
- `syrup_ingester`：零同级依赖；封装 `tower_packer.py`，执行严格半开时段 `[start_s, end_s)` 边界过滤、采样键去重、床层分片和微批定长填充（闭阀槽位标记 `valve_open=False`）。
- `sugar_scaler`：仅依赖 `syrup_ingester.contracts` 与 `reactor_log.contracts`；封装 `brix_norm.py`，在平移原点的高精度十进制域内计算均值与标准差以消除大偏置抵消误差，对恒定列触发零方差保护，并将故障码与哨兵值隔离为零贡献。
- `bed_reducer`：仅依赖 `syrup_ingester.contracts` 与 `sugar_scaler` 公开门面；封装 `catalyst_fold.py`，按 `sample_id` 规范排序并采用 28 位精度十进制累加器折叠梯度、损失与有效计数，保证任意切分与分片顺序下的结果比特级等价。
- `nickel_stepper`：仅依赖 `bed_reducer` 与 `reactor_log` 公开门面；封装 `hydro_accum.py`，先跨微批累积未裁剪梯度，再于全局归约均值梯度上执行一次 L2 范数裁剪，结合雷尼镍工龄衰减学习率更新权重并经乐观锁写入检查点。
- `residue_guard`：仅依赖 `bed_reducer.contracts`、`nickel_stepper` 与 `reactor_log` 公开门面；封装 `poison_arbiter.py`，裁决批间还原糖残量漂移、识别并隔离中毒床层分片、对迟到 HPLC 复测执行幂等精确减量撤回，并负责工艺版本回滚后的下游状态隔离。
- `xylitol_probe`：依赖上述 6 个子包公开门面；负责生成贴近加氢精制塔工况的基准数据集、产出批前后对账摘要、执行五态等价与版本切换脏批隔离回放，以及测量流式吞吐与 `tracemalloc` 峰值内存。

## 3. 持久化与并发一致性

SQLite 连接开启 `PRAGMA journal_mode=WAL` 与 `PRAGMA busy_timeout=5000`（测试环境直接支持 `:memory:`）：
1. **幂等提交**：每个提交批次携带唯一 `batch_key`，写入前检查 `batch_commits` 表；重复提交直接返回既有回执，避免同一批采样被重复计入梯度。
2. **乐观锁检查点**：`tower_checkpoints` 按 `(reactor_no, version_id)` 维护递增整型 `revision`，更新语句附带 `WHERE revision = ?`，并发冲突时抛出 `OptimisticLockError` 拒绝覆盖。
3. **版本隔离与回滚**：`process_versions` 仅允许单个 `ACTIVE` 版本；回滚至历史版本时原子切换状态并将旧激活版本标记为 `ROLLED_BACK`，后续携带过期 `version_id` 的累积器或批次提交会被拒绝。

## 4. 后续演进扩展点

- **多塔联邦同步**：可在 `bed_reducer` 与 `reactor_log` 之间引入异步分片签名校验，支持跨厂区多套加氢装置联合归约。
- **分段非线性失活曲线**：`nickel_stepper` 的学习率调度配置已与累积核解耦，后续可平滑接入催化剂再生周期的分段衰减表。
- **在线液相色谱流式对齐**：`residue_guard` 的撤回台账已记录样本级精确梯度增量，后续可扩展为支持延迟校正值的重算回填。
