> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 木糖醇镍床加氢精制母液还原糖微批梯度累积与批不变系统 (`xylitol_hydro`)

针对固定床雷尼镍（Raney Nickel）加氢精制塔的母液还原糖残量在线回归与梯度更新服务。系统基于 Python 3.11 标准库与 SQLite WAL 持久化，确保单条采样、微批切分、整批合算、乱序到达及多床层分片含空采样阀填充五种执行形态下的梯度归约与权重更新结果完全一致。

## 本机快速验证与 CLI 探测

无需安装任何第三方依赖，直接使用本机 Python 3.11 运行全量单元测试与核心 CLI 命令：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
```

运行全流程演示、O(N) 吞吐/内存基准测试、五态数值等价对拍与本地 HTTP 服务：

```bash
PYTHONPATH=src python3 -m xylitol_hydro.cli demo
PYTHONPATH=src python3 -m xylitol_hydro.cli bench --items 1000 --batch-size 32
PYTHONPATH=src python3 -m xylitol_hydro.cli fault-replay
PYTHONPATH=src python3 -m xylitol_hydro.cli serve --host 127.0.0.1 --port 18613
```

## 核心工艺与数值不变性设计

系统围绕固定床加氢塔的关键工艺变量（`reactor_no`、`syrup_lot`、`h2_mpa`、`brix_pct`、`bed_temp_c`、`feed_ph`、`raney_age_h`、`reducing_sugar_ppm`）拆分 7 个独立子包：

1. `syrup_ingester`：多釜次母液微批打包、半开反应时段边界 `[start_s, end_s)` 切片与闭阀空槽掩码标记。
2. `sugar_scaler`：平移防抵消高精方差标准化、恒定特征零方差保护、滴定故障哨兵隔离与空槽严格零贡献。
3. `bed_reducer`：基于规范采样键排序与 28 位十进制高精度归约的跨催化剂床层分片梯度折叠。
4. `nickel_stepper`：雷尼镍失活衰减学习率调度、跨微批累积后再执行全局 L2 范数裁剪与版本绑定步进。
5. `residue_guard`：还原糖残量批间漂移裁决、中毒床层分片隔离降权、迟到液相色谱复测撤回与版本回滚隔离。
6. `reactor_log`：SQLite WAL 氢化工艺版本库、塔釜检查点乐观锁并发控制、批次幂等提交与隔离审计台账。
7. `xylitol_probe`：批前后还原糖对账报告、五态等价对拍回放与流式线性复杂度基准评测。

## HTTP 接口清单

服务默认监听 `18613` 端口，内置标准库 `ThreadingHTTPServer`，提供以下 JSON 接口：

- `GET /healthz`：服务健康检查与当前激活工艺版本状态。
- `GET /routes`：返回全部已注册接口路径与方法。
- `POST /api/reactors/batches`：提交一组塔釜糖液微批采样并执行防漂移梯度更新（支持 `batch_key` 幂等重放）。
- `GET /api/reactors/checkpoints`：查询当前或指定工艺版本的最新雷尼镍塔釜权重检查点。
- `POST /api/reactors/versions/rollback`：将激活工艺版本回滚到目标版本并隔离失效累积器。
- `POST /api/reactors/reconcile`：触发五态等价验证与批前后还原糖残量对账摘要。

## 文档索引

- 架构设计与数据流规范：[docs/DESIGN.md](docs/DESIGN.md)
- 数值契约与接口规格：[docs/SPEC.md](docs/SPEC.md)

## 可选容器化运行

如需以单容器方式启动 HTTP 服务，可在项目根目录执行：

```bash
docker compose up -d --build
docker compose down --remove-orphans
```
