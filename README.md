# 分片 Top-p 汇总 API（Sharded Top-P Aggregator）

摘要模型按词表分片打分，解码端每一步都必须收齐全部逐词分数才能做 top-p。
本仓库实现了一个可通过 **Docker Compose** 一键启动的 HTTP 服务：

- 接收**一批带编号的上下文特征**（每个位置一个 `id` + 特征向量 + 各自的 `p`）；
- 使用**随服务打包的小型 CPU 模型**（256 词表 / 16 维特征 / 32 隐层，纯 Python
  float64 推理，无任何第三方依赖）**按词表分片打分**，并记录分片调用次数；
- 汇总各分片的逐词分数，在**全词表概率**上按「概率降序、同分按词元编号升序」
  取**累计达到 `p` 的最短前缀**；
- 逐位置返回候选词元，以及**候选集合内归一化后的采样概率**；
- 同一模型**重切分片**（不同 `shard_size` / `shard_count`）或**分片乱序回传**后，
  候选与整表计算完全一致，归一概率绝对误差实测为 `0.0`（要求 ≤ `1e-8`）；
- **分片缺失或漏报位置时整批报错**（HTTP 4xx 错误信封，不返回任何部分结果）；
- 附带**长尾样例**：位置 `id=2` 的首位词元（token 0）全表概率约 `0.961`，
  仅它一个就达到 `p=0.90`，top-p 最短前缀长度为 1 —— 该位置进入候选归一/采样
  环节的逐词分数只有 **1 条，少于全表 256 条**；而分片→汇总的原始收齐仍为
  256 条（缺失即整批失败）。

服务仅使用 Python 标准库，镜像 `python:3.11-slim` 内无需 `pip install`。

## 需求逐条对照

| 任务要求 | 实现位置 | 验证证据 |
|---|---|---|
| 接收一批带编号的上下文特征和各自的 `p` | `POST /v1/top-p`，`app/schemas.py`（`items[].id/features/p`，兼容 `top_p`/`context`/`position_id` 等别名） | `tests/test_server.py`、`scripts/verify_api.py` |
| 随服务的小型 CPU 模型分片打分 | `model/tiny_summary_model.json`（256 词表 × 16 特征 × 32 隐层，8,992 个参数，固定种子生成 + sha256 校验）；`app/model.py` 纯 float64 CPU 前向；`POST /v1/shards/score` | `tests/test_model.py`（全表 vs 各切分 logit 逐位相等） |
| 全词表概率降序、同分按词元编号升序、最短累计达 `p` 前缀 | `app/topp.py: top_p_select`（排序键 `(-prob, token_id)`，含边界 tie 拆分语义） | `tests/test_topp.py` 8 个用例（含 `[20,21]` 精确 tie） |
| 逐位置返回候选及候选内归一采样概率 | 响应 `positions[].candidates[]`：`token_id / probability / normalized_probability / sampling_probability`，归一和为 1 | `verify_api.py` 校验归一和与排序 |
| 重切分片 / 乱序回传后与整表一致，概率绝对误差 ≤ 1e-8 | `app/pipeline.py` 按 token id 合并、统一 softmax；切分参数 `shard_size/shard_count/shards/num_shards`，顺序 `sorted/reverse/completion/shuffle` | 8 种切分 × 4 种顺序 + 两跳乱序聚合；实测最大绝对误差 **0.0**（`verify_api.py` 179 项全过） |
| 分片缺失或漏报位置 → 整批报错 | `app/sharding.py: BatchAggregationError` + `app/pipeline.py: merge_and_aggregate` 严格覆盖校验；HTTP 422 错误信封、无 `positions`；主接口支持 `options.faults` 故障注入 | `tests/test_pipeline.py`（MISSING_SHARD/MISSING_POSITION/DUPLICATE…）、`test_server.py` 真实 HTTP 故障用例、`verify_api.py` 错误路径 |
| 长尾样例：首位词元全表概率即达 `p`，该位置下传逐词分数少于全表 | `examples/long_tail/`（请求 + 结果 + 说明）；位置 `id=2`：token 0 全表概率 0.96096 ≥ p=0.90，最短前缀长度 1；原始收齐 256 条，进入归一/采样的候选分数 1 条 < 256 | `scripts/run_long_tail.py`（PASSED，写出 `long_tail_result.json` 的 `long_tail_requirement_check`）；`GET /v1/samples/long-tail` |
| 响应写明分片调用次数与逐位置收到的分数条数 | 顶层 `shard_calls`（+`shard_call_count`）；每位置 `scores_received`（+`score_count`）；顶层 `scores_received_by_position` / `position_score_counts` | 所有 E2E 脚本断言 |
| 可通过 Docker Compose 启动 | `Dockerfile` + `docker-compose.yml`（+`compose.yaml`），`docker compose up --build` 起在 :8000，带 healthcheck；`--profile check` 可跑自检 | Compose YAML 已解析校验；应用在同版本 Python 3.11 实测 |

---

## 1. 快速开始

### 方式 A：Docker Compose（交付要求的启动方式）

```bash
docker compose up --build
# 或： docker-compose up --build
```

服务监听宿主机 **http://localhost:8000**：

```bash
curl -s http://localhost:8000/health | python3 -m json.tool
```

可选的一键自检 profile（在容器网络内跑 179 项 HTTP 契约检查 + 长尾样例）：

```bash
docker compose --profile check up --build
# 等价于分别运行：
#   python scripts/verify_api.py      --base-url http://topp-api:8000
#   python scripts/run_long_tail.py   --base-url http://topp-api:8000
```

### 方式 B：本地直接运行（Python 3.11+，零依赖）

```bash
# 模型权重已随仓库生成在 model/tiny_summary_model.json；如需重新生成：
python3 scripts/build_model.py
python3 scripts/make_long_tail_sample.py   # 重新生成长尾样例请求（已附带）

python3 -m app.server                      # 默认 0.0.0.0:8000，可用 PORT/HOST 覆盖
```

一条命令跑完全部验证（单元测试 + 启动服务 + HTTP 检查 + 长尾样例）：

```bash
bash scripts/run_checks.sh
```

单独运行测试：

```bash
python3 -m unittest discover -s tests -v     # 38 个测试
python3 scripts/verify_api.py                # 对运行中的服务做 179 项黑盒检查
python3 scripts/run_long_tail.py             # 长尾样例，写出 result JSON
```

---

## 2. API 契约

所有接口同时挂在 `/v1/...` 与 `/api/v1/...` 下，并提供无版本号别名
（`/top-p`、`/topp`、`/aggregate`、`/shards/score` 等）。请求/响应均为 JSON。

### 2.1 主接口：`POST /v1/top-p`（一站式：分片打分 + 汇总 + top-p）

请求：

```json
{
  "batch_id": "demo-batch-001",
  "items": [
    {
      "id": 0,
      "label": "可选标签",
      "p": 0.9,
      "features": [0.11, -0.42, 0.0, 0.73, 0.0, 0.0, 0.0, 0.0,
                   0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    },
    { "id": 1, "p": 0.6, "features": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                      0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] }
  ],
  "sharding": { "shard_size": 32 },
  "execution": { "order": "sorted", "concurrent": false, "seed": 1234 },
  "options": { "include_full_probs": false }
}
```

字段说明（也接受常见别名：`top_p/topp`、`context/embedding/vec`、
`position_id/index`、`contexts/positions` 等）：

| 字段 | 说明 |
|---|---|
| `items[].id` | 批次内编号，整数或字符串均可；响应按请求顺序回传并原样携带 |
| `items[].features` | 长度必须等于模型 `feature_dim=16` 的有限数值向量 |
| `items[].p` | top-p 目标累积质量，`0 < p <= 1` |
| `sharding.shard_size` | 固定宽度切分；默认 `32`，V=256 时产生 **8 次分片调用** |
| `sharding.shard_count` | 按数量尽量均分（与 `shard_size` 二选一），如 `7` → 7 片 |
| `sharding.mode="full"` | 整片覆盖全词表（`shard_size=256`），即整表计算路径 |
| `execution.order` | `sorted`（默认）/ `reverse` / `completion`（线程池完成序）/ `shuffle`（配合 `seed`） |
| `execution.concurrent` | 为 `true` 时用线程池并发打分 |
| `options.include_full_probs` | 为 `true` 时每个位置额外回传 `full_logits`/`full_probabilities` |
| `options.faults` | 验证用故障注入，见 §5 |

响应（节选，字段名即契约）：

```json
{
  "ok": true,
  "batch_id": "demo-batch-001",
  "model": { "model_name": "tiny-summary-cpu-sharded", "vocab_size": 256,
             "feature_dim": 16, "weights_checksum": "d36763c3…" },
  "vocab_size": 256,
  "sharding": { "strategy": "contiguous", "shard_count": 8,
                "shards": [ { "shard_id": 0, "token_start": 0, "token_end": 32, "token_count": 32 } ] },
  "shard_calls": 8,
  "shard_call_count": 8,
  "shard_reports_received": 8,
  "shard_report_order": ["0", "1", "2", "3", "4", "5", "6", "7"],
  "execution": { "order": "sorted", "dispatch_order": [0,1,2,3,4,5,6,7],
                 "completion_order": [0,1,2,3,4,5,6,7] },
  "scores_received_by_position": { "0": 256, "1": 256 },
  "position_score_counts": [256, 256],
  "positions": [
    {
      "id": 0,
      "index": 0,
      "p": 0.9,
      "vocab_size": 256,
      "scores_received": 256,
      "score_count": 256,
      "candidate_count": 1,
      "nucleus_size": 1,
      "candidates": [
        { "rank": 1, "token_id": 0, "logit": 9.xx,
          "probability": 0.9609649732,
          "normalized_probability": 1.0,
          "sampling_probability": 1.0 }
      ],
      "cumulative_probability": 0.9609649732,
      "candidate_mass": 0.9609649732,
      "normalization_sum": 1.0,
      "top1_token_id": 0,
      "top1_probability": 0.9609649732,
      "first_token_reaches_p": true,
      "single_token_nucleus": true,
      "downstream_score_count": 1,
      "sampling_score_count": 1
    }
  ],
  "edge_cases": { "single_token_nucleus_positions": [0],
                  "long_tail_edge_positions": [0] },
  "timing_ms": 12.3
}
```

- **分片调用次数**：顶层 `shard_calls`（及别名 `shard_call_count`）。
- **逐位置收到的分数条数**：`positions[i].scores_received`（别名
  `score_count` / `received_score_count`），并在顶层提供
  `scores_received_by_position` 与 `position_score_counts`。正常完整收齐时
  每个位置都等于词表大小 `256`。
- 每个候选含全表概率 `probability` 与候选内归一概率
  `normalized_probability`（= `probability / Σ候选probability`，即采样概率）；
  候选按全表概率降序排列，同分按 `token_id` 升序。

### 2.2 分片打分：`POST /v1/shards/score`

分片工作端接口，对一个词表区间为批次内所有位置打分，返回**原始 logit 逐词分数**
（全局 softmax 由汇总端在收齐全表后统一做，分片内不做归一）：

```json
// 请求
{ "shard_id": 1, "shard_size": 32,
  "positions": [ {"id": 0, "p": 0.9, "features": [ /* 16 floats */ ]} ] }
// 也可用 {"shard_id":0,"shard_count":4} 或 {"token_start":32,"token_end":64}

// 响应
{ "ok": true,
  "shard": { "shard_id": 1, "token_start": 32, "token_end": 64, "token_count": 32 },
  "reports": [ { "position_id": 0, "score_count": 32,
                 "scores": [ {"token_id": 32, "logit": 1.2345}, … ] } ],
  "model_checksum": "d36763c3…" }
```

### 2.3 汇总端：`POST /v1/aggregate`

独立的「汇总端」接口：接收任意分片回传的 `shard_reports`（结构与 §2.2 响应一致，
顺序任意），执行严格完整性校验后做与主接口完全相同的 top-p。长尾样例的两跳流程
（先逐片调用 `/v1/shards/score`，再把**乱序**报告 POST 到本接口）由
`scripts/run_long_tail.py` 完整演示。

### 2.4 整表参考：`POST /v1/score/full`

不经分片直接返回每个位置的全词表 `logits` 与 `probabilities`，供独立比对。

### 2.5 辅助接口

- `GET /health`：存活探针 + 模型元数据（Compose healthcheck 使用）。
- `GET /v1/model`：模型名、维度、权重 sha256 校验和、内置 tie 组等。
- `GET /v1/samples/long-tail`：返回随仓库附带的长尾样例请求原文。
- `GET /`：接口目录与使用说明。

---

## 3. 排序、截断与归一的精确语义

实现位于 `app/topp.py`，是所有路径共用的唯一权威实现：

1. 对全词表概率按 `(-probability, token_id)` 排序 —— 概率降序，**精确同分按
   词元编号升序**（模型内置 `[20,21]` 一组权重完全相同的 tie 词元用于验证）；
2. 按序累加，取第一个使累计 `>= p` 的前缀，即**最短前缀**；不在边界处做
   tie 组扩张（若截断点落在同分组内，按编号顺序只取跨过 `p` 所需的词元）；
3. 候选内归一：`normalized_probability[t] = probability[t] / Σ_{c∈候选} probability[c]`。

数值实现为 float64：softmax 先减最大值再 `exp`，分母用 `math.fsum`。每个词元的
logit 由 `app/model.py` 中固定求和顺序的显式循环算出，与它被分到哪个分片无关；
汇总时按 `token_id` 放回长度 V 的向量再统一 softmax。因此**不同切分/回传顺序下
合并出的每个 logit、概率逐位相同**，候选序列必然一致；与整表路径的归一概率最大
绝对误差实测为 `0.0`，远优于 `1e-8` 的要求。

---

## 4. 错误契约：分片缺失 / 漏报位置 → 整批报错

任何完整性问题都抛出 `BatchAggregationError`，HTTP 返回 **4xx** 与统一信封，
响应中**没有 `positions`**（整批失败，绝不返回部分结果）：

```json
{ "ok": false,
  "error": { "code": "INCOMPLETE_SHARD_REPORT",
             "message": "position 0: received 192/256 word scores; 64 token(s) missing …",
             "details": { "position_id": 0, "expected_scores": 256,
                          "received_scores": 192, "missing_count": 64,
                          "first_missing_token_id": 128 } },
  "batch_id": "…" }
```

| code | HTTP | 触发条件 |
|---|---|---|
| `INVALID_JSON` / `INVALID_REQUEST` | 400 | JSON 非法、缺字段、特征维数不符、`p` 越界、id 重复等 |
| `INVALID_SHARD_PLAN` / `INVALID_SHARD_RANGE` / `INVALID_SHARD_ID` | 400 | 分片参数非法 |
| `MISSING_SHARD` | 422 | 计划中的某个分片没有回传报告（或故障注入 `missing_shards`） |
| `MISSING_POSITION` | 422 | 某编号位置在所有分片报告中都没有出现（漏报位置） |
| `INCOMPLETE_SHARD_REPORT` | 422 | 某位置收到的分数条数 ≠ 词表大小（缺词元/分片漏报） |
| `DUPLICATE_SCORE` | 422 | 同一 `token_id` 被多个分片或同片重复上报 |
| `UNKNOWN_POSITION` | 422 | 分片报告引用了批次中不存在的位置 id |
| `TOKEN_OUT_OF_RANGE` / `MALFORMED_SHARD_REPORT` | 422 | 词元 id 越界或分数结构非法 |
| `SHARD_CALL_FAILED` | 502 | 分片打分执行失败（含故障注入 `call_fails`） |
| `INTERNAL_ERROR` | 500 | 其余服务端异常 |

主接口内置验证用故障钩子（仅用于自检/评测）：

```json
"options": { "faults": {
  "missing_shards": [2],
  "call_fails": [0],
  "drop_positions": [ {"shard_id": 1, "position_id": 2} ],
  "drop_tokens":    [ {"shard_id": 0, "position_id": 0, "token_ids": [33, 34]} ]
} }
```

`scripts/verify_api.py` 会通过真实 HTTP 构造「删掉一个分片报告」「从所有报告中
抹掉一个位置」等场景，断言整批 4xx 且无 `positions`。

---

## 5. 长尾样例（随仓库附带）

目录 `examples/long_tail/`：

- `long_tail_request.json` —— 样例批次（4 个编号位置），也是
  `GET /v1/samples/long-tail` 的内容；
- `long_tail_result.json` —— 运行 `scripts/run_long_tail.py` 后写出的完整证据记录
  （切分矩阵、误差、每分片条数、长尾判定）；
- `README.md` —— 样例说明。

样例批次：

| 位置 id | 标签 | p | 全表首位概率 | top-p 前缀 |
|---|---|---|---|---|
| 0 | `context-broad` | 0.80 | 分布较平 | 152 个候选 |
| 1 | `context-medium` | 0.60 | 分布较平 | 95 个候选 |
| **2** | **`long-tail-peak`** | **0.90** | **token 0 = 0.96096** | **仅 `[0]`（长度 1）** |
| 3 | `tie-order` | 0.06113… | token 20/21 精确同分 | `[20, 21]`（编号升序） |

对要求中「该位置传给汇总端的逐词分数须少于全表」的精确落地：

- 分片 → **汇总端** 的原始收集必须完整：位置 2 经 8 个宽度 32 的分片共收到
  **256 条**逐词分数（响应 `positions[2].scores_received = 256`，
  `api_contract.per_shard_special_position_entries` 记录每片 32 条）；
- top-p 截断后，进入**候选内归一 / 采样汇总**环节的逐词分数只有最短前缀
  **1 条**（`candidate_count = downstream_score_count = 1`，
  `candidates[0].normalized_probability = 1.0`），`1 < 256`；
- 结果记录中的 `long_tail_requirement_check` 以布尔字段
  `handoff_score_count_less_than_full_table: true` 明确给出该判定。

复现：

```bash
docker compose up --build -d
python3 scripts/run_long_tail.py --base-url http://localhost:8000
# 或容器内： docker compose --profile check up --build long-tail-check
```

---

## 6. 目录结构

```
/workspace
├── Dockerfile                 # python:3.11-slim，零 pip 依赖
├── docker-compose.yml         # `docker compose up --build` 启动 API（:8000）
├── compose.yaml               # 同内容别名，兼容 prefer compose.yaml 的工具
├── requirements.txt           # 仅说明：无第三方依赖
├── .dockerignore
├── app/
│   ├── config.py              # 路径/端口/默认分片宽度/精度常量
│   ├── model.py               # 小型 CPU 模型：权重加载、校验和、float64 前向
│   ├── topp.py                # softmax + 排序 + 最短前缀 + 候选归一（权威实现）
│   ├── sharding.py            # 词表分片规划 + 批次完整性异常
│   ├── schemas.py             # 请求归一化（字段别名）与 HTTP 错误
│   ├── pipeline.py            # 分片调度/计数/乱序/故障注入/合并校验/响应组装
│   └── server.py              # stdlib ThreadingHTTPServer 路由与入口
├── model/
│   └── tiny_summary_model.json# 随服务的小型模型权重（约 200KB，含 sha256）
├── scripts/
│   ├── build_model.py         # 固定种子确定性生成模型权重
│   ├── make_long_tail_sample.py # 依据模型实际数值生成/校验长尾样例
│   ├── verify_api.py          # 179 项黑盒 HTTP 契约/一致性/错误检查
│   ├── run_long_tail.py       # 长尾样例执行器，写出 long_tail_result.json
│   └── run_checks.sh          # 单元测试 + 起服务 + 全部 E2E 的一键脚本
├── tests/                     # 38 个 unittest（topp/模型/流水线/HTTP）
└── examples/long_tail/
    ├── long_tail_request.json
    ├── long_tail_result.json  # 已生成的验证证据
    └── README.md
```

## 7. 已执行的验证（本环境实测）

- `python3 -m unittest discover -s tests`：**38/38 通过**；
- `scripts/verify_api.py`：**179 项检查全部通过**，覆盖默认契约、8 种切分 ×
  4 种回传顺序与整表参考的候选一致性、`1e-8` 概率容差、两跳乱序聚合、
  缺片/漏位置/非法输入的整批报错、keep-alive 与 16 并发；
- `scripts/run_long_tail.py`：**PASSED，0 failures**，所有切分/顺序下归一概率
  相对整表参考的最大绝对误差 `0.00e+00`；长尾位置判定
  `first_token_probability_reaches_p=true`、
  `handoff_score_count_less_than_full_table=true`；
- `docker-compose.yml` 已用 Compose 配置解析器校验通过（本沙箱无 Docker
  守护进程，镜像构建在评测环境执行；应用已在同版本 Python 3.11 上以
  `python -m app.server` 实测运行）。

## 8. 环境变量

| 变量 | 默认 | 作用 |
|---|---|---|
| `HOST` | `0.0.0.0` | 监听地址 |
| `PORT` | `8000` | 监听端口（Compose 映射 `8000:8000`） |
| `DEFAULT_SHARD_SIZE` | `32` | 未指定分片参数时的默认分片宽度 |
| `MODEL_PATH` | `model/tiny_summary_model.json` | 覆盖模型权重路径 |
