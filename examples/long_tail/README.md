# 长尾样例：首位词元单独达到 p

本目录是任务要求附带的长尾样例，包含一个**边界解码位置**：全词表概率分布极度
集中，排序第一的词元仅凭自己的全表概率就达到了给定的 `p`，因此 top-p 的最短
前缀只有一个词元。

## 文件

- `long_tail_request.json` —— 可直接 `POST /v1/top-p` 的批次（含 `sample_meta`
  元数据，服务端会忽略该扩展字段）。也可通过 `GET /v1/samples/long-tail` 获取。
- `long_tail_result.json` —— 运行执行器后生成的证据记录（已随仓库附上一次实测
  结果），包含每种切分/顺序的候选、误差、分片条数与最终判定。

## 批次内容（模型：`tiny-summary-cpu-sharded`，V=256）

| 位置 `id` | 标签 | `p` | 关键数值 | top-p 前缀 |
|---|---|---|---|---|
| 0 | `context-broad` | 0.80 | 上下文随机，分布较平 | 152 个候选 |
| 1 | `context-medium` | 0.60 | 另一组上下文 | 95 个候选 |
| **2** | **`long-tail-peak`** | **0.90** | 专用峰值门控特征 `features[15]=1.0`，token 0 的全表概率 **0.960965** | **`[0]`（长度 1）** |
| 3 | `tie-order` | 0.061132383381167554 | 全零上下文下 token 20/21 权重完全相同、概率精确相等（各 0.040755），且为前两名；`p` 取在两者累计质量之间 | `[20, 21]`（同分按编号升序） |

模型生成器 `scripts/build_model.py` 用固定种子构造权重，并显式植入：

- `peak_token_id=0` + `peak_feature_index=15` + `peak_coefficient=9.0` 的加法门控，
  使位置 2 的首位词元稳定越过 `p=0.90`；
- `tie_groups=[[20,21]]`：两行输出权重与偏置完全复制，任意上下文下 logit 逐位
  相等，用于验证同分按词元编号升序。

`scripts/make_long_tail_sample.py` 会加载模型、实测这些数值，并据此选择 tie 位置
的 `p`（保证最短前缀恰为 `[20,21]`）后重写本请求文件。

## 「传给汇总端的逐词分数少于全表」如何成立

需要区分两段数据流：

1. **分片打分 → 汇总端（top-p 聚合）**：词表被切成 8 个宽度 32 的分片，每个
   分片对位置 2 返回 32 条逐词 logit；汇总端合并并校验后收到 **256 条**分数
   （`positions[id=2].scores_received == 256`）。这一步必须收齐，否则
   `/v1/aggregate` 与 `/v1/top-p` 会以 `MISSING_SHARD` /
   `INCOMPLETE_SHARD_REPORT` / `MISSING_POSITION` 让**整批报错**。
2. **top-p → 候选内归一 / 采样环节**：位置 2 的最短前缀只有 token 0，因此向下
   传递的逐词分数（候选列表）只有 **1 条**
   （`candidate_count == downstream_score_count == 1`，归一采样概率 `1.0`），
   **少于全表 256 条**。

`long_tail_result.json` 的 `long_tail_requirement_check` 同时记录了
`raw_per_word_scores_collected_by_aggregator: 256` 与
`per_word_scores_passed_to_candidate_normalization_sampling: 1`，以及布尔判定
`handoff_score_count_less_than_full_table: true`。

## 运行

```bash
# 1) 启动服务（任选其一）
docker compose up --build            # 仓库根目录，服务在 localhost:8000
# 或： python3 -m app.server

# 2) 执行长尾样例（默认目标 http://127.0.0.1:8000，可用 --base-url 覆盖）
python3 scripts/run_long_tail.py
#   --request examples/long_tail/long_tail_request.json
#   --out     examples/long_tail/long_tail_result.json

# 3) 容器化一键执行（结果挂载回宿主目录）
docker compose --profile check up --build long-tail-check
```

执行器会：对 6 种分片切法（宽度 32/64/128/17、分片数 7、整表 256）与多种回传
顺序调用 `/v1/top-p`；调用 8 个 `/v1/shards/score` 后把**乱序**报告 POST 到
`/v1/aggregate`；以 `/v1/score/full` 的整表结果为参考，断言候选序列一致、
归一概率绝对误差 ≤ `1e-8`（实测为 `0.0`），并校验上述长尾判定。任一断言失败
时进程以非零码退出。
