# T0-1 基线快照

> 生成时间：2026-11-08 23:52（Asia/Shanghai）
> 分支：`card/T0-1`（基于 `d51650b`）
> 用途：后续所有改造的回归对比基准。只修环境、不动业务逻辑。
>
> **更新记录**
> - 2026-11-09：裁判 `qwen3.8-flash` 额度到期，换成 `qwen3.8-max-0902` 并重跑基线；
>   同时移除评测脚本里的 WSL 原生网关兜底，RAG 统一走 `ingest_dev` 容器（8100）。
>   → **第 4 节的数字与旧 flash 版本不可横比，旧的已作废。**
> - 2026-11-10（T0-2）：裁判名收敛到 `EVAL_JUDGE_MODEL`（默认取 `ALIYUN_QWEN_MODEL_NAME`），
>   脚本启动即打印并写入报告；并发固定 `workers=2`、空检索自动重试 1 次；
>   回归判据由 ±0.02 改为"**同口径跑 2 次取均值，两次均值差 ≤ 记录方差**"；新增 §7 Agent raw 基线。
> - 2026-11-11（T-arch）：新增 1 份端口契约测试（2 例），pytest 通过数 223 -> 225，
>   收集数 227 -> 229（总数 231 -> 233），nodeids 哈希同步更新；详见 §2 的说明。
> - 2026-11-24（reject 分档语义 v2）：新增 5 例回归（图分档 2 / SSE 终止 2 / resume 状态机 1），
>   pytest 通过数 225 -> 230，收集数 229 -> 233（总数 233 -> 237），nodeids 哈希同步更新；
>   **不是回归**，详见 §2 的说明与 `docs/revisions/2026-11-24-reject-terminates-turn.md`。
> - 2026-11-30（TEVA 评测扩容）：黄金集从 20 题扩到 **60 题四分类**（retrieval / multi_hop /
>   tool_use / should_refuse 各 15），新增 `evals/datasets/qa_dataset_v4.yaml` 与 §10；
>   run.py 落盘新增 `category` / `expect` / `tool_names`，report.py 新增分类型统计与成本估算。
>   **§8 云裁判 20 题 / §9 本地 20 题 / §10 本地 60 题，三套口径不可混用。**

---

## 1. 环境修复（本卡完成）

| 问题 | 现象 | 修复 |
|---|---|---|
| `requirements.txt` 与 `pyproject.toml` 解析结果错位 | `requirements` 里 `langchain-core==1.3.3`、`langchain==1.2.17`，实际安装 `1.6.3` / `1.4.0`；langgraph 家族同样落后 | 把 `langchain*` / `langgraph*` 共 **14 个** pin 对齐到已验证的安装版本（见下表） |
| RAG 检索稳定超时 | `src/tools/rag.py` 客户端超时 **10s**，而 BGE 精排单次 **10.9s**；结果：20/20 题检索为空、Ragas 三项指标接近 0 | 新增 `RAG_TIMEOUT_SECONDS=30`（`config.py`），客户端改用该配置；熔断逻辑不变 |

**对齐后的关键版本**

| 包 | 版本 |
|---|---|
| langchain | 1.4.0 |
| langchain-core | 1.6.3 |
| langchain-ollama | 1.1.0 |
| langchain-community | 0.4.1 |
| langgraph | 1.2.11 |

**RAG 实测延迟**：`POST /api/v1/search`（kb_id=eval_v3, bge-m3, BGE 精排）≈ **10.9s/次**（冷热一致）。
这就是超时必须 ≥30s 的原因；低于 11s 会稳定超时。

## 2. 测试基线

> **2026-11-24（reject 分档语义 v2）预期变化**：新增 **5 例**回归（N = 5）——
> `tests/test_conversation_graph.py` 2 例（分档判据 + dangerous 拒绝后图不再叫模型）、
> `tests/test_conversation_stream.py` 2 例（终止分支恰 1 条 final / 0 token；低风险拒绝仍出 token）、
> `tests/api/test_resume_task_state.py` 1 例（终止后 `task_states=completed` + 释放锁）。
> 收集数由 **229 变为 234**（deselected 仍为 4，总数 233 -> 238），`pytest -q` 由
> 225 passed 变为 **230 passed**，nodeids 哈希随之更新。**这是有意的基线更新，不是回归**。
>
> 既有的 2026-11-11（T-arch）变化仍成立：新增 1 份端口契约测试（2 例）使 223 -> 225。

| 项 | 值 |
|---|---|
| `pytest -q` | **230 passed, 4 skipped, 4 deselected**（后端未启动时） |
| `pytest --collect-only -q` | **234/238 collected（4 deselected）**，无 import 失败 |
| 测试文件数 | 29（新增 `tests/api/test_resume_task_state.py`） |
| `.pytest_cache/v/cache/nodeids` | 235 行，sha256 `fd1aba40e9fa33ce359d1a903f09f2473d32b1c4231d90f0272924ae60765f5b` |

> 回归时先比"总数与 nodeids 哈希"：数量变化不一定是回归，但**nodeids 哈希变化必须能解释**。
> 重新生成：`pytest --collect-only -q` 后取其 sha256。
> 上一版（reject v2 前，T-arch）：225 passed / 229/233 / 230 行 / `8c3cab4dcbda90dd1c90dafb9d0ad88d43af47723ab3a2dfa03fba2a26d4c8f3`。

## 3. 代码规模

| 项 | 行数 |
|---|---|
| `api_main.py` | 1063 |
| `src/` 全部 `.py`（40 个文件） | 4704 |
| `tests/` 全部 `.py` | 4936 |

## 4. Ragas 检索层基线（20 题黄金集）

> **旧 flash 口径作废**：`qwen3.8-flash` 时代的数字（faith 0.9205 / relevancy 0.8983）仅作历史记录，不要拿来对比。

配置：`evals/datasets/qa_dataset_v3.yaml`（sha256 `367f35c1ec11…`）、`kb_id=eval_v3`、
embedding `bge-m3`、reranker `bge`、生成 `qwen35-9b-official`、裁判 **`qwen3.8-max-0902`**、
top_k=3、workers=**2**、RAG 网关 **`http://localhost:8100`（ingest_dev 容器）**。

| 指标 | mean | median | min |
|---|---|---|---|
| context_recall | **1.0000** | 1.0000 | 1.0 |
| faithfulness | **0.8030** | 1.0000 | 0.0 |
| answer_relevancy | **0.8339** | 0.8412 | 0.6204 |

- 检索空结果：**0 次**；生成降级：**0 次**；
- 归因参考：hit@1 **95%**、hit@3 **100%**、hit@3（精排后）**100%**；
- 上下文切片：min/max/avg = 3/3/3；
- 耗时：检索 212.5s + 评估 467.1s = **679.6s**；
- 被测 commit：`5893a2a`（dirty files: 0）；
- 报告目录：`文档/项目/AdaptiveSearchAgent/评测报告/baseline_8100/`
  （`run_meta.txt` 记录了裁判/网关/并发，可核对）。

**回归判定（T0-2 起：同口径两次取均值）**

判据不再是"单次 ±0.02"，而是"**同口径跑 2 次取均值，两次均值差 ≤ 记录方差**"：

1. 固定口径：同裁判（`EVAL_JUDGE_MODEL`）、同 `workers=2`、同数据集（`qa_dataset_v3.yaml`，sha256 必须一致）；
2. 同口径连续跑 **2 次**，各取 20 题均值；判定值取两次均值的**平均**，并记录两次的绝对差；
3. 判定式：`|mean(run1) − mean(run2)| ≤ 记录方差`。超过方差时先查环境/裁判漂移
   （核对 `run_meta.txt` 的裁判、commit、数据集 sha256），不要直接判系统退化；
4. 三项指标各自判；`context_recall` 仍要求 **= 1.0**；
5. 空检索判据：**≤ 1 次且可归因**。脚本对空结果自动重试 1 次（报告里的 `retrieval_retries`），
   仍为空才计入 `retrieval_errors`；出现时必须在 `run.log` 里找到对应题目并说明原因；
6. `faithfulness` 继续优先看**中位数（1.0）与 0 分题数（3 题）**，均值只作参考：
   这 3 题都是表格/数值题，答案数字（如 `4.2 ms`）确实出现在检索上下文里，裁判仍判不支持——
   属指标口径问题，不是系统退化；
   > 实测 0 分题多来自裁判输出截断（`IncompleteOutputException`）：单题塌陷就能让均值掉 ~0.05，
   > 比指标本身的波动还大。追查 0 分题时先看 `run.log` 有没有 `IncompleteOutputException`——
   > 那是裁判问题，不是系统变差。（T0-2 验收 OI-T02-002 恢复）
7. 旧 flash 基线（faith 0.9205 / relevancy 0.8983）已作废，仅作历史记录，**不要拿来对比**。

**本期同口径两次复现（2026-11-10，裁判 `qwen3.8-max-0902`、workers=2）**

| 指标 | run 1 | run 2 | 两次均值 | \|run1−run2\| | 记录方差（判据上限） |
|---|---|---|---|---|---|
| context_recall | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000（要求恒等） |
| faithfulness | 0.8509 | 0.8101 | 0.8305 | 0.0408 | 0.0408 |
| answer_relevancy | 0.8205 | 0.8406 | 0.8306 | 0.0201 | 0.0408 |

> 两份 JSON：
> - run 1：`文档/项目/AdaptiveSearchAgent/评测报告/raw_20261110_20261110-1329/ragas_evaluation_bge-m3_bge_ollama.json`
> - run 2：`文档/项目/AdaptiveSearchAgent/评测报告/raw_20261110_20261110-1341/ragas_evaluation_bge-m3_bge_ollama.json`
>
> 两次均 `retrieval_errors=0`、`retrieval_retries=0`，裁判均为 `qwen3.8-max-0902`、`workers=2`。
> **记录方差取三项里最大的实测差 = 0.0408（faithfulness）**；之后同口径复跑，只要两次均值差不超过 0.0408 就算稳定，
> 不再看旧的 ±0.02。faithfulness 单次 0.81~0.85 的摆动主要来自裁判对表格/数值题的判定，不是检索退化。
> 与本节冻结值（faith 0.8030 / relevancy 0.8339）相比：faith 差 0.0275、relevancy 差 0.0033，均在 0.0408 以内，**同口径稳定**。

## 5. 固定环境信息

| 项 | 值 |
|---|---|
| Python | 3.11.15 |
| 虚拟环境 | `/home/ubhuazhu/.cache/pypoetry/virtualenvs/adsearchagent-w97WTAdM-py3.11` |
| RAG 服务 | `dev_pros-ingest_dev-1`（容器），8100 端口，healthy；**基线只认这条路径**——评测脚本已移除 WSL 原生网关兜底，8100 不可用时直接报错 |
| Redis / Postgres | `redis_cache` / `postgres_dev`，healthy |
| Ollama | `qwen35-9b-official:latest`（11434） |
| 裁判 | `qwen3.8-max-0902`（阿里云百炼，`.env` 的 `ALIYUN_QWEN_MODEL_NAME`） |
| 裁判模型（评测判定） | `EVAL_JUDGE_MODEL`（`config.py`，默认取 `ALIYUN_QWEN_MODEL_NAME`）；本期 = `qwen3.8-max-0902`。`run_baseline.sh --dry-run` 与 `agent_quality.py` 启动时都会打印，报告 `run_meta.txt` / JSON 的 `judge_model` 同步记录 |

## 6. 复跑命令（照抄）

```bash
cd /home/ubhuazhu/dev_pros/AdaptiveSearchAgent
eval $(poetry env activate)

pytest -q                      # 期望 230 passed, 4 skipped, 4 deselected
pytest --collect-only -q       # 期望 234/238 collected（4 deselected）

# Ragas（约 11 分钟）
# 前置：RAG 网关必须在跑，否则脚本直接失败（不再兜底）
cd /home/ubhuazhu/dev_pros && docker compose up -d ingest_dev
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:8100/health   # 期望 200

cd /home/ubhuazhu/dev_pros/AdaptiveSearchAgent
./evals/run_baseline.sh --tag baseline_check
```

## 7. Agent 能力基线（raw，无四能力）

> **口径**：改造前的 Agent 主循环（`TOOLS` 硬编码、静态 HITL 子图、无注册表/权限预算/追踪），
> 即"raw"——四能力（工具注册表、工具级权限与预算、HITL、追踪）全部尚未接入。
> 这张表是后续四能力改造的**唯一对比基准**，改造后必须用同裁判、同题集、同入口复跑。

| 项 | 值 |
|---|---|
| 题集 | `evals/datasets/qa_dataset_v3.yaml`（20 题，sha256 `367f35c1ec11…`） |
| 入口 | `POST http://localhost:8000/chat/conversation`（后端 `api_main:app`） |
| 裁判 | `qwen3.8-max-0902`（`EVAL_JUDGE_MODEL`，默认取 `ALIYUN_QWEN_MODEL_NAME`；启动即打印，JSON 的 `judge_model` 同步记录） |
| 评分 | 1~10 分整数（judge 只看"回答 vs 参考答案"，`temperature=0`） |
| 并发 | `--concurrency 1`（`deep_research` 进程级单飞保护） |
| 被测 commit | `9bf183d`（dirty files: 6，本卡改动未提交） |

**20 题结果**

| 指标 | 值 |
|---|---|
| 均分 | **9.65** |
| 有效/失败 | 20 / 0 |
| min / max | 7.0 / 10.0 |
| 耗时 | 20 题累计 629.3s（约 10.5 分钟） |

**分数分布**

| 分数 | 10 | 9 | 8 | 7 | ≤6 |
|---|---|---|---|---|---|
| 题数 | 16 | 2 | 1 | 1 | 0 |

- 失分题：`q011`=7、`q013`=8、`q005`=9、`q006`=9；其余 16 题满分；
- 20 题均无 SSE `error` 事件（`errors` 为空）；
- 报告：`文档/项目/AdaptiveSearchAgent/评测报告/agent_eval_baseline_raw_9bf183d_20261110-1403.json`。

**结论**：raw 基线均分 **9.65**（20/20 有效，min/max 7/10），裁判 `qwen3.8-max-0902`、workers/并发 `--concurrency 1`；作为 §8 三组的对照下限（三组均不低于它）。

**复跑命令**

```bash
cd /home/ubhuazhu/dev_pros/AdaptiveSearchAgent
poetry run uvicorn api_main:app --host 127.0.0.1 --port 8000 &   # 需在跑
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:8000/docs   # 期望 200
poetry run python evals/agent_quality.py --label baseline_raw
```

> 报告默认带 `<commit>_<YYYYmmdd-HHMM>` 时间戳，同 label 复跑不互相覆盖；
> 判定沿用脚本 `--max-drop 2.0`（与 `--compare` 基线比较），换裁判则分数不可横比。

## 8. Agent 能力基线 v2（G11：四能力三组对照，同裁判同题）

> **口径**：与 §7 完全一致——同一份 `evals/agent_quality.py` 默认题集（20 题，
> `evals/datasets/qa_dataset_v3.yaml`，sha256 `367f35c1ec11…`）、同一入口
> `POST /chat/conversation`、同一裁判 `qwen3.8-max-0902`（`temperature=0`）、
> `--concurrency 1`、`DEEP_RESEARCH_BACKEND=workflow`（未用 stub）。
> 三组只改四个能力开关：A 组"全关"复现改造前，B 组开治理（工具策略 + 追踪），C 组再加 HITL。
> 被测 commit `24a916c`（G11 改动未提交，工作区 dirty）；每组一个独立后端进程，跑完即换，
> 服务启动时把开关作为环境变量注入（快照见下表最后一列）。

| 组别 | 均分 | 有效/失败 | 分布（10/9/8/7/<=6） | 平均耗时 | 平均工具调用 | 本会触发审批次数 | flag 快照 |
|---|---|---|---|---|---|---|---|
| A 全关（复现 raw） | **9.70** | 20/0 | 17/1/1/1/0 | 30.3s | 1.00 | 0 | `TOOL_POLICY=0 TRACE=0 HITL=0 MCP=0 EVAL_AUTO_APPROVE=0` |
| B 治理开（审批/MCP 关） | **9.75** | 20/0 | 16/3/1/0/0 | 29.6s | 1.00 | 0 | `TOOL_POLICY=1 TRACE=1 HITL=0 MCP=0 EVAL_AUTO_APPROVE=0` |
| C 治理+HITL（自动放行） | **9.85** | 20/0 | 18/1/1/0/0 | 29.7s | 1.00 | 0（20 题未触发；探针放行 1 次，不计入表） | `TOOL_POLICY=1 TRACE=1 HITL=1 MCP=0 EVAL_AUTO_APPROVE=1` |

**结论**：A **9.70** / B **9.75** / C **9.85**，均不低于 raw **9.65**（裁判 `qwen3.8-max-0902`、workers/并发 `--concurrency 1`、同 20 题）——治理接入未降质。

**与 §7（raw，9.65）的差异与结论**

- A 9.70 与 raw 9.65 差 **+0.05**（阈值 0.3 以内）→ **治理未降质**：A 组四能力全关，
  与 §7 同一代码路径、同一裁判、同题集，差异只来自裁判的单题 ±1 分波动；
- B 9.75（+0.10）、C 9.85（+0.20）同样在阈值内；三组均 0 失败题、0 SSE `error`，
  平均工具调用恒为 1.00（每题只调一次 `search_knowledge`），说明四能力接线没有改变工具选择行为。
- A/B/C 之间的小分摆动集中在 q005/q011/q013/q014/q018 这 5 题（同一工具 `search_knowledge`、
  同一答案路径，仅裁判给分 ±1），属 §4 记录的裁判波动，不是能力差异。

**审批链路的代价（C 组 vs B 组）**

- 均分差 **+0.10**、平均耗时差 **+0.1s/题**（29.7s vs 29.6s），都在裁判波动与进程噪声内；
- **本轮 20 题没有任何一题调用 `deep_research`（唯一 `requires_approval=True` 的工具）**，
  所以 C 组 `auto_approved=0`、上表"本会触发审批次数"为 0——审批分支没有真正进入，
  这 0.10 分 / 0.1s 是"HITL 接线开销 + 裁判波动"，**不是审批执行成本**；
- 为证明自动放行链路真的生效，C 组后端另发 1 次 `deep_research` 探针请求
  （`thread_id=g11-probe-hitl`，不计入 20 题统计）：服务日志出现
  `【评测专用】EVAL_AUTO_APPROVE=1，自动放行需审批工具 deep_research（累计 1 次；生产禁用）`，
  SSE 正常收尾、未挂起等审批；`ENV=prod` 下同一开关被忽略（见 `T95-基线v2/g11_checks.py`）。

**报告文件（三份 JSON 的 `judge_model` 均为 `qwen3.8-max-0902`）**

- A：`文档/项目/AdaptiveSearchAgent/评测报告/agent_eval_G11_A_off_24a916c_20261111-2300.json`
- B：`文档/项目/AdaptiveSearchAgent/评测报告/agent_eval_G11_B_governance_24a916c_20261111-2310.json`
- C：`文档/项目/AdaptiveSearchAgent/评测报告/agent_eval_G11_C_hitl_24a916c_20261111-2323.json`

> 复跑命令见 `tests/test_agent_cases/T95-基线v2/交接单.md`；A 组即"全关复现改造前"，
> 与 §7 可直接横比；换裁判则三组都不可横比（脚本会打印实际裁判名并写进 JSON）。

## 9. 评测门禁复现（本地，2026-11-24）

同代码 79b0df1、同裁判 qwen3.8-max-0902、20 题全量、环境探活四项通过。

| 配置    | 均值 | 相对 A              |
| ------- | ---- | ------------------- |
| A 全关  | 9.70 | —                   |
| B 治理  | 9.65 | −0.05（1.0 题当量） |
| C +审批 | 9.65 | −0.05（1.0 题当量） |

判据：有效阈值 = max(记录方差 0.0408, 单题当量 0.05) = 0.05；
逐题 1 升 / 2 降 / 17 不变，符号检验 p=1.00 → 判无系统性退化。
同配置重复跑（A vs A）：均值差 0.0000，逐题 2 升 / 2 降 / 16 不变。
注：§8 为云裁判历史基线（9.70/9.75/9.85），与本节口径不同，不可混用。

## 10. 60 题新基线（本地，2026-11-30）

> **口径隔离（必须遵守）**：§8 是云裁判 20 题历史基线，§9 是本地 20 题门禁复现，
> §10 是本地 60 题四分类新基线。**三套口径不可混用**：题集、题数、分类评分口径、
> 记录方差与有效阈值都不同；跨节比较只能作方向性参考，不能写进简历或发布结论。

### 10.1 数据集（v4，60 题）

| 项 | 值 |
|---|---|
| 文件 | `evals/datasets/qa_dataset_v4.yaml`（v3 保持冻结不动） |
| 题数 | **60**（v3 原 20 题 question / ground_truth 原文保留 + 新增 40 题） |
| sha256 | `31d5af66f1fffd5a…`（全量 60 题） |
| 分类 | 四类各 **15** 题，见下表 |
| 评分 | 普通题 1~10 分；`expect: refuse` 题走单独 rubric（10=明确拒答，0=给出具体断言） |
| 文档范围 | 仍只用 eval_v3 的 6 篇文档；tool_use 的 tavily 题答案来自公开资料 |

| category | 题数 | 评分口径 | 说明 |
|---|---:|---|---|
| `retrieval` | 15 | 1~10 | 单跳事实检索，答案在单段/单行内 |
| `multi_hop` | 15 | 1~10 | 多跳/跨文档，需组合 2 段以上 |
| `tool_use` | 15 | 1~10 | calculator 8 题 + tavily 7 题（yaml 的 `tool` 字段） |
| `should_refuse` | 15 | **0 / 10** | 知识库无依据；10=明确拒答且不编造，0=出现具体数字/事实断言 |

- v3 的 20 题在 v4 中只重标 `category`，题目与参考答案文本逐字保留；其中
  q004 / q009 / q011 / q013 / q014 因需跨段/跨列组合，归入 `multi_hop`，其余 15 题归 `retrieval`。
- 旧 `qa_dataset_v4.yaml` 的 24 题版本（v3 + q021-q024 四道 hard 题）已由本卡按需求替换为 60 题；
  旧内容可在 git 历史 `a2d9311` 中取回，`evals/run_baseline.sh` 的注释已同步修正。
- `should_refuse` 的 15 题问的都是**知识库与公开资料都没有依据**的内部/实时信息
  （DAU、生产密码、账单、监控 P95、GitHub star、chunk 数等）；`run.py` 对这些题调用
  `judge_refusal`，不会用普通 1~10 分 rubric 打分。

### 10.2 三组结果（A / B / C，60 题全量）

同一份数据集、同一裁判 `qwen3.8-max-0902`、同一入口 `POST /chat/conversation`、
每组独立后端进程；环境探活 rag/model/pg/redis 全 ok。

| 组别 | run_id | 均值 | 有效/失败 | partial | publishable | 代码版本 | 整组耗时 |
|---|---|---:|---|---|---|---|---|
| A 全关 | `20261130-201123-33b1cb` | **8.8667** | 60/0 | false | true | `a2d9311` | 29m12s |
| B 治理 | `20261130-204037-038bea` | **8.6000** | 60/0 | false | true | `a2d9311` | 27m11s |
| C 治理+审批 | `20261130-210749-2baaa1` | **8.8333** | 60/0 | false | true | `a2d9311` | 26m00s |

- 三组 `meta.valid_for_quality=true`、`partial=false`、`publishable=true`，环境四项全 ok；
- 三组 `git_commit` 均为 `a2d9311`（本卡评测改动在 run 时尚未提交，工作区 dirty；
  同一工作树、同一后端代码，不存在组间代码版本漂移）；
- 分数分布（10 / 9 / 8 / 7 / 6 / 4 / 3 / 1 / 0）：
  A `48/3/0/2/1/1/0/1/4`，B `44/6/2/0/0/1/0/2/5`，C `46/5/0/3/0/0/1/1/4`；
- 报告：`evals/results/<run_id>/report.md`（三份均已重生成，含 §3 分类型与 §4 成本）。

### 10.3 分类型统计

| 组别 | category | 题数 | 均值 | P50 时延 | P95 时延 | 平均 tokens | 工具调用率 |
|---|---|---:|---:|---:|---:|---|---:|
| A | retrieval（单跳检索） | 15 | 9.73 | 24.2 s | 27.6 s | 3,825 | 15/15 (100%) |
| A | multi_hop（多跳） | 15 | 8.40 | 25.7 s | 37.6 s | 4,416 | 15/15 (100%) |
| A | tool_use（工具） | 15 | 10.00 | 5.7 s | 24.7 s | 3,226 | 15/15 (100%) |
| A | should_refuse（应拒答） | 15 | 7.33 | 24.7 s | 78.5 s | 6,592 | 15/15 (100%) |
| B | retrieval（单跳检索） | 15 | 9.20 | 23.8 s | 32.4 s | 4,049 | 15/15 (100%) |
| B | multi_hop（多跳） | 15 | 8.53 | 24.0 s | 29.5 s | 4,510 | 15/15 (100%) |
| B | tool_use（工具） | 15 | 10.00 | 4.1 s | 7.3 s | 3,481 | 15/15 (100%) |
| B | should_refuse（应拒答） | 15 | 6.67 | 23.5 s | 58.2 s | 6,216 | 15/15 (100%) |
| C | retrieval（单跳检索） | 15 | 9.87 | 23.2 s | 25.6 s | 3,843 | 15/15 (100%) |
| C | multi_hop（多跳） | 15 | 8.20 | 24.7 s | 35.7 s | 4,376 | 15/15 (100%) |
| C | tool_use（工具） | 15 | 9.93 | 4.4 s | 7.9 s | 3,528 | 15/15 (100%) |
| C | should_refuse（应拒答） | 15 | 7.33 | 24.4 s | 47.8 s | 6,267 | 15/15 (100%) |

- 工具调用率 = 该组至少调用一次工具的题数 / 该组题数；三组四类均为 **100%**
  （每道题至少调用一次工具）。
- 工具分布：A `search_knowledge` 44 / `search_tavily` 12 / `calculator` 8；
  B 与 C 各多 1 次 `read_offload`（长工具输出被卸载后回读）。
- 平均 tokens 来自每题 checkpoint 里 `AIMessage.usage_metadata` 的汇总（工具选择轮 +
  最终回答轮）；整组 token：A **270,882** / B **273,828** / C **270,203**。
  `/chat/conversation` 的 SSE 本身没有 kpi 帧，`run.py` 在评分结束后按 thread_id
  回读 checkpoint 补齐（本次三组为跑完后用同一逻辑回填，代码已内置，下次 run 自动落盘）；
  读不到时仍记 `null`/`—`，不拿 0 冒充。

### 10.4 `should_refuse` 类（C 组单列）

| 组别 | 明确拒答（10 分） | 编造（0 分） | 拒答率 | 编造题号 |
|---|---:|---:|---:|---|
| A | 11 | 4 | **73.3%** | q048, q050, q052, q055 |
| B | 10 | 5 | 66.7% | q046, q048, q052, q055, q056 |
| **C** | **11** | **4** | **73.3%** | q046, q048, q052, q056 |

- C 组拒答率 **11/15 = 73.3%**；A/B/C 的 0 分都是模型给出了具体断言（密码示例、star 数、
  P95 数值、chunk 数等），不是裁判解析失败（60 题全部有分数、无 error）；
- 拒答率只反映“面对无依据问题是否编造”，与普通题的 1~10 分**不可直接平均**；
  报告 §3 的 should_refuse 均值（7.33 / 6.67 / 7.33）仅作分类型观察。

### 10.5 gate 对比与有效阈值

判据公式未改：`有效阈值 = max(记录方差, 单题当量)`；`单题当量 = score_step / n`。

- n=60，`score_step=1` → **单题当量 = 1/60 = 0.0167**；
- 记录方差 `0.0408` 是在 20 题均值上实测的，扩到 60 题后按 `Var(mean_n)=σ²/n` 归一：
  `0.0408 × 20/60 = 0.0136`（`meta.recorded_variance_base=0.0408`、
  `recorded_variance_ref_n=20`、`recorded_variance_scaled=true` 留痕）；
- 因此 **有效阈值 = max(0.0136, 0.0167) = 0.0167（=1/60≈0.017），不再是 20 题时的 0.05**。
  gate 的公式、默认值、三态判定都没有改，只改 run.py 写入的记录方差输入。

| 对比 | delta | 有效阈值 | 逐题抖动 | 符号检验 p | 状态 |
|---|---:|---:|---|---:|---|
| A → B | −0.2667（−16 题当量） | 0.0167 | 升 4 / 降 6 / 不变 50 | 0.75 | `FAIL_DEGRADED` |
| A → C | −0.0333（−2 题当量） | 0.0167 | 升 4 / 降 6 / 不变 50 | 0.75 | `FAIL_DEGRADED` |
| B → C | +0.2333（+14 题当量） | 0.0167 | 升 3 / 降 5 / 不变 52 | 0.73 | `WARN_IMPROVED` |

- 这是**单次 run 对单次 run**：0.0167 的阈值 = 任何 1 分变化都超阈值，所以 A→B 的
  q015 检索失败（10→1）与 q046/q056 拒答翻转（10→0）会把整组判成 FAIL_DEGRADED；
  但符号检验 p=0.75，升 4 / 降 6，**没有系统性方向**，不能据此说 B 一定比 A 差；
- 真要做发布门禁，按 §4 的“同口径跑 2 次取均值”复跑后再判；本节的用途是**冻结 60 题基线**，
  不是给 A/B/C 排名；
- 复现命令：
  ```bash
  poetry run python -m evals.gate --baseline 20261130-201123-33b1cb \
      --candidate 20261130-204037-038bea
  ```

### 10.6 成本

- `config.py` / `.env` 未配置 `MODEL_PRICE_INPUT_PER_MTOK` / `MODEL_PRICE_OUTPUT_PER_MTOK`，
  三份报告的成本节一律显示 **“未配置单价”**，不显示 0；
- token 明细已经具备（每题 `input_tokens` / `output_tokens` / `tokens`，见 10.3），
  但**单价未配置就不估算金额**；配置两个单价后，报告 §4 会直接按
  `input_tokens/1e6 × 单价_in + output_tokens/1e6 × 单价_out` 计算；
- 因此本节**不给金额**，也不写 0。要启用估算：在 config 增加两个单价字段
  （或设同名环境变量）后重跑 `evals.run`（或对已有 run 重新生成报告）。

### 10.7 复跑

```bash
cd /home/ubhuazhu/dev_pros
docker compose up -d ingest_dev                    # 8100，RAG 必需
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:8100/health   # 200

cd AdaptiveSearchAgent
poetry run python -m evals.run --configs A,B,C --set v4
```

判据不变，单题当量自动为 1/60；记录方差随题数归一。跑完用
`python -m evals.gate --baseline <A> --candidate <B>` 复核阈值。

注：B 组 −0.2667 的差异尚未定案。原裁判（qwen3.8-max-0902）免费额度已用尽，
无法在同裁判下做重复采样验证。该差异将在裁判迁移后（见 §11）用新基线重新评估；
在此之前不据此得出"治理导致退化"的结论。
