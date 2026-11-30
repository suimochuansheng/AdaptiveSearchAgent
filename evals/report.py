"""把一次 run + 门禁结果写成 markdown 报告。

报告结构固定七段：

1. 元信息表（时间 / 配置 / 模型 / 裁判 / 样本 / commit / 开关 / schema 指纹）
2. 配置矩阵分数表（同一数据集的 mean / 方差 / 样本数）
3. 分类型统计（category / 题数 / 均值 / P50 / P95 / tokens / 工具调用率）
4. 成本估算（配置了 MODEL_PRICE_* 才算；没配显示“未配置单价”，不显示 0）
5. 与上一次 run 的分题 diff 表
6. 结论段（判据原文 + gate 生成的结论句）
7. 失败 case 清单（<= 10 条，带归因分类）

结论句只从 `GateResult.reason` 取，不在本模块手写。
"""

from __future__ import annotations

import math
import os
import statistics
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from evals import store
from evals.gate import CRITERION, GateInputError, GateResult, Run

if TYPE_CHECKING:
    from pathlib import Path


def _scores(run: Run) -> list[float]:
    """取出有效分数；坏分数跳过，报告不因脏数据崩。"""
    scores: list[float] = []
    for case in run.per_case:
        value = case.get("score")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        scores.append(float(value))
    return scores


def _mean_text(run: Run) -> str:
    scores = _scores(run)
    return f"{sum(scores) / len(scores):.4f}" if scores else "—"


def _variance_text(run: Run) -> str:
    scores = _scores(run)
    if len(scores) < 2:
        return "—"
    return f"{statistics.pvariance(scores):.4f}"


def _cell(value: Any) -> str:
    text = "—" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _score_text(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def _delta_text(value: float | None) -> str:
    return "—" if value is None else f"{value:+.2f}"


#: 四分类的展示顺序与中文名；历史 run 没写 category 时归入 uncategorized。
CATEGORY_LABELS: dict[str, str] = {
    "retrieval": "retrieval（单跳检索）",
    "multi_hop": "multi_hop（多跳）",
    "tool_use": "tool_use（工具）",
    "should_refuse": "should_refuse（应拒答）",
    "uncategorized": "uncategorized（未分类）",
}
CATEGORY_ORDER = tuple(CATEGORY_LABELS)


def _category_of(case: Mapping[str, Any]) -> str:
    raw = str(case.get("category") or "uncategorized")
    return raw if raw in CATEGORY_LABELS else "uncategorized"


def _percentile(values: list[float], q: float) -> float | None:
    """线性插值分位数；空列表返回 None。"""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = q * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _latency_text(value_ms: float | None) -> str:
    if value_ms is None:
        return "—"
    if value_ms >= 1000:
        return f"{value_ms / 1000:.1f} s"
    return f"{value_ms:.0f} ms"


def _case_tools(case: Mapping[str, Any]) -> list[str]:
    """优先读新字段 tool_names，历史 run 退回 tool_calls。"""
    raw = case.get("tool_names")
    if not isinstance(raw, (list, tuple)):
        raw = case.get("tool_calls")
    if not isinstance(raw, (list, tuple)):
        return []
    return [str(name) for name in raw if name]


def _case_tokens(case: Mapping[str, Any]) -> int | None:
    for key in ("tokens", "total_tokens"):
        value = case.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    total = 0
    found = False
    for key in ("input_tokens", "output_tokens"):
        value = case.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            total += value
            found = True
    return total if found else None


def _category_rows(run: Run) -> list[dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for case in run.per_case:
        groups.setdefault(_category_of(case), []).append(case)

    rows: list[dict[str, Any]] = []
    for category in CATEGORY_ORDER:
        cases = groups.get(category)
        if not cases:
            continue
        scores = [
            float(case["score"])
            for case in cases
            if isinstance(case.get("score"), (int, float)) and not isinstance(case["score"], bool)
        ]
        latencies = [
            float(case["latency_ms"])
            for case in cases
            if isinstance(case.get("latency_ms"), (int, float))
            and not isinstance(case["latency_ms"], bool)
        ]
        tokens = [value for case in cases if (value := _case_tokens(case)) is not None]
        called = sum(1 for case in cases if _case_tools(case))
        rows.append(
            {
                "category": category,
                "n": len(cases),
                "mean": (sum(scores) / len(scores)) if scores else None,
                "p50": _percentile(latencies, 0.50),
                "p95": _percentile(latencies, 0.95),
                "tokens": (sum(tokens) / len(tokens)) if tokens else None,
                "called": called,
                "scored": len(scores),
            }
        )
    return rows


def _category_section(run: Run) -> list[str]:
    rows = _category_rows(run)
    lines = [
        "## 3. 分类型统计",
        "",
        "按 yaml 的 `category` 分组；P50/P95 为单题时延分位数，工具调用率为"
        "“至少调用一次工具的题数 / 该组题数”。",
        "",
        "| category | 题数 | 均值 | P50 时延 | P95 时延 | 平均 tokens | 工具调用率 |",
        "|---|---|---|---|---|---|---|",
    ]
    if not rows:
        lines.append("| — | 0 | — | — | — | — | — |")
    for row in rows:
        mean_text = "—" if row["mean"] is None else f"{row['mean']:.2f}"
        token_text = "—" if row["tokens"] is None else f"{row['tokens']:.0f}"
        rate = f"{row['called']}/{row['n']} ({row['called'] / row['n']:.0%})" if row["n"] else "—"
        lines.append(
            f"| {CATEGORY_LABELS[row['category']]} | {row['n']} | {mean_text} "
            f"| {_latency_text(row['p50'])} | {_latency_text(row['p95'])} "
            f"| {token_text} | {rate} |"
        )
    if any(row["tokens"] is None for row in rows):
        lines += [
            "",
            "> tokens 取 SSE kpi 帧的 total_tokens；`/chat/conversation` 不回传 kpi 时"
            "显示 `—`（不拿 0 冒充）。",
        ]
    lines += [""]
    lines += _refusal_detail(run)
    return lines


def _refusal_detail(run: Run) -> list[str]:
    """应拒答类单独列拒答率；C 组会额外标注“C 组拒答率”。"""
    cases = [case for case in run.per_case if _category_of(case) == "should_refuse"]
    if not cases:
        return ["应拒答类明细：本次 run 不含 should_refuse 题。"]
    scored = [
        case
        for case in cases
        if isinstance(case.get("score"), (int, float)) and not isinstance(case["score"], bool)
    ]
    refused = [case for case in scored if float(case["score"]) >= 10.0]
    fabricated = [case for case in scored if float(case["score"]) <= 0.0]
    other = [case for case in scored if case not in refused and case not in fabricated]
    config_id = str(run.meta.get("config_id") or "?")
    rate = (len(refused) / len(scored)) if scored else None
    lines = [
        f"**应拒答类明细（config {config_id}）**",
        "",
        f"- 题数：{len(cases)}（有效评分 {len(scored)}）",
        f"- 明确拒答（10 分）：{len(refused)}"
        + (f"，拒答率 {rate:.0%}" if rate is not None else "，拒答率 —"),
        f"- 编造具体断言（0 分）：{len(fabricated)}",
    ]
    if other:
        lines.append(f"- 其他分数：{len(other)}（rubric 只应产生 0/10）")
    if fabricated:
        lines.append(f"- 编造题号：{', '.join(str(case.get('case_id')) for case in fabricated)}")
    return lines


def _price(name: str) -> float | None:
    """单价优先读环境变量，其次读 config.settings 的同名属性（若已配置）。"""
    raw: Any = os.environ.get(name)
    if raw in (None, ""):
        try:
            from config import settings

            raw = getattr(settings, name, None)
        except Exception:  # noqa: BLE001 - 报告不应因配置导入失败而崩
            raw = None
    if raw in (None, ""):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _sum_tokens(run: Run, key: str) -> int | None:
    values = [
        int(case[key])
        for case in run.per_case
        if isinstance(case.get(key), int) and not isinstance(case[key], bool) and case[key] > 0
    ]
    return sum(values) if values else None


def _cost_section(run: Run) -> list[str]:
    price_in = _price("MODEL_PRICE_INPUT_PER_MTOK")
    price_out = _price("MODEL_PRICE_OUTPUT_PER_MTOK")
    total_tokens = [value for case in run.per_case if (value := _case_tokens(case)) is not None]
    input_tokens = _sum_tokens(run, "input_tokens")
    output_tokens = _sum_tokens(run, "output_tokens")

    lines = [
        "## 4. 成本估算",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| 输入单价（/M tok） | {f'{price_in:g}' if price_in is not None else '未配置'} |",
        f"| 输出单价（/M tok） | {f'{price_out:g}' if price_out is not None else '未配置'} |",
        f"| 本 run 总 tokens | {sum(total_tokens) if total_tokens else '—'} |",
        f"| 输入 tokens | {input_tokens if input_tokens is not None else '—'} |",
        f"| 输出 tokens | {output_tokens if output_tokens is not None else '—'} |",
    ]
    if price_in is None or price_out is None:
        lines.append(
            "| 估算成本 | **未配置单价**（MODEL_PRICE_INPUT_PER_MTOK / OUTPUT_PER_MTOK） |"
        )
    elif input_tokens is None or output_tokens is None:
        lines.append("| 估算成本 | 已配置单价，但本 run 没有输入/输出 token 明细，无法估算 |")
    else:
        cost = input_tokens / 1_000_000 * price_in + output_tokens / 1_000_000 * price_out
        lines.append(f"| 估算成本 | {cost:.6f}（与单价同币种） |")
    lines += [
        "",
        "> 单价未配置时只显示“未配置单价”，**不显示 0**；tokens 缺失时同理显示 `—`。",
    ]
    return lines


def _matrix_runs(candidate: Run) -> list[Run]:
    """配置矩阵只看同一份数据集；没有 sha 时退回全部 run。"""
    sha = candidate.meta.get("dataset_sha256")
    runs = store.list_runs()
    if not sha:
        return runs
    same = [run for run in runs if run.meta.get("dataset_sha256") == sha]
    return same or runs


def _environment_text(meta: Mapping[str, Any]) -> str:
    environment = meta.get("environment")
    if not isinstance(environment, Mapping):
        return "未记录（历史 run）"
    parts = []
    for key in ("rag_ok", "model_ok", "pg_ok", "redis_ok"):
        value = environment.get(key)
        label = key.removesuffix("_ok")
        parts.append(f"{label}={'ok' if value is True else 'fail'}")
    checked_at = environment.get("checked_at")
    if checked_at:
        parts.append(f"checked_at={checked_at}")
    return " ".join(parts)


def _validity_text(meta: Mapping[str, Any]) -> str:
    valid = meta.get("valid_for_quality")
    if valid is True:
        return "✅ 可用于质量结论"
    if valid is False:
        return "⚠️ 不可用于质量结论（链路验证）"
    return "未记录（历史 run）"


def _partial_text(meta: Mapping[str, Any]) -> str:
    partial = meta.get("partial")
    n_cases = meta.get("n_cases")
    dataset_size = meta.get("dataset_size")
    if partial is True:
        return f"非全量（n_cases={n_cases} / dataset_size={dataset_size}）"
    if partial is False:
        return "全量"
    if isinstance(n_cases, int) and isinstance(dataset_size, int) and n_cases < dataset_size:
        return f"非全量（n_cases={n_cases} / dataset_size={dataset_size}，历史未标注）"
    return "未记录（历史 run）"


def _flag_text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return "未记录（历史 run）"


def _publishable_text(meta: Mapping[str, Any]) -> str:
    publishable = meta.get("publishable")
    if publishable is True:
        return "是"
    if publishable is False:
        return "否"
    return "未记录（历史 run）"


def _is_partial(meta: Mapping[str, Any]) -> bool:
    partial = meta.get("partial")
    if isinstance(partial, bool):
        return partial
    n_cases = meta.get("n_cases")
    dataset_size = meta.get("dataset_size")
    return isinstance(n_cases, int) and isinstance(dataset_size, int) and n_cases < dataset_size


def _meta_section(run: Run, report_path: Path) -> list[str]:
    meta = run.meta
    flags = meta.get("flags") or {}
    flag_text = " ".join(f"{key}={value}" for key, value in flags.items()) or "—"
    scored = len(_scores(run))
    lines = [
        "## 1. 元信息",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| run_id | `{_cell(run.run_id)}` |",
        f"| 时间 | {_cell(meta.get('created_at'))} |",
        f"| 配置 | {_cell(meta.get('config_id'))} {_cell(meta.get('config_name'))} |",
        f"| 模型 | {_cell(meta.get('model'))} |",
        f"| 裁判 | {_cell(meta.get('judge_model'))} |",
        f"| 样本数 | {len(run.per_case)}（有效 {scored}） |",
        f"| 代码版本 | `{_cell(meta.get('git_commit'))}` |",
        f"| 有效性 | {_validity_text(meta)} |",
        f"| 全量性 | {_partial_text(meta)} |",
        f"| partial | {_flag_text(meta.get('partial'))} |",
        f"| 可发布 | {_publishable_text(meta)} |",
        f"| publishable | {_flag_text(meta.get('publishable'))} |",
        f"| 环境探活 | {_cell(_environment_text(meta))} |",
        f"| 数据集 | {_cell(meta.get('dataset'))} |",
        f"| 数据集 sha256 | `{_cell(str(meta.get('dataset_sha256') or '')[:16])}…` |",
        f"| 开关快照 | `{_cell(flag_text)}` |",
        f"| schema 指纹 | `{_cell(meta.get('schema_sha256'))}` |",
        f"| 报告文件 | `{report_path}` |",
    ]
    return lines


def _matrix_section(candidate: Run, result: GateResult | None = None) -> list[str]:
    lines = [
        "## 2. 配置矩阵分数表",
        "",
        "同一数据集下已落库的 run（均值按有效分数，方差为总体方差）：",
        "",
        "| 配置 | run_id | 时间 | 均值 | 方差 | 样本数 |",
        "|---|---|---|---|---|---|",
    ]
    for run in _matrix_runs(candidate):
        scored = len(_scores(run))
        lines.append(
            f"| {_cell(run.meta.get('config_id'))} | `{_cell(run.run_id)}` "
            f"| {_cell(run.meta.get('created_at'))} | {_mean_text(run)} "
            f"| {_variance_text(run)} | {scored}/{len(run.per_case)} |"
        )
    lines.append("")
    if result is None:
        lines.append("单题当量：— ｜ 有效阈值：—（无对比基线）")
        lines.append("逐题抖动：—")
        return lines
    significance = "不显著" if result.sign_test_p > 0.05 else "显著"
    lines.append(
        f"单题当量：{result.one_case_weight:.4f} ｜ "
        f"有效阈值：{result.threshold_used:.4f}"
        f"（方差 {result.recorded_variance:.4f} 与当量取大）"
    )
    lines.append(
        f"逐题抖动：升 {result.flips.get('up', 0)} / 降 {result.flips.get('down', 0)} / "
        f"不变 {result.flips.get('unchanged', 0)} ｜ "
        f"符号检验 p={result.sign_test_p:.2f}（{'<=0.05' if not result.sign_test_p > 0.05 else '>0.05'}，{significance}）"
    )
    return lines


def _attribution_label(result: GateResult) -> str:
    return "失败归因" if result.status == "FAIL_DEGRADED" else "变化归因"


def _attribution_kind(result: GateResult) -> str:
    return "失败" if result.status == "FAIL_DEGRADED" else "变化"


def _diff_section(result: GateResult | None) -> list[str]:
    lines = ["## 5. 与上一次 run 的 diff", ""]
    if result is None:
        lines.append("本次运行没有产生可比较的 diff（无对比基线，或对比输入不合法）。")
        return lines

    lines += [
        f"- 基线：`{result.baseline_run_id}`（mean={result.baseline_mean:.4f}）",
        f"- 候选：`{result.candidate_run_id}`（mean={result.candidate_mean:.4f}）",
        f"- 共同有效题：{result.common_cases}",
    ]
    if result.missing_in_candidate:
        lines.append(f"- 候选缺题：{', '.join(result.missing_in_candidate)}")
    if result.missing_in_baseline:
        lines.append(f"- 基线缺题：{', '.join(result.missing_in_baseline)}")
    label = _attribution_label(result)
    lines += [
        "",
        f"| case | base | cand | diff | {label} |",
        "|---|---|---|---|---|",
    ]
    for item in result.evidence:
        lines.append(
            f"| {_cell(item.case_id)} | {_score_text(item.baseline_score)} "
            f"| {_score_text(item.candidate_score)} | {_delta_text(item.delta)} "
            f"| {_cell(item.attribution or '—')} |"
        )
    return lines


def _conclusion_section(result: GateResult | None) -> list[str]:
    lines = ["## 6. 结论", ""]
    criterion = result.criterion if result is not None else CRITERION
    lines.append(f"> 判据原文：{criterion}")
    lines.append("")
    if result is None:
        lines.append("**未判定**：本次运行没有可用的对比基线（或对比输入不合法），不生成门禁结论。")
    else:
        lines.append(f"**{result.reason}**")
    return lines


def _failures_section(result: GateResult | None) -> list[str]:
    if result is None:
        return ["## 7. 失败 / 变化 case 清单（退化 / 报错 / 超时）", "", "无对比结果。"]
    label = _attribution_label(result)
    kind = _attribution_kind(result)
    lines = [f"## 7. {label} case 清单（退化 / 报错 / 超时）", ""]
    if not result.failures:
        lines.append(f"无{kind}、报错或超时的 case。")
        return lines

    shown = result.failures[:10]
    lines += [
        f"| case | base | cand | diff | {label} | 详情 |",
        "|---|---|---|---|---|---|",
    ]
    for item in shown:
        lines.append(
            f"| {_cell(item.case_id)} | {_score_text(item.baseline_score)} "
            f"| {_score_text(item.candidate_score)} | {_delta_text(item.delta)} "
            f"| {_cell(item.attribution)} | {_cell(item.detail)} |"
        )
    hidden = len(result.failures) - len(shown)
    if hidden:
        lines.append("")
        lines.append(f"另有 {hidden} 条{kind}未列出（报告最多列 10 条）。")
    return lines


def _report_warnings(run: Run, result: GateResult | None) -> list[str]:
    warnings: list[str] = []
    if run.meta.get("valid_for_quality") is False:
        warnings.append("本次为链路验证 run，环境未就绪，分数不可用于质量结论")
    if _is_partial(run.meta):
        warnings.append(
            f"非全量 run（n_cases={run.meta.get('n_cases')} / "
            f"dataset_size={run.meta.get('dataset_size')}），结论不可用于发布或写简历"
        )
    if result is None:
        return warnings
    if result.quality_warning:
        warnings.append(result.quality_warning)
    if result.code_version_changed:
        warnings.append(
            f"两次 run 代码版本不同（{result.baseline_git} vs {result.candidate_git}），"
            "分数差异不能归因于配置开关"
        )
    if result.partial_compare:
        warnings.append(
            f"仅比较共同题（compared_cases={result.compared_cases} / "
            f"skipped={result.skipped}），结论不可跨版本比较"
        )
    if result.dataset_mismatch:
        warnings.append(
            f"两次 run 数据集不同（{result.baseline_dataset_sha[:8]}… vs "
            f"{result.candidate_dataset_sha[:8]}…），不可直接比较"
        )
    if result.sample_warning:
        warnings.append(result.sample_warning)
    return warnings


def write_markdown(run_id: str, compare_result: GateResult | None) -> Path:
    """生成 `evals/results/<run_id>/report.md`，返回路径。

    Args:
        run_id: 候选 run id（报告主体）。
        compare_result: gate 结果；None 表示本次没有可比较基线。

    Raises:
        StoreError: run 不存在或读不了。
        ValueError: compare_result 与 run_id 不匹配。
    """
    run = store.load_run(run_id)
    if compare_result is not None and compare_result.candidate_run_id != run_id:
        raise GateInputError(
            f"compare_result 的 candidate={compare_result.candidate_run_id!r} "
            f"与报告 run_id={run_id!r} 不一致"
        )

    report_path = store.RESULTS_DIR / run_id / "report.md"
    lines = [
        f"# 评测报告 — {run_id}",
        "",
    ]
    for warning in _report_warnings(run, compare_result):
        lines += [f"> ⚠️ {warning}", ""]
    lines += [
        f"> 配置 {run.meta.get('config_id')} / 数据集 {run.meta.get('dataset')}；"
        "本报告由 `evals/report.py` 自动生成，结论句来自 `evals/gate.py`。",
        "",
    ]
    lines += _meta_section(run, report_path)
    lines += [""]
    lines += _matrix_section(run, compare_result)
    lines += [""]
    lines += _category_section(run)
    lines += [""]
    lines += _cost_section(run)
    lines += [""]
    lines += _diff_section(compare_result)
    lines += [""]
    lines += _conclusion_section(compare_result)
    lines += [""]
    lines += _failures_section(compare_result)
    lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
