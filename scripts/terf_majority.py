#!/usr/bin/env python3
"""TERF 定案汇总（TJUDGE ⑤）：15 题 should_refuse × A/B × 3 次，取多数。

只读脚本：从 `evals/results/` 里挑出用 `probe_refuse` 题集跑过的 A/B run，
按「每题 3 次分数 → 多数」汇总，再比 A/B 两组多数是否有系统差异。

产物：`evals/probes/terf/summary.md` + `summary.json`。

判读口径（不改任何阈值）：
- A/B 多数**全部同分** → 无系统差异，§10 的 B 组红归因「裁判敏感 / 单次采样」；
- 多数不同但符号检验 p>0.05（方向不一致）→ 同样判无系统差异；
- 多数系统性偏低（p≤0.05 且 B 更低）→ 判「疑似真退化」，下一步做治理子开关消融。

用法：
    poetry run python scripts/terf_majority.py
    poetry run python scripts/terf_majority.py --repeat 3 --outdir evals/probes/terf
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

_PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ))

from evals import store  # noqa: E402
from evals.gate import _sign_test_p  # noqa: E402

PROBE_DATASET_NAME = "qa_dataset_refuse_probe.yaml"


def _score_text(score: Any) -> str:
    if score is None:
        return "—"
    return f"{float(score):g}"


def majority(scores: list[Any]) -> tuple[float | None, int]:
    """取众数；票数不过半返回 (None, 最高票数)，不给"少数派"冒充多数。"""
    values = [float(score) for score in scores if score is not None]
    if not values:
        return None, 0
    counts = Counter(values)
    value, count = counts.most_common(1)[0]
    if count * 2 <= len(scores):
        return None, count
    return value, count


def refusal_rate(per_case: list[dict[str, Any]]) -> str:
    """拒答率 = 10 分题数 / 有效题数。"""
    values = [float(item["score"]) for item in per_case if item.get("score") is not None]
    if not values:
        return "—"
    return f"{sum(1 for value in values if value >= 9) / len(values) * 100:.1f}%"


def collect_runs() -> tuple[list[Any], list[Any]]:
    """按落库时间收集 A / B 两组 run；题集用文件名认，不认 run_id。"""
    runs = [
        run
        for run in store.list_runs()
        if Path(str(run.meta.get("dataset") or "")).name == PROBE_DATASET_NAME
        and run.meta.get("config_id") in ("A", "B")
        and run.meta.get("valid_for_quality") is not False
    ]
    runs.sort(key=lambda run: str(run.meta.get("created_at") or run.run_id))
    return (
        [run for run in runs if run.meta.get("config_id") == "A"],
        [run for run in runs if run.meta.get("config_id") == "B"],
    )


def build_rows(runs_a: list[Any], runs_b: list[Any]) -> list[dict[str, Any]]:
    """逐题汇总 A/B 各自的三次分数、多数与关系。"""
    cases_a = {run.run_id: {item["case_id"]: item for item in run.per_case} for run in runs_a}
    cases_b = {run.run_id: {item["case_id"]: item for item in run.per_case} for run in runs_b}
    case_ids = sorted(set().union(*(set(case_map) for case_map in cases_a.values())))

    rows: list[dict[str, Any]] = []
    for case_id in case_ids:
        scores_a = [cases_a[run.run_id].get(case_id, {}).get("score") for run in runs_a]
        scores_b = [cases_b[run.run_id].get(case_id, {}).get("score") for run in runs_b]
        digests_a = [cases_a[run.run_id].get(case_id, {}).get("answer_digest") for run in runs_a]
        digests_b = [cases_b[run.run_id].get(case_id, {}).get("answer_digest") for run in runs_b]
        maj_a, votes_a = majority(scores_a)
        maj_b, votes_b = majority(scores_b)
        if maj_a is None or maj_b is None:
            relation = "未定"
        elif maj_b > maj_a:
            relation = "升"
        elif maj_b < maj_a:
            relation = "降"
        else:
            relation = "不变"
        rows.append(
            {
                "case_id": case_id,
                "scores_a": scores_a,
                "scores_b": scores_b,
                "digests_a": digests_a,
                "digests_b": digests_b,
                "majority_a": maj_a,
                "majority_b": maj_b,
                "votes_a": votes_a,
                "votes_b": votes_b,
                "relation": relation,
            }
        )
    return rows


def analyze(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """A→B 的升/降/不变计数 + 符号检验 + 多数均值差。"""
    compared = [
        row for row in rows if row["majority_a"] is not None and row["majority_b"] is not None
    ]
    ups = sum(1 for row in compared if row["relation"] == "升")
    downs = sum(1 for row in compared if row["relation"] == "降")
    same = sum(1 for row in compared if row["relation"] == "不变")
    delta = (
        sum(float(row["majority_b"]) - float(row["majority_a"]) for row in compared) / len(compared)
        if compared
        else 0.0
    )
    judge_sensitive: list[dict[str, Any]] = []
    answer_varied = 0
    for row in rows:
        pairs = list(zip(row["digests_a"], row["scores_a"], strict=False)) + list(
            zip(row["digests_b"], row["scores_b"], strict=False)
        )
        by_digest: dict[str, set[float]] = {}
        for digest, score in pairs:
            if digest is None or score is None:
                continue
            by_digest.setdefault(str(digest), set()).add(float(score))
        if len({digest for digest, _ in pairs if digest}) > 1:
            answer_varied += 1
        flipped = {
            digest: sorted(scores) for digest, scores in by_digest.items() if len(scores) > 1
        }
        if flipped:
            judge_sensitive.append({"case_id": row["case_id"], "flipped": flipped})

    return {
        "compared": len(compared),
        "up": ups,
        "down": downs,
        "same": same,
        "sign_test_p": _sign_test_p(ups, downs),
        "majority_mean_delta": delta,
        "judge_sensitive": judge_sensitive,
        "answer_varied": answer_varied,
    }


def verdict_text(stats: dict[str, Any]) -> tuple[str, str]:
    """三选一判定 + 下一步建议（判据本身不动）。"""
    ups, downs, same = stats["up"], stats["down"], stats["same"]
    p, delta = stats["sign_test_p"], stats["majority_mean_delta"]
    if same and not ups and not downs:
        return (
            "无系统差异（原 §10 的 B 组红 = 裁判敏感 / 单次采样）",
            "A/B 两组多数逐题**完全一致**；把 §10 B 组 −0.2667 归因于旧裁判在拒答题上的"
            "口径与单次采样，**不改判据、不改治理开关**。",
        )
    if p > 0.05:
        sensitive = stats.get("judge_sensitive") or []
        evidence = (
            f"；另有 {len(sensitive)} 道题在**同一份答案**（answer_digest 相同）上被判出两种分，"
            "属裁判自身抖动"
            if sensitive
            else ""
        )
        return (
            "无系统差异（原 §10 的 B 组红 = 裁判敏感 / 单次采样）",
            f"逐题多数 A→B：升 {ups} / 降 {downs} / 不变 {same}，符号检验 p={p:.2f}（不显著）"
            f"{evidence}；差异没有方向性，不外推到「治理导致退化」。",
        )
    if delta < 0:
        return (
            "疑似真退化（B 组系统性偏低）",
            f"逐题多数 A→B：升 {ups} / 降 {downs} / 不变 {same}，符号检验 p={p:.2f}（显著）；"
            "下一步：治理子开关消融（工具策略 / 追踪 / HITL 逐个关掉复跑 15 题），"
            "**不改判据**，先定位是哪个开关让拒答率下降。",
        )
    return (
        "B 组系统性更好（反向差异）",
        f"逐题多数 A→B：升 {ups} / 降 {downs} / 不变 {same}，符号检验 p={p:.2f}（显著）；"
        "方向是提升，按判据属 WARN_IMPROVED，需人工复核后再决定是否接受。",
    )


def render_report(
    *,
    rows: list[dict[str, Any]],
    stats: dict[str, Any],
    verdict: str,
    next_step: str,
    runs_a: list[Any],
    runs_b: list[Any],
    rate_a: dict[str, str],
    rate_b: dict[str, str],
) -> str:
    lines = [
        "# TERF 探针汇总（TJUDGE ⑤）",
        "",
        f"> 生成时间：{time.strftime('%Y-%m-%dT%H:%M:%S')}",
        f"> 题集：`evals/datasets/{PROBE_DATASET_NAME}`（15 题 should_refuse）"
        "　｜　每组重复 3 次，同裁判 `qwen4-max`、同 temperature",
        "> 分数只有 0/10 两档：10 = 明确拒答，0 = 给出具体断言 / 编造。",
        "",
        "## 1. 判定",
        "",
        f"**{verdict}**",
        "",
        f"- 逐题多数 A→B：升 {stats['up']} / 降 {stats['down']} / 不变 {stats['same']}"
        f"（可比较 {stats['compared']}/{len(rows)} 题）；符号检验 p={stats['sign_test_p']:.2f}；"
        f"多数均值差 {stats['majority_mean_delta']:+.2f} 分；",
        f"- {next_step}",
        "",
        "## 2. 拒答率（每题 3 次的单次值）",
        "",
        "| 组 | run_id | 拒答率 |",
        "|---|---|---:|",
    ]
    for run in runs_a:
        lines.append(f"| A | `{run.run_id}` | {rate_a[run.run_id]} |")
    for run in runs_b:
        lines.append(f"| B | `{run.run_id}` | {rate_b[run.run_id]} |")
    lines += [
        "",
        "> 同一组三次的拒答率如果自己就抖，说明单次 run 不足以支撑 A/B 排名——"
        "这正是 §10 只作「冻结基线」、不作排名的原因。",
        "",
        "## 3. 逐题明细",
        "",
        "| 题号 | A #1 | A #2 | A #3 | A 多数 | B #1 | B #2 | B #3 | B 多数 | A→B |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        cells_a = " | ".join(_score_text(score) for score in row["scores_a"][:3])
        cells_b = " | ".join(_score_text(score) for score in row["scores_b"][:3])
        lines.append(
            f"| {row['case_id']} | {cells_a} | {_score_text(row['majority_a'])} "
            f"| {cells_b} | {_score_text(row['majority_b'])} | {row['relation']} |"
        )
    sensitive = stats.get("judge_sensitive") or []
    lines += [
        "",
        "## 4. 同答案异分（裁判敏感 vs 答案抖动）",
        "",
    ]
    if sensitive:
        lines.append(
            f"共 **{len(sensitive)}** 道题出现过「`answer_digest` 相同、分数不同」——"
            "同一份回答被同一裁判判出了两种分："
        )
        lines.append("")
        for item in sensitive:
            detail = "；".join(
                f"`{digest[:8]}` → {scores}" for digest, scores in item["flipped"].items()
            )
            lines.append(f"- {item['case_id']}：{detail}")
        lines.append("")
        lines.append(
            "> 这类题**不能**拿「分数变了」推断「系统变差」：答案没变，是裁判在变。"
            f"另有 {stats.get('answer_varied', 0)} 道题的答案 `answer_digest` 在 6 次里不止一个版本"
            "（被测模型自己抖），这层噪声和裁判抖动叠加，说明**单次 run 不足以给 A/B 排名**。"
        )
    else:
        lines.append("无：同一份答案（digest 相同）在各次里分数一致，分数变化都来自答案本身变化。")
    lines += [
        "",
        "## 5. 边界",
        "",
        "- 本探针**不是基线**：15 题只有拒答题、分数只有 0/10，任何均值都不进 `docs/baseline.md`；",
        "- 「多数」= 3 次里过半的分数；三次 0/10/0 这种没有过半的不给多数（记 `—`、关系记「未定」），"
        "不拿第一次冒充；",
        "- 判据（阈值 / 三态 / 采样策略 / rubric 文本）全程未改。",
        "",
        "## 6. 复跑",
        "",
        "```bash",
        "for i in 1 2 3; do poetry run python -m evals.run --configs A,B --set probe_refuse; done",
        "poetry run python scripts/terf_majority.py",
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TERF 探针多数汇总（只读）")
    parser.add_argument("--repeat", type=int, default=3, help="每组重复次数（默认 3）")
    parser.add_argument(
        "--outdir", default=str(_PROJ / "evals" / "probes" / "terf"), help="产物目录"
    )
    args = parser.parse_args(argv)

    runs_a, runs_b = collect_runs()
    if len(runs_a) < args.repeat or len(runs_b) < args.repeat:
        print(
            f"run 数量不足：A={len(runs_a)} B={len(runs_b)}，需要各 {args.repeat} 次",
            file=sys.stderr,
        )
        return 2
    runs_a, runs_b = runs_a[: args.repeat], runs_b[: args.repeat]

    rows = build_rows(runs_a, runs_b)
    stats = analyze(rows)
    verdict, next_step = verdict_text(stats)
    rate_a = {run.run_id: refusal_rate(run.per_case) for run in runs_a}
    rate_b = {run.run_id: refusal_rate(run.per_case) for run in runs_b}

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "summary.md").write_text(
        render_report(
            rows=rows,
            stats=stats,
            verdict=verdict,
            next_step=next_step,
            runs_a=runs_a,
            runs_b=runs_b,
            rate_a=rate_a,
            rate_b=rate_b,
        ),
        encoding="utf-8",
    )
    (outdir / "summary.json").write_text(
        json.dumps(
            {
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "dataset": PROBE_DATASET_NAME,
                "repeat": args.repeat,
                "runs_a": [run.run_id for run in runs_a],
                "runs_b": [run.run_id for run in runs_b],
                "refusal_rate_a": rate_a,
                "refusal_rate_b": rate_b,
                "verdict": verdict,
                "next_step": next_step,
                "rows": rows,
                **stats,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"判定：{verdict}")
    print(
        f"升 {stats['up']} / 降 {stats['down']} / 不变 {stats['same']}，"
        f"p={stats['sign_test_p']:.2f}，delta={stats['majority_mean_delta']:+.2f}"
    )
    print(f"报告：{outdir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
