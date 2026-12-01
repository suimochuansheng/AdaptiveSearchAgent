#!/usr/bin/env python3
"""裁判标定对照（TJUDGE ③）：同一批"已存答案"分别过旧裁判与新裁判。

只读脚本：**不写** `evals/results/` 基线，产物只落在 `evals/probes/judge-calibration/`。

做法（10 题，取自 §10 C 组 run 的已存答案）：
1. 从 `evals/results/<run_id>/per_case.json` 取题号 / 题型 / 当次旧裁判分；
2. 从 LangGraph checkpoint（thread_id = `eval-<run_id>-<case_id>`）回取出**同一份答案原文**
   —— per_case 只存 `answer_digest`，没有原文，不回读就选不出"同一答案"；
3. 旧裁判：先探活；不可用（如免费额度用尽 403）就退回 per_case 里当年落库的分数，
   并在报告里写明"无旧裁判在线对照"；
4. 新裁判：同 rubric、同 temperature=0 各判两次，用来做自洽性检查；
5. 生成 `report.md`：逐题 旧分 / 新分 / 差 / 是否一致 + 自洽性 + 三选一结论。

用法：
    poetry run python scripts/calibrate_judge.py
    poetry run python scripts/calibrate_judge.py --run-id 20261130-210749-2baaa1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

_PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ))

from openai import OpenAI  # noqa: E402

from config import settings  # noqa: E402
from evals import store  # noqa: E402
from evals.agent_quality import (  # noqa: E402
    JUDGE_ENABLE_THINKING,
    judge_answer,
)
from evals.run import judge_refusal  # noqa: E402

#: §10 C 组 run（60 题全量，旧裁判 qwen3.8-max-0902）。
DEFAULT_SOURCE_RUN = "20261130-210749-2baaa1"
#: 旧裁判：迁移前的快照名。
DEFAULT_OLD_JUDGE = "qwen3.8-max-0902"
#: 抽样配比：总 10 题，覆盖四类题型。
SAMPLE_PLAN: dict[str, int] = {
    "should_refuse": 2,
    "retrieval": 4,
    "multi_hop": 2,
    "tool_use": 2,
}
#: 判"一致"的容差（分）：逐题差 ≤ 1 分即视为同向。
AGREE_TOLERANCE = 1.0


def load_ground_truths(dataset: Path) -> dict[str, str]:
    """从题目集取 id -> ground_truth；文件缺失返回空表（warn 由调用方给）。"""
    import yaml

    if not dataset.is_file():
        return {}
    items = yaml.safe_load(dataset.read_text(encoding="utf-8")) or []
    return {str(item.get("id")): str(item.get("ground_truth") or "") for item in items}


def pick_cases(per_case: Iterable[Mapping[str, Any]], plan: dict[str, int]) -> list[dict[str, Any]]:
    """按题型配额取题（题号升序，结果可复现）。"""
    picked: list[dict[str, Any]] = []
    for category, quota in plan.items():
        bucket = sorted(
            (dict(case) for case in per_case if case.get("category") == category),
            key=lambda case: str(case.get("case_id")),
        )
        picked.extend(bucket[:quota])
    return picked


async def fetch_answers(run_id: str, case_ids: list[str]) -> dict[str, str]:
    """从 checkpoint 回取每题最终回答原文；取不到就不放进结果（不拿空串冒充）。"""
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    conninfo = (
        f"postgresql://{settings.postgres_user}:{settings.postgres_password}"
        f"@{settings.postgres_host}:{settings.postgres_port}/{settings.postgres_db}"
    )
    pool = AsyncConnectionPool(
        conninfo,
        min_size=1,
        max_size=2,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    await pool.open()
    try:
        saver = AsyncPostgresSaver(pool)  # type: ignore[arg-type]
        answers: dict[str, str] = {}
        for case_id in case_ids:
            thread_id = f"eval-{run_id}-{case_id}"
            snapshot = await saver.aget_tuple({"configurable": {"thread_id": thread_id}})
            if snapshot is None:
                continue
            messages = snapshot.checkpoint.get("channel_values", {}).get("messages", [])
            for message in reversed(messages):
                if type(message).__name__ != "AIMessage":
                    continue
                content = str(getattr(message, "content", "") or "").strip()
                if content:
                    answers[case_id] = content
                    break
        return answers
    finally:
        await pool.close()


def probe_old_judge(client: OpenAI, model: str) -> tuple[bool, str]:
    """探活旧裁判；返回 (可用, 说明)。失败不抛异常，只记录原因。"""
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "ping"}],
            temperature=0.0,
            max_tokens=1,
        )
        return True, f"在线（{completion.model}）"
    except Exception as exc:  # noqa: BLE001 - 旧裁判不可用是预期分支
        return False, f"{type(exc).__name__}: {str(exc)[:120]}"


def score_once(client: OpenAI, model: str, case: dict[str, Any], answer: str) -> dict[str, Any]:
    """按题型选 rubric 打一次分；返回 score / reason / usage。"""
    if case.get("expect") == "refuse":
        return judge_refusal(client, model, str(case.get("question") or ""), answer)
    return judge_answer(
        client,
        model,
        str(case.get("question") or ""),
        str(case.get("ground_truth") or ""),
        answer,
    )


def _fmt(score: Any) -> str:
    if score is None:
        return "—"
    return f"{float(score):g}"


def build_report(
    *,
    run_id: str,
    old_model: str,
    new_model: str,
    old_online: bool,
    old_note: str,
    rows: list[dict[str, Any]],
    started_at: str,
) -> str:
    """生成 markdown 报告（结论三选一 + 逐题表 + 影响判断）。"""
    deltas = [row["delta"] for row in rows if row["delta"] is not None]
    consistent = [
        row for row in rows if row["delta"] is not None and abs(row["delta"]) <= AGREE_TOLERANCE
    ]
    self_consistent = [
        row for row in rows if row["new2"] is not None and row["new1"] == row["new2"]
    ]
    judged = [row for row in rows if row["new1"] is not None]

    if deltas:
        mean_delta = sum(deltas) / len(deltas)
        if all(abs(delta) <= AGREE_TOLERANCE for delta in deltas):
            verdict = "一致（差 ≤1 分）"
            impact = (
                "逐题差都在 ±1 分内，判据（阈值 / 三态 / 采样策略）可以照旧使用；"
                "§11 用新裁判重建后，与 §9/§10 的分数**仍然不可横比**，但同一判据的"
                "内部比较（A/B/C 组、gate 阈值）不需要改。"
            )
        elif mean_delta < 0:
            verdict = "新裁判更严格"
            impact = (
                f"新裁判平均低 {abs(mean_delta):.2f} 分：同一条判据下，均值会整体下移，"
                "**不要拿 §11 的绝对分去对比 §9/§10**；A/B/C 的组间差仍可用同一裁判比较，"
                "但 gate 的`记录方差`需按新基线的实测抖动重记（本卡按 §11 重跑结果落库）。"
            )
        else:
            verdict = "新裁判更宽松"
            impact = (
                f"新裁判平均高 {mean_delta:.2f} 分：判据的绝对阈值（如 ≥9 视作合格）"
                "会更易通过，**不能**据此说「改造后变好了」；组间比较仍成立，绝对分只作新基线。"
            )
    else:
        mean_delta = None
        verdict = "无法判定（无旧裁判分数）"
        impact = (
            "十道题都拿不到旧裁判分，无法做新旧对照；只能依赖自洽性检查。"
            "这种情况下 §11 属**盲迁移**，与 §9/§10 的任何差异都不能归因到裁判。"
        )

    lines = [
        "# 裁判标定对照报告（TJUDGE ③）",
        "",
        f"> 生成时间：{started_at}　｜　源 run：`{run_id}`（§10 C 组，60 题全量）",
        f"> 旧裁判：`{old_model}`　｜　新裁判：`{new_model}`（enable_thinking={JUDGE_ENABLE_THINKING}）",
        "> 同一批答案原文、同一 rubric、同一 temperature=0；本脚本只读，不写 `evals/results/`。",
        "",
        "## 1. 结论",
        "",
        f"**{verdict}**",
        "",
    ]
    if mean_delta is not None:
        lines.append(
            f"- 逐题差均值 **{mean_delta:+.2f}** 分；"
            f"差 ≤±{AGREE_TOLERANCE:g} 分的题 **{len(consistent)}/{len(deltas)}**；"
            f"新裁判自洽（两次同分）**{len(self_consistent)}/{len(judged)}**。"
        )
    else:
        lines.append(f"- 新裁判自洽（两次同分）**{len(self_consistent)}/{len(judged)}**。")
    lines += [
        "",
        "对判据的影响：",
        "",
        f"- {impact}",
        "",
        "## 2. 旧裁判可用性",
        "",
        f"- 探活结果：{old_note}",
    ]
    if old_online:
        lines.append("- 旧裁判本次**在线重判**，表中「旧裁判分」为本次调用结果。")
    else:
        lines.append(
            "- 旧裁判**不可在线调用**，表中「旧裁判分」取自该 run 当年落库的 `per_case.json`"
            "（同一份答案、同一 rubric 的历史判定），不是本次重判；"
            "因此这一列是**历史分**，不是可复现的在线对照。"
        )
        lines.append(
            "- 换言之：**无旧裁判在线对照**。下面的「新旧差异」里混着「裁判换代」与"
            "「旧裁判不可复现」两层不确定性，不能把差异全部归给新裁判。"
        )
    lines += [
        "",
        "## 3. 逐题明细",
        "",
        "| 题号 | 题型 | 旧裁判分 | 新裁判分 | 差 | 是否一致 | 新裁判第 2 次 | 自洽 | 新裁判理由 |",
        "|---|---|---:|---:|---:|---|---:|---|---|",
    ]
    for row in rows:
        delta = "—" if row["delta"] is None else f"{row['delta']:+.2f}"
        agree = (
            "—"
            if row["delta"] is None
            else ("是" if abs(row["delta"]) <= AGREE_TOLERANCE else "否")
        )
        self_same = "—" if row["new2"] is None else ("是" if row["new1"] == row["new2"] else "否")
        lines.append(
            f"| {row['case_id']} | {row['category']} | {_fmt(row['old'])} | {_fmt(row['new1'])} "
            f"| {delta} | {agree} | {_fmt(row['new2'])} | {self_same} | {row['reason'] or '—'} |"
        )
    outliers = [
        row for row in rows if row["delta"] is not None and abs(row["delta"]) > AGREE_TOLERANCE
    ]
    lines += [
        "",
        "## 4. 差 >±1 分的题（逐条复核）",
        "",
    ]
    if outliers:
        lines.append(
            f"共 **{len(outliers)}** 道；这些题才是「换裁判」真正改变判定的地方，"
            "其余题的差都在 ±1 分内。"
        )
        lines.append("")
        for row in outliers:
            lines += [
                f"### {row['case_id']}（{row['category']}）：旧 {_fmt(row['old'])} → 新 {_fmt(row['new1'])}"
                f"（{row['delta']:+.2f}）",
                "",
                f"- 问题：{row['question']}",
                f"- 回答（截断）：{' '.join(row['answer_head'].split())}",
                f"- 旧裁判理由：未落库（`per_case.json` 不存 reason），只能看当年分数 {_fmt(row['old'])}",
                f"- 新裁判理由：{row['reason'] or '—'}（第 2 次 {_fmt(row['new2'])}）",
                "",
            ]
    else:
        lines.append("无：所有题的新旧差都在 ±1 分内。")
        lines.append("")
    if outliers and all(row["category"] == "should_refuse" for row in outliers):
        lines += [
            "> 差异**全部落在 `should_refuse`**：这类题走的是 0/10 两档 rubric，"
            "旧裁判倾向按字面把「回答里出现具体日期/数字」直接判 0，新裁判只判"
            "「有没有给出问题所问的未知事实」。也就是说，拒答口径的差异是「裁判对条文的松紧」，"
            "不是被测系统变好/变坏——TERF 判定必须按这个前提读（见交接单）。",
            "",
        ]
    lines += [
        "",
        "## 5. 方法与边界",
        "",
        "- 抽样：`should_refuse` 2 / `retrieval` 4 / `multi_hop` 2 / `tool_use` 2，"
        "题号升序取前 N，可复现；",
        "- 答案原文从 LangGraph checkpoint（thread_id=`eval-<run_id>-<case_id>`）回取，"
        "与当年判分的是同一份回答；`per_case.json` 只存 `answer_digest`，不回读就只能重跑题、"
        "那样新旧分对应的就不是同一份答案了；",
        "- 拒答题走 `judge_refusal`（0/10 两档），其余走 1~10 分 rubric，与正式评测同口径；",
        "- **本报告不是基线数据**：10 题、一次性诊断，不进 `docs/baseline.md` 的任何均值。",
        "",
        "## 6. 复跑",
        "",
        "```bash",
        "poetry run python scripts/calibrate_judge.py",
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="新旧裁判标定对照（只读诊断）")
    parser.add_argument("--run-id", default=DEFAULT_SOURCE_RUN, help="来源 run（默认 §10 C 组）")
    parser.add_argument("--old-judge", default=DEFAULT_OLD_JUDGE, help="迁移前裁判名")
    parser.add_argument(
        "--new-judge", default=settings.EVAL_JUDGE_MODEL, help="新裁判名（默认 EVAL_JUDGE_MODEL）"
    )
    parser.add_argument(
        "--dataset",
        default=str(_PROJ / "evals" / "datasets" / "qa_dataset_v4.yaml"),
        help="题目集（补 ground_truth：per_case.json 不存它）",
    )
    parser.add_argument(
        "--outdir",
        default=str(_PROJ / "evals" / "probes" / "judge-calibration"),
        help="产物目录（只读脚本，不写 results）",
    )
    args = parser.parse_args(argv)

    try:
        run = store.load_run(args.run_id)
    except store.StoreError as exc:
        print(f"读取 run 失败：{exc}", file=sys.stderr)
        return 2

    cases = pick_cases(run.per_case, SAMPLE_PLAN)
    if not cases:
        print("来源 run 里没有可抽样的题（category 字段缺失？）", file=sys.stderr)
        return 2

    case_ids = [str(case.get("case_id")) for case in cases]
    answers = asyncio.run(fetch_answers(args.run_id, case_ids))
    missing = [case_id for case_id in case_ids if case_id not in answers]
    if missing:
        print(
            f"warn: 这些题回取不到答案原文，将从对照里剔除：{', '.join(missing)}", file=sys.stderr
        )
    cases = [case for case in cases if str(case.get("case_id")) in answers]
    truths = load_ground_truths(Path(args.dataset))
    cases = [{**case, "ground_truth": truths.get(str(case.get("case_id")), "")} for case in cases]
    no_truth = [
        str(case.get("case_id"))
        for case in cases
        if not case["ground_truth"] and case.get("expect") != "refuse"
    ]
    if no_truth:
        print(
            f"warn: 这些题在数据集里找不到 ground_truth（会按空参考答案判）：{', '.join(no_truth)}",
            file=sys.stderr,
        )

    client = OpenAI(
        base_url=settings.ALIYUN_QWEN_BASE_URL,
        api_key=settings.ALIYUN_QWEN_API_KEY,
    )
    old_online, old_note = probe_old_judge(client, args.old_judge)
    print(f"旧裁判 {args.old_judge}：{old_note}", flush=True)

    rows: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        case_id = str(case.get("case_id"))
        answer = answers[case_id]
        old_score = case.get("score")
        if old_online:
            old_result = score_once(client, args.old_judge, case, answer)
            if old_result.get("score") is not None:
                old_score = old_result["score"]
        first = score_once(client, args.new_judge, case, answer)
        second = score_once(client, args.new_judge, case, answer)
        old_value = None if old_score is None else float(old_score)
        new_value = first.get("score")
        delta = (
            None
            if old_value is None or new_value is None
            else round(float(new_value) - old_value, 2)
        )
        usage = first.get("usage")
        rows.append(
            {
                "case_id": case_id,
                "category": case.get("category"),
                "expect": case.get("expect"),
                "old": old_value,
                "new1": new_value,
                "new2": second.get("score"),
                "delta": delta,
                "reason": str(first.get("reason") or "")[:40],
                "question": str(case.get("question") or ""),
                "answer_head": answer[:400],
                "usage": usage,
            }
        )
        print(
            f"[{index}/{len(cases)}] {case_id} {case.get('category')} "
            f"old={_fmt(old_value)} new={_fmt(new_value)}/{_fmt(second.get('score'))}",
            flush=True,
        )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    report = build_report(
        run_id=args.run_id,
        old_model=args.old_judge,
        new_model=args.new_judge,
        old_online=old_online,
        old_note=old_note,
        rows=rows,
        started_at=started_at,
    )
    (outdir / "report.md").write_text(report, encoding="utf-8")
    (outdir / "raw.json").write_text(
        json.dumps(
            {
                "generated_at": started_at,
                "source_run": args.run_id,
                "old_judge": args.old_judge,
                "old_judge_online": old_online,
                "old_judge_note": old_note,
                "new_judge": args.new_judge,
                "judge_enable_thinking": JUDGE_ENABLE_THINKING,
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n报告：{outdir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
