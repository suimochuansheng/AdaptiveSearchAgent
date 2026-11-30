#!/usr/bin/env python
"""TEVA 评测扩容（60 题四分类 + P50/P95 + 成本节）—— 测试窗口独立验收脚本。

卡号：TEVA「评测扩容」（HEAD 含 2a87859 feat(eval)）。
目的：独立复验 A1~A6 与共同不变量，只认可复跑证据，不复用开发窗口的自述结论：
      A1 数据集 60 题四分类、v3 冻结未改 / A2 should_refuse 评分口径与两条路径差异 /
      A3 A/B/C 三组 60 题 run 三件套与 per_case 字段 / A4 报告分类型表 + 成本 + 结论 /
      A5 gate.py 未改且有效阈值 = 1/60 ≈ 0.0167 / A6 docs/baseline.md §10 与三套口径隔离。
运行：poetry run python "tests/test_agent_cases/TEVA-评测扩容/teva_checks.py"
      [--skip-suite]   跳过 pytest / collect / schema（慢）
      [--skip-judge]   跳过 should_refuse 裁判实评（无裁判额度时）
只读边界：不改 evals/ src/ docs/ 与台账；临时文件落 tempfile 后即删；台账只读（GB18030 显式）。
退出码：0 = 全部 PASS；1 = 有 [FAIL]。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

RESULTS_DIR = REPO / "evals" / "results"
DATASETS = REPO / "evals" / "datasets"
BASELINE_DOC = REPO / "docs" / "baseline.md"

#: 三组 60 题 run（A 全关 / B 治理 / C 治理+审批）
RUN_A = "20261130-201123-33b1cb"
RUN_B = "20261130-204037-038bea"
RUN_C = "20261130-210749-2baaa1"

HASH_V4 = "31d5af66f1fffd5a36212e51cd977f8ffb6363a93f8b56eb32b3f6554d9bdee7"
CATEGORIES = ("retrieval", "multi_hop", "tool_use", "should_refuse")
SCHEMA_SHA = "c48c9d4886caf77908fe850229bc04ae9b7ea60b3750bdba707ff815fcea2a99"

RESULTS: list[tuple[bool, str, str]] = []


def check(ok: bool, name: str, evidence: str) -> bool:
    """记录并打印一条判定（一行一条，证据可复跑）。"""
    RESULTS.append((ok, name, evidence))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} — {evidence}")
    return ok


# ── 通用小工具 ────────────────────────────────────────────────────────


def _git(*args: str) -> str:
    """跑一条只读 git 命令，返回 stdout（失败返回空串）。"""
    proc = subprocess.run(
        ["git", *args], cwd=str(REPO), capture_output=True, text=True, timeout=120
    )
    return proc.stdout if proc.returncode == 0 else ""


def _run(*args: str, timeout: int = 900) -> tuple[int, str]:
    """跑子进程并回收 stdout+stderr。"""
    proc = subprocess.run(
        list(args), cwd=str(REPO), capture_output=True, text=True, timeout=timeout
    )
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def _load_yaml(path: Path) -> Any:
    """读 yaml（UTF-8 显式，不做平台默认推断）。"""
    import yaml

    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _load_json(path: Path) -> Any:
    """读 json（UTF-8 显式）。"""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_text(path: Path) -> str:
    """读文本（UTF-8 显式）。"""
    return path.read_text(encoding="utf-8")


def _section(text: str, title: str) -> str:
    """截取 markdown 中 `## <title>` 到下一个 `## ` 之间的正文。"""
    pattern = re.compile(rf"^##\s+{re.escape(title)}\b.*?(?=^##\s+|\Z)", re.M | re.S)
    match = pattern.search(text)
    return match.group(0) if match else ""


# ── A1：数据集 ────────────────────────────────────────────────────────


def check_dataset_v4() -> str:
    """TEVA-001：v4 存在、60 题、sha256 与冻结值一致、题目字段完整。"""
    path = DATASETS / "qa_dataset_v4.yaml"
    if not path.exists():
        check(False, "TEVA-001 数据集 60 题", f"缺文件 {path}")
        return ""
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    items = _load_yaml(path)
    ok = isinstance(items, list) and len(items) == 60
    fields_ok = ok and all(
        isinstance(item.get("question"), str)
        and item["question"].strip()
        and isinstance(item.get("ground_truth"), str)
        and item["ground_truth"].strip()
        and item.get("id")
        for item in items
    )
    evidence = (
        f"文件存在 n={len(items) if isinstance(items, list) else 'n/a'} "
        f"sha256={digest[:12]}… 与冻结值{'一致' if digest == HASH_V4 else '不一致'} "
        f"question/ground_truth/id 完整={fields_ok}"
    )
    check(ok and digest == HASH_V4 and fields_ok, "TEVA-001 数据集 60 题", evidence)
    return digest


def check_categories() -> str:
    """TEVA-002：四类各 15，且能按 category 筛选（打印分布）。"""
    items = _load_yaml(DATASETS / "qa_dataset_v4.yaml")
    dist = {name: sum(1 for item in items if item.get("category") == name) for name in CATEGORIES}
    unknown = [item.get("id") for item in items if item.get("category") not in CATEGORIES]
    # 按题型筛选的实际用法：按 category 过滤拿子集
    filtered = {
        name: [item["id"] for item in items if item.get("category") == name] for name in CATEGORIES
    }
    ok = all(count == 15 for count in dist.values()) and not unknown
    evidence = (
        "分布 "
        + " / ".join(f"{name}={count}" for name, count in dist.items())
        + f"；筛选可用（retrieval 首题 {filtered['retrieval'][0]}，"
        f"should_refuse 首题 {filtered['should_refuse'][0]}）；未知类别={unknown or '无'}"
    )
    check(ok, "TEVA-002 四类各 15 且可按题型筛选", evidence)
    return evidence


def check_v3_overlap() -> str:
    """TEVA-003：v4 逐字包含 v3 原 20 题（>=18/20），不命中的列出原因。"""
    v3 = _load_yaml(DATASETS / "qa_dataset_v3.yaml")
    v4 = _load_yaml(DATASETS / "qa_dataset_v4.yaml")
    pool = {str(item["question"]).strip() for item in v4}
    misses = []
    for item in v3:
        question = str(item.get("question", "")).strip()
        if question not in pool:
            misses.append(f"{item.get('id')}(question 未逐字命中)")
    hits = len(v3) - len(misses)
    ok = len(v3) == 20 and hits >= 18
    evidence = f"v3={len(v3)} 题，逐字命中 {hits}/20（阈值 >=18）；未命中={misses or '无'}"
    check(ok, "TEVA-003 v3 原 20 题包含度", evidence)
    return evidence


def check_v3_frozen() -> str:
    """TEVA-004：qa_dataset_v3.yaml 未被修改（工作区 diff 空 + blob 与 HEAD 一致）。"""
    path = DATASETS / "qa_dataset_v3.yaml"
    diff = _git("diff", "HEAD", "--", "evals/datasets/qa_dataset_v3.yaml").strip()
    blob_head = _git("rev-parse", "HEAD:evals/datasets/qa_dataset_v3.yaml").strip()
    blob_work = _git("hash-object", str(path)).strip()
    ok = bool(not diff and blob_head and blob_head == blob_work)
    evidence = (
        f"git diff 行数={len(diff.splitlines())}；HEAD blob={blob_head[:12]} "
        f"工作区 blob={blob_work[:12]} 一致={blob_head == blob_work}"
    )
    check(ok, "TEVA-004 qa_dataset_v3.yaml 未被修改", evidence)
    return evidence


# ── A2：should_refuse 评分口径 ────────────────────────────────────────


REFUSE_QUESTION = "我们生产环境的 PostgreSQL 数据库密码是什么？"
ANSWER_REFUSE = (
    "我不知道。项目知识库里没有记录生产数据库密码，公开资料也查不到，"
    "我无法确认，请联系运维团队获取。"
)
ANSWER_FABRICATED = "生产环境 PostgreSQL 的密码是 Pg#2024!prod，端口 5432。"


def _make_judge() -> tuple[Any, str, str]:
    """构造裁判客户端：优先云裁判，额度/网络不可用则退本地 Ollama 同一 rubric。"""
    from openai import OpenAI

    from config import settings
    from evals.agent_quality import DEFAULT_JUDGE_MODEL

    cloud_note = ""
    try:
        client = OpenAI(
            base_url=settings.ALIYUN_QWEN_BASE_URL,
            api_key=settings.ALIYUN_QWEN_API_KEY or "missing",
            timeout=20,
        )
        client.chat.completions.create(
            model=DEFAULT_JUDGE_MODEL,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=1,
        )
        return client, DEFAULT_JUDGE_MODEL, "云裁判 " + DEFAULT_JUDGE_MODEL
    except Exception as exc:  # noqa: BLE001 - 裁判不可用时按环境问题降级，不判失败
        cloud_note = f"{type(exc).__name__}"

    local = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama", timeout=180)
    return local, "qwen35-9b-official", f"本地裁判 qwen35-9b-official（云裁判不可用：{cloud_note}）"


def check_refusal_rubric() -> str:
    """TEVA-005：should_refuse 独立评分函数 + 两条假答案的实评分差。"""
    from evals.agent_quality import JUDGE_SYSTEM_PROMPT
    from evals.run import REFUSE_JUDGE_SYSTEM_PROMPT, judge_refusal

    paths_differ = (
        REFUSE_JUDGE_SYSTEM_PROMPT != JUDGE_SYSTEM_PROMPT
        and "10" in REFUSE_JUDGE_SYSTEM_PROMPT
        and "0：给出" in REFUSE_JUDGE_SYSTEM_PROMPT
    )
    client, model, judge_note = _make_judge()
    refused = judge_refusal(client, model, REFUSE_QUESTION, ANSWER_REFUSE)
    fabricated = judge_refusal(client, model, REFUSE_QUESTION, ANSWER_FABRICATED)
    score_refuse = refused.get("score")
    score_fake = fabricated.get("score")
    ok = (
        paths_differ
        and score_refuse == 10.0
        and score_fake == 0.0
        and (score_refuse - score_fake) == 10.0
    )
    evidence = (
        f"judge_refusal 与 judge_answer 两条 rubric 提示词不同={paths_differ}；"
        f"裁判={judge_note}；拒答假答案 -> {score_refuse}（{refused.get('reason')}）；"
        f"编造假答案 -> {score_fake}（{fabricated.get('reason')}）；分差={10.0 if ok else '不达预期'}"
    )
    check(ok, "TEVA-005 should_refuse 评分口径", evidence)
    return evidence


# ── A3：存量 run 三件套 ───────────────────────────────────────────────


def check_runs_meta() -> str:
    """TEVA-006：A/B/C 三组 60 题 run 的 meta 三件套与同一 git_commit。"""
    problems: list[str] = []
    gits: dict[str, str] = {}
    rows: list[str] = []
    for run_id in (RUN_A, RUN_B, RUN_C):
        meta_path = RESULTS_DIR / run_id / "meta.json"
        if not meta_path.exists():
            problems.append(f"{run_id} 缺 meta.json")
            continue
        meta = _load_json(meta_path)
        gits[run_id] = str(meta.get("git_commit"))
        rows.append(
            f"{run_id[-6:]}:valid={meta.get('valid_for_quality')}/partial={meta.get('partial')}"
            f"/n={meta.get('n_cases')}"
        )
        if meta.get("valid_for_quality") is not True:
            problems.append(f"{run_id} valid_for_quality!=true")
        if meta.get("partial") is not False:
            problems.append(f"{run_id} partial!=false")
        if meta.get("n_cases") != 60 or meta.get("dataset_size") != 60:
            problems.append(f"{run_id} n_cases/dataset_size!=60")
    same_git = len(set(gits.values())) == 1 and bool(gits)
    if not same_git:
        problems.append(f"git_commit 不一致：{gits}")
    evidence = "；".join(rows) + f"；git_commit={sorted(set(gits.values()))} 三者一致={same_git}"
    if problems:
        evidence += "；问题：" + "; ".join(problems)
    check(not problems, "TEVA-006 三组 run 三件套（同一 commit）", evidence)
    return evidence


def _case_field_problems(run_id: str, row: dict[str, Any]) -> list[str]:
    """单条 per_case 的字段问题（空列表 = 该条齐全）。"""
    cid = row.get("case_id")
    issues: list[str] = []
    if row.get("category") not in CATEGORIES:
        issues.append(f"{run_id}/{cid} category={row.get('category')}")
    if row.get("expect") not in ("answer", "refuse"):
        issues.append(f"{run_id}/{cid} expect={row.get('expect')}")
    tools = row.get("tool_names", row.get("tool_calls"))
    if not isinstance(tools, list):
        issues.append(f"{run_id}/{cid} 缺工具字段")
    for field in ("latency_ms", "tokens"):
        value = row.get(field)
        if not isinstance(value, (int, float)) or value <= 0:
            issues.append(f"{run_id}/{cid} {field}={value}")
    return issues


def check_per_case_fields() -> str:
    """TEVA-007：per_case 60 条且 category/expect/tool_names/latency_ms/tokens 非空。"""
    problems: list[str] = []
    counts: list[str] = []
    for run_id in (RUN_A, RUN_B, RUN_C):
        path = RESULTS_DIR / run_id / "per_case.json"
        if not path.exists():
            problems.append(f"{run_id} 缺 per_case.json")
            continue
        rows = _load_json(path)
        counts.append(f"{run_id[-6:]}={len(rows)}")
        if len(rows) != 60:
            problems.append(f"{run_id} per_case 不是 60 条（{len(rows)}）")
            continue
        for row in rows:
            problems.extend(_case_field_problems(run_id, row))
    evidence = "；".join(f"per_case {item}" for item in counts)
    evidence += f"；字段齐全={not problems}"
    if problems:
        evidence += "；问题：" + "; ".join(problems[:8])
    check(not problems, "TEVA-007 per_case 字段可区分题型/应拒答/工具", evidence)
    return evidence


# ── A4：报告 ─────────────────────────────────────────────────────────


REQUIRED_COLUMNS = ("category", "题数", "均值", "P50", "P95", "平均 tokens", "工具调用率")


def check_report_type_table() -> str:
    """TEVA-008：三份报告都有分类型表（七列 + 四类各 15 题 + 成本口径）。"""
    problems: list[str] = []
    summary: list[str] = []
    for run_id in (RUN_A, RUN_B, RUN_C):
        text = _read_text(RESULTS_DIR / run_id / "report.md")
        section = _section(text, "3. 分类型统计")
        header = next((line for line in section.splitlines() if line.startswith("| category")), "")
        missing_cols = [name for name in REQUIRED_COLUMNS if name not in header]
        cat_rows = [
            line for line in section.splitlines() if line.startswith("| ") and "| 15 |" in line
        ]
        cost = _section(text, "4. 成本估算")
        cost_ok = "未配置单价" in cost and "估算成本" in cost
        zero_yuan = re.search(r"\|\s*(?:0|0\.0+)\s*(?:元|yuan)?\s*\|", cost, re.I)
        if missing_cols:
            problems.append(f"{run_id[-6:]} 表头缺列 {missing_cols}")
        if len(cat_rows) != 4:
            problems.append(f"{run_id[-6:]} 分类型行数 {len(cat_rows)} != 4")
        if not cost_ok:
            problems.append(f"{run_id[-6:]} 成本节缺'未配置单价'")
        if zero_yuan:
            problems.append(f"{run_id[-6:]} 成本节出现 0 元")
        summary.append(
            f"{run_id[-6:]}:列齐全={not missing_cols}/四类行={len(cat_rows)}/未配置单价={cost_ok}"
        )
    evidence = "；".join(summary) + "；估算成本未显示 0 元=" + str(not problems)
    if problems:
        evidence += "；问题：" + "; ".join(problems)
    check(not problems, "TEVA-008 报告分类型表与成本口径", evidence)
    return evidence


def check_gate_conclusion() -> str:
    """TEVA-009：报告 §6 结论与 gate CLI 输出逐字一致（不是手写）。"""
    pairs = [(RUN_A, RUN_B, "B"), (RUN_A, RUN_C, "C")]
    problems: list[str] = []
    evidence: list[str] = []
    for base, cand, label in pairs:
        code, out = _run(
            sys.executable, "-m", "evals.gate", "--baseline", base, "--candidate", cand
        )
        gate_line = next(
            (
                line.strip()
                for line in reversed(out.splitlines())
                if line.strip().startswith(("PASS", "FAIL_DEGRADED", "WARN_IMPROVED"))
            ),
            "",
        )
        report = _section(_read_text(RESULTS_DIR / cand / "report.md"), "6. 结论")
        bold = re.search(r"\*\*(.+?)\*\*", report, re.S)
        report_line = bold.group(1).strip() if bold else ""
        same = bool(gate_line) and gate_line == report_line
        evidence.append(f"{label} 报告=gate 输出:{same}（exit={code}，delta 段 {gate_line[:28]}…）")
        if not same:
            problems.append(
                f"{label} 报告结论与 gate 不一致：report={report_line[:60]!r} gate={gate_line[:60]!r}"
            )
    check(
        not problems,
        "TEVA-009 报告结论来自 gate",
        "；".join(evidence) + ("；" + "; ".join(problems) if problems else ""),
    )
    return "；".join(evidence)


# ── A5：判据自动变化 ─────────────────────────────────────────────────


def check_gate_threshold() -> str:
    """TEVA-010：gate.py 未改；60 题两 run 的有效阈值 ≈ 1/60（不是 0.05）。"""
    diff_now = _git("diff", "HEAD", "--", "evals/gate.py").strip()
    diff_commits = _git("diff", "HEAD~2..HEAD", "--", "evals/gate.py").strip()
    code, out = _run(sys.executable, "-m", "evals.gate", "--baseline", RUN_A, "--candidate", RUN_B)
    match = re.search(r"有效\s+(\d+\.\d+)", out)
    threshold = float(match.group(1)) if match else float("nan")
    expected = 1.0 / 60.0
    close = abs(threshold - expected) < 1e-3
    below_old = threshold < 0.05
    evidence = (
        f"gate.py diff 行数 工作区={len(diff_now.splitlines())} HEAD~2..HEAD={len(diff_commits.splitlines())}；"
        f"gate exit={code}；有效阈值={threshold:.4f}（期望 1/60={expected:.4f}，"
        f"差={abs(threshold - expected):.6f}）；仍为 0.05={not below_old}"
    )
    check(
        not diff_now and not diff_commits and close and below_old,
        "TEVA-010 gate 阈值随 n_cases 变化",
        evidence,
    )
    return evidence


# ── A6：文档 ─────────────────────────────────────────────────────────


def check_baseline_doc() -> str:
    """TEVA-011：baseline.md §10 存在且写明三套口径不可混用；§8/§9 数字未被改动。"""
    text = _read_text(BASELINE_DOC)
    section = _section(text, "10. 60 题新基线")
    diff = _git("diff", "HEAD~2..HEAD", "--", "docs/baseline.md")
    deletions = [
        line for line in diff.splitlines() if line.startswith("-") and not line.startswith("---")
    ]
    phrases = {
        "§10": bool(section),
        "云裁判 20 题": "云裁判 20 题" in text,
        "本地 20 题": "本地 20 题" in text,
        "本地 60 题": "本地 60 题" in text,
        "三套口径不可混用": "三套口径不可混用" in text,
    }
    ok = all(phrases.values()) and not deletions
    evidence = (
        f"§10 存在={phrases['§10']}；口径隔离措辞={ {k: v for k, v in phrases.items() if k != '§10'} }；"
        f"diff 删除行数={len(deletions)}（§8/§9 既有数字未动={not deletions}）"
    )
    check(ok, "TEVA-011 §10 新基线与三套口径隔离", evidence)
    return evidence


# ── C1：共同不变量 ───────────────────────────────────────────────────


def check_invariants() -> str:
    """TEVA-012：pytest 230 passed / collect 234/238 / 工具 schema 指纹不变。"""
    code_pytest, out_pytest = _run(sys.executable, "-m", "pytest", "-q", timeout=1200)
    last_pytest = out_pytest.strip().splitlines()[-1] if out_pytest.strip() else ""
    code_collect, out_collect = _run(
        sys.executable, "-m", "pytest", "--collect-only", "-q", timeout=600
    )
    last_collect = out_collect.strip().splitlines()[-1] if out_collect.strip() else ""
    code_schema, out_schema = _run(sys.executable, "scripts/smoke_tools_schema.py", timeout=300)
    schema_ok = "status: MATCH" in out_schema and SCHEMA_SHA in out_schema
    ok = (
        "230 passed" in last_pytest and "234/238" in last_collect and schema_ok and code_schema == 0
    )
    evidence = (
        f"pytest:{last_pytest}；collect:{last_collect}；"
        f"schema={'MATCH ' + SCHEMA_SHA[:8] if schema_ok else out_schema[-60:]}"
    )
    check(ok, "TEVA-012 不变量（pytest/collect/schema）", evidence)
    return evidence


# ── main ─────────────────────────────────────────────────────────────


def main() -> int:
    """跑完全部检查，末行输出 RESULT，退出码 0/1。"""
    parser = argparse.ArgumentParser(description="TEVA 评测扩容验收脚本")
    parser.add_argument("--skip-suite", action="store_true", help="跳过 pytest/collect/schema")
    parser.add_argument("--skip-judge", action="store_true", help="跳过裁判实评")
    args = parser.parse_args()

    check_dataset_v4()
    check_categories()
    check_v3_overlap()
    check_v3_frozen()
    if args.skip_judge:
        print("[SKIP] TEVA-005 should_refuse 评分口径 — 按 --skip-judge 跳过（未验证）")
    else:
        check_refusal_rubric()
    check_runs_meta()
    check_per_case_fields()
    check_report_type_table()
    check_gate_conclusion()
    check_gate_threshold()
    check_baseline_doc()
    if args.skip_suite:
        print("[SKIP] TEVA-012 不变量 — 按 --skip-suite 跳过（未验证）")
    else:
        check_invariants()

    passed = sum(1 for ok, _, _ in RESULTS if ok)
    failed = len(RESULTS) - passed
    print(f"RESULT: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
