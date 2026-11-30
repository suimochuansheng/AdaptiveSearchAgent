#!/usr/bin/env python
"""TMDL 模型接入层（failover + 计费）—— 测试窗口独立验收脚本。

卡号：TMDL「模型 failover + 计费」（HEAD 含 70fe664 feat(model)）。
目的：独立复验 B0~B5 与共同不变量，证据只认本脚本自己起服务、自己发真实对话：
      B0 单一构造点 / B1 默认关闭零影响 / B2 坏主好备真实降级 / B3 双坏明确报错且不泄 Key /
      B4 计费两种口径（未配置 = 不增长 + warning 一次；配置 = tokens x 单价）/ B5 契约与文档。
运行：poetry run python "tests/test_agent_cases/TMDL-模型failover/tmdl_checks.py"
      [--skip-live]   跳过真实对话（离线；B1/B2/B3/B4 标未验证）
      [--skip-suite]  跳过 pytest / collect / lint-imports / schema
只读边界：不改 src/ agent/ api_main.py config.py docs/ 与台账；临时日志写系统临时目录；
          临时后端用固定端口 8211~8215（B2 按卡面用 8211），结束 terminate 并复查端口释放。
退出码：0 = 全部 PASS；1 = 有 [FAIL]。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

if TYPE_CHECKING:
    from collections.abc import Iterator

import httpx  # noqa: E402

CONTRACTS = REPO / "docs" / "contracts"
ARCH_DOC = REPO / "docs" / "architecture.md"
SCHEMA_BASELINE = "c48c9d4886caf77908fe850229bc04ae9b7ea60b3750bdba707ff815fcea2a99"
TOOL_NAMES = {"search_knowledge", "search_tavily", "calculator", "deep_research", "read_offload"}
SPAN_ATTRS = ["tool", "tokens_in", "tokens_out", "cost", "error_kind", "approval_id"]
TURN_ATTRS = ["tools", "span_count"]
FALLBACK_REASONS = {"timeout", "server_error", "empty"}
PRICE_IN, PRICE_OUT = 1.0, 2.0

PORT_B1, PORT_B2, PORT_B3, PORT_B4A, PORT_B4B = 8215, 8211, 8212, 8213, 8214

#: 父进程可能残留的覆盖项，起临时后端前先清掉，避免"继承"出别的开关状态
_CLEAR_ENV = (
    "OLLAMA_BASE_URL",
    "DEEPSEEK_API_BASE",
    "MODEL_FALLBACK_ENABLED",
    "MODEL_PRIMARY_PROVIDER",
    "MODEL_FALLBACK_PROVIDER",
    "MODEL_CALL_TIMEOUT_SECONDS",
    "MODEL_PRICE_INPUT_PER_MTOK",
    "MODEL_PRICE_OUTPUT_PER_MTOK",
    "ENABLE_TOOL_POLICY",
    "ENABLE_HITL",
    "ENABLE_TRACE",
)

RESULTS: list[tuple[bool, str, str]] = []


def check(ok: bool, name: str, evidence: str) -> bool:
    """记录并打印一条判定（一行一条，证据可复跑）。"""
    RESULTS.append((ok, name, evidence))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} — {evidence}")
    return ok


def _skip(name: str, why: str) -> None:
    """按开关跳过一项，显式标未验证。"""
    print(f"[SKIP] {name} — {why}（未验证）")


# ── 通用小工具 ────────────────────────────────────────────────────────


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _run(*args: str, timeout: int = 900) -> tuple[int, str]:
    proc = subprocess.run(
        list(args), cwd=str(REPO), capture_output=True, text=True, timeout=timeout
    )
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def _git(*args: str) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=str(REPO), capture_output=True, text=True, timeout=120
    )
    return proc.stdout if proc.returncode == 0 else ""


def _port_free(port: int) -> bool:
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) != 0


def _metrics(port: int) -> str:
    return httpx.get(f"http://127.0.0.1:{port}/metrics", timeout=30).text


def _samples(text: str, family: str) -> list[str]:
    return [
        line for line in text.splitlines() if line.startswith(family) and not line.startswith("#")
    ]


def _counter(text: str, family: str, **labels: str) -> float:
    """取带标签 counter 的值；没有样本返回 0.0。"""
    for line in _samples(text, family):
        body, _, value = line.rpartition(" ")
        if all(f'{key}="{val}"' in body for key, val in labels.items()):
            try:
                return float(value)
            except ValueError:
                continue
    return 0.0


def _unlabeled(text: str, family: str) -> float:
    for line in _samples(text, family):
        try:
            return float(line.rsplit(" ", 1)[1])
        except (IndexError, ValueError):
            continue
    return 0.0


def _conversation(port: int, message: str, timeout: float = 300) -> list[dict[str, Any]]:
    """POST /chat/conversation，收集 SSE 事件。"""
    events: list[dict[str, Any]] = []
    url = f"http://127.0.0.1:{port}/chat/conversation"
    body = {"thread_id": f"tmdl-acc-{uuid.uuid4().hex[:12]}", "message": message}
    with httpx.stream("POST", url, json=body, timeout=timeout) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            try:
                events.append(json.loads(line[len("data: ") :]))
            except json.JSONDecodeError:
                continue
    return events


def _final_text(events: list[dict[str, Any]]) -> str:
    for event in reversed(events):
        if event.get("type") == "final":
            return str(event.get("content") or "")
    return ""


@contextmanager
def _server(port: int, extra_env: dict[str, str]) -> Iterator[tuple[int, Path]]:
    """起临时后端（固定端口），退出时 terminate + kill 兜底。"""
    if not _port_free(port):
        raise RuntimeError(f"端口 {port} 已被占用，拒绝起临时后端")
    env = os.environ.copy()
    for key in _CLEAR_ENV:
        env.pop(key, None)
    env.update(extra_env)
    log_path = Path(tempfile.gettempdir()) / f"tmdl_accept_{port}.log"
    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api_main:app", "--port", str(port)],
        cwd=str(REPO),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"后端提前退出，见 {log_path}")
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1)
        else:
            raise RuntimeError(f"等后端 /health 超时，见 {log_path}")
        yield port, log_path
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        log_file.close()


def _released(port: int) -> bool:
    """等端口真正释放（最多 5s）。"""
    for _ in range(10):
        if _port_free(port):
            return True
        time.sleep(0.5)
    return False


# ── B0：静态：单一构造点 ─────────────────────────────────────────────


def check_single_construction() -> str:
    """TMDL-022：conversation_graph 不再直接 ChatOllama( 构造，改走 get_llm。"""
    source = _read(REPO / "src" / "conversation_graph.py")
    direct = re.findall(r"\bChatOllama\s*\(", source)
    get_llm_calls = source.count("get_llm(")
    bind_tools = ".bind_tools(tools)" in source
    ok = not direct and get_llm_calls >= 1 and bind_tools
    evidence = (
        f"conversation_graph.py：ChatOllama( 直接构造={len(direct)}；"
        f"get_llm( 调用点={get_llm_calls}；保留 bind_tools(tools)={bind_tools}"
    )
    check(ok, "TMDL-022 主循环单一模型构造点", evidence)
    return evidence


def check_factory_callers() -> str:
    """TMDL-023：get_llm 有生产调用方；llm_utils.py 未被修改。"""
    callers: list[str] = []
    for path in (REPO / "src").rglob("*.py"):
        if path.name == "llm_factory.py":
            continue
        text = _read(path)
        if "get_llm(" in text:
            callers.append(str(path.relative_to(REPO)))
    diff_now = _git("diff", "HEAD", "--", "src/utils/llm_utils.py").strip()
    diff_base = _git("diff", "HEAD~2..HEAD", "--", "src/utils/llm_utils.py").strip()
    ok = bool(callers) and not diff_now and not diff_base
    evidence = (
        f"get_llm 生产调用方={callers or '无'}；llm_utils.py diff 行数 "
        f"工作区={len(diff_now.splitlines())} HEAD~2..HEAD={len(diff_base.splitlines())}"
    )
    check(ok, "TMDL-023 get_llm 非死代码且 llm_utils 未改", evidence)
    return evidence


# ── B1：默认关闭零影响 ───────────────────────────────────────────────


def check_defaults_and_pytest() -> str:
    """TMDL-024：配置默认关闭 + pytest 230 passed。"""
    from config import settings

    defaults = {
        "MODEL_FALLBACK_ENABLED": settings.MODEL_FALLBACK_ENABLED,
        "MODEL_PRICE_INPUT_PER_MTOK": settings.MODEL_PRICE_INPUT_PER_MTOK,
        "MODEL_PRICE_OUTPUT_PER_MTOK": settings.MODEL_PRICE_OUTPUT_PER_MTOK,
    }
    off_ok = defaults["MODEL_FALLBACK_ENABLED"] is False
    price_ok = (
        not defaults["MODEL_PRICE_INPUT_PER_MTOK"] and not defaults["MODEL_PRICE_OUTPUT_PER_MTOK"]
    )
    code, out = _run(sys.executable, "-m", "pytest", "-q", timeout=1800)
    last = out.strip().splitlines()[-1] if out.strip() else ""
    ok = off_ok and price_ok and "230 passed" in last
    evidence = (
        f"默认值={{MODEL_FALLBACK_ENABLED={defaults['MODEL_FALLBACK_ENABLED']},"
        f"价格={defaults['MODEL_PRICE_INPUT_PER_MTOK']}/{defaults['MODEL_PRICE_OUTPUT_PER_MTOK']}}}；"
        f"pytest:{last}"
    )
    check(ok, "TMDL-024 默认关闭且 pytest 230 passed", evidence)
    return evidence


def check_live_flag_off() -> str:
    """TMDL-025：不设开关的真实对话正常返回，/metrics 无降级样本。"""
    with _server(PORT_B1, {"ENABLE_TOOL_POLICY": "1", "ENABLE_HITL": "1", "ENABLE_TRACE": "1"}) as (
        port,
        _log,
    ):
        events = _conversation(port, "你好，用一句话介绍你自己")
        final = _final_text(events)
        samples = _samples(_metrics(port), "agent_model_fallbacks_total")
    released = _released(port)
    ok = bool(final.strip()) and not samples and released
    evidence = (
        f"HTTP 200，final 长度={len(final)}（首句「{final[:24]}…」）；"
        f"fallbacks 样本数={len(samples)}；端口 {port} 释放={released}"
    )
    check(ok, "TMDL-025 默认关闭真实对话正常且无降级计数", evidence)
    return evidence


# ── B2 / B3：真实降级与双坏 ──────────────────────────────────────────


def check_live_failover() -> str:
    """TMDL-026：坏主（坏 Ollama 端口）+ 好备 -> 请求成功 + fallbacks_total >= 1。"""
    env = {
        "ENABLE_TOOL_POLICY": "1",
        "ENABLE_HITL": "1",
        "ENABLE_TRACE": "1",
        "MODEL_FALLBACK_ENABLED": "1",
        "MODEL_PRIMARY_PROVIDER": "ollama",
        "MODEL_FALLBACK_PROVIDER": "deepseek",
        "OLLAMA_BASE_URL": "http://localhost:59999",
    }
    with _server(PORT_B2, env) as (port, _log):
        events = _conversation(port, "你好，用一句话介绍你自己")
        final = _final_text(events)
        text = _metrics(port)
    released = _released(port)
    samples = _samples(text, "agent_model_fallbacks_total")
    joined = " ".join(samples)
    reasons = set(re.findall(r'reason="([^"]+)"', joined))
    providers = re.findall(r'from_provider="([^"]+)".*?to_provider="([^"]+)"', joined)
    total = sum(float(line.rsplit(" ", 1)[1]) for line in samples) if samples else 0.0
    ok = (
        bool(final.strip())
        and total >= 1
        and bool(reasons)
        and reasons <= FALLBACK_REASONS
        and released
    )
    evidence = (
        f"请求成功 final 长度={len(final)}；fallbacks_total={total:g} "
        f"reason={sorted(reasons)} from/to={sorted(set(providers))}；"
        f"端口 {port} 释放={released}"
    )
    check(ok, "TMDL-026 坏主好备：真实对话降级生效", evidence)
    return evidence


def check_live_both_broken() -> str:
    """TMDL-027：主备都坏 -> 明确 error 帧、无 final、不泄 API Key。"""
    from config import settings

    env = {
        "ENABLE_TOOL_POLICY": "1",
        "ENABLE_HITL": "1",
        "ENABLE_TRACE": "1",
        "MODEL_FALLBACK_ENABLED": "1",
        "MODEL_PRIMARY_PROVIDER": "ollama",
        "MODEL_FALLBACK_PROVIDER": "deepseek",
        "OLLAMA_BASE_URL": "http://localhost:59999",
        "DEEPSEEK_API_BASE": "http://localhost:59998",
    }
    with _server(PORT_B3, env) as (port, _log):
        events = _conversation(port, "你好，用一句话介绍你自己")
    released = _released(port)
    errors = [event for event in events if event.get("type") == "error"]
    messages = " ".join(str(event.get("message") or "") for event in errors)
    final = _final_text(events)
    payload = json.dumps(events, ensure_ascii=False)
    api_key = settings.deepseek_api_key or ""
    leaks_key = bool(api_key) and api_key in payload
    key_pattern = re.search(r"sk-[A-Za-z0-9]{8,}", payload) is not None
    ok = (
        bool(messages.strip())
        and "服务异常" in messages
        and not final.strip()
        and not leaks_key
        and not key_pattern
        and released
    )
    evidence = (
        f"error 帧={len(errors)}（「{messages[:48]}」）；final 内容长度={len(final)}；"
        f"泄漏真实 Key={leaks_key}；含 sk- 形态串={key_pattern}；端口 {port} 释放={released}"
    )
    check(ok, "TMDL-027 双坏：明确报错且不泄露 Key", evidence)
    return evidence


# ── B4：计费 ─────────────────────────────────────────────────────────


def check_live_no_price() -> str:
    """TMDL-028：未配单价 -> cost 不增长、warning 恰好一次（两轮对话）。"""
    with _server(
        PORT_B4A, {"ENABLE_TOOL_POLICY": "1", "ENABLE_HITL": "1", "ENABLE_TRACE": "1"}
    ) as (
        port,
        log_path,
    ):
        before = _unlabeled(_metrics(port), "agent_cost_yuan_total")
        finals = []
        for _ in range(2):
            finals.append(_final_text(_conversation(port, "你好，用一句话介绍你自己")))
        text = _metrics(port)
    released = _released(port)
    after = _unlabeled(text, "agent_cost_yuan_total")
    tokens_in = _counter(text, "agent_tokens_total", direction="in")
    tokens_out = _counter(text, "agent_tokens_total", direction="out")
    log_text = _read(log_path)
    warn_count = log_text.count("未配置模型单价")
    ok = (
        after == before == 0.0 and tokens_in > 0 and tokens_out > 0 and warn_count == 1 and released
    )
    evidence = (
        f"两轮对话 final 均非空={all(item.strip() for item in finals)}；"
        f"cost {before:g} -> {after:g}（增量 {after - before:g}）；"
        f"tokens in/out={tokens_in:g}/{tokens_out:g}；警告次数={warn_count}；端口 {port} 释放={released}"
    )
    check(ok, "TMDL-028 未配单价：不增长且 warning 一次", evidence)
    return evidence


def check_live_with_price() -> str:
    """TMDL-029：配单价 1/2 元每 M -> cost ≈ tokens_in*1e-6 + tokens_out*2e-6。"""
    env = {
        "ENABLE_TOOL_POLICY": "1",
        "ENABLE_HITL": "1",
        "ENABLE_TRACE": "1",
        "MODEL_PRICE_INPUT_PER_MTOK": str(PRICE_IN),
        "MODEL_PRICE_OUTPUT_PER_MTOK": str(PRICE_OUT),
    }
    with _server(PORT_B4B, env) as (port, log_path):
        _final_text(_conversation(port, "你好，用一句话介绍你自己"))
        text = _metrics(port)
    released = _released(port)
    tokens_in = _counter(text, "agent_tokens_total", direction="in")
    tokens_out = _counter(text, "agent_tokens_total", direction="out")
    cost = _unlabeled(text, "agent_cost_yuan_total")
    expected = tokens_in / 1e6 * PRICE_IN + tokens_out / 1e6 * PRICE_OUT
    delta = abs(cost - expected)
    warn_count = _read(log_path).count("未配置模型单价")
    ok = tokens_in > 0 and tokens_out > 0 and delta <= 1e-6 and warn_count == 0 and released
    evidence = (
        f"tokens in/out={tokens_in:g}/{tokens_out:g}；cost={cost:.8f} 元，"
        f"按 {PRICE_IN:g}/{PRICE_OUT:g} 元每 M 期望={expected:.8f} 元，差={delta:.2e}（容差 1e-6）；"
        f"未配置警告={warn_count}；端口 {port} 释放={released}"
    )
    check(ok, "TMDL-029 配单价：成本 = tokens x 单价", evidence)
    return evidence


# ── B5：契约与文档 ───────────────────────────────────────────────────


def _md_keys(text: str, block: str) -> list[str]:
    """读契约里的 `<!-- t12:keys ... -->` 表，取第一列键名（去反引号）。"""
    pattern = re.compile(rf"<!-- t12:keys {re.escape(block)} -->(.*?)<!-- /t12:keys", re.S)
    match = pattern.search(text)
    if not match:
        return []
    keys = []
    for line in match.group(1).splitlines():
        cell = re.match(r"\|\s*`([^`]+)`", line)
        if cell:
            keys.append(cell.group(1))
    return keys


def check_contracts_untouched() -> str:
    """TMDL-030：docs/contracts 未改；trace-span attrs 白名单仍是六键 + turn 两键。"""
    diff_now = _git("diff", "HEAD", "--", "docs/contracts/").strip()
    diff_base = _git("diff", "HEAD~2..HEAD", "--", "docs/contracts/").strip()
    text = _read(CONTRACTS / "trace-span.md")
    keys = _md_keys(text, "TraceSpan.attrs")
    turn_ok = "tools" in text and "span_count" in text
    ok = not diff_now and not diff_base and keys == SPAN_ATTRS and turn_ok
    evidence = (
        f"contracts diff 行数 工作区={len(diff_now.splitlines())} "
        f"HEAD~2..HEAD={len(diff_base.splitlines())}；attrs 白名单={keys} "
        f"（期望 {SPAN_ATTRS}）；turn 额外键 tools/span_count={turn_ok}（期望 {TURN_ATTRS}）"
    )
    check(ok, "TMDL-030 契约与 span attrs 白名单未动", evidence)
    return evidence


def check_architecture_doc() -> str:
    """TMDL-031：architecture.md 有「模型接入层」，写明两处备援边界与合并计划。"""
    text = _read(ARCH_DOC)
    section = re.search(r"^##\s+模型接入层\b.*?(?=^##\s|\Z)", text, re.M | re.S)
    body = section.group(0) if section else ""
    required = {
        "主循环 agent_node": "agent_node" in body,
        "子图 llm_utils": "llm_utils" in body,
        "两处备援边界": "两处备援的边界" in body,
        "合并计划": "合并计划" in body,
        "failover 触发/计费": "MODEL_FALLBACK_ENABLED" in body and "agent_cost_yuan_total" in body,
    }
    ok = bool(body) and all(required.values())
    evidence = f"小节存在={bool(body)}；" + "；".join(
        f"{name}={value}" for name, value in required.items()
    )
    check(ok, "TMDL-031 文档：模型接入层与两处备援边界", evidence)
    return evidence


# ── C1：共同不变量 ───────────────────────────────────────────────────


def check_lint_and_collect() -> str:
    """TMDL-032：lint-imports 3 kept；collect-only 234/238。"""
    lint = Path(sys.executable).parent / "lint-imports"
    if not lint.exists():
        code_lint, out_lint = _run("lint-imports", timeout=300)
    else:
        code_lint, out_lint = _run(str(lint), timeout=300)
    last_lint = next(
        (line for line in reversed(out_lint.splitlines()) if "Contracts:" in line), out_lint[-80:]
    )
    last_lint = re.sub(r"\x1b\[[0-9;]*m", "", last_lint).strip()
    code_collect, out_collect = _run(
        sys.executable, "-m", "pytest", "--collect-only", "-q", timeout=600
    )
    last_collect = out_collect.strip().splitlines()[-1] if out_collect.strip() else ""
    ok = code_lint == 0 and "3 kept" in last_lint and "234/238" in last_collect
    evidence = f"lint-imports:{last_lint}；collect:{last_collect}"
    check(ok, "TMDL-032 lint-imports 3 kept 且 collect 234/238", evidence)
    return evidence


def check_no_new_tools_and_ci() -> str:
    """TMDL-033：工具指纹不变、CI 未改、临时后端端口全部释放。"""
    code, out = _run(sys.executable, "scripts/smoke_tools_schema.py", timeout=300)
    match = re.search(r"status:\s*MATCH", out)
    names_line = next((line for line in out.splitlines() if line.startswith("current_sha256")), "")
    names = (
        set(re.findall(r"[a-z_]+", names_line.split("names=", 1)[-1]))
        if "names=" in names_line
        else set()
    )
    ci_now = _git("diff", "HEAD", "--", ".github/workflows/ci.yml").strip()
    ci_base = _git("diff", "HEAD~2..HEAD", "--", ".github/workflows/ci.yml").strip()
    ports = {port: _port_free(port) for port in (PORT_B1, PORT_B2, PORT_B3, PORT_B4A, PORT_B4B)}
    ok = (
        code == 0
        and bool(match)
        and SCHEMA_BASELINE[:8] in out
        and names == TOOL_NAMES
        and not ci_now
        and not ci_base
        and all(ports.values())
    )
    evidence = (
        f"schema={'MATCH' if match else 'MISMATCH'} 指纹={SCHEMA_BASELINE[:8]}；"
        f"工具集合={sorted(names)}（期望 5 个，一致={names == TOOL_NAMES}）；"
        f"ci.yml diff 行数 工作区={len(ci_now.splitlines())} HEAD~2..HEAD={len(ci_base.splitlines())}；"
        f"端口释放={ports}"
    )
    check(ok, "TMDL-033 未新增工具且 CI 未改、端口已释放", evidence)
    return evidence


# ── main ─────────────────────────────────────────────────────────────


def _guarded(name: str, func: Any) -> None:
    """跑一项检查；异常按 FAIL 记录，不让整轮中断。"""
    try:
        func()
    except Exception as exc:  # noqa: BLE001 - 环境/断言异常都要落成一行证据
        check(False, name, f"检查异常：{type(exc).__name__}: {exc}"[:240])


def main() -> int:
    parser = argparse.ArgumentParser(description="TMDL failover + 计费验收脚本")
    parser.add_argument("--skip-live", action="store_true", help="跳过真实对话（离线）")
    parser.add_argument("--skip-suite", action="store_true", help="跳过 pytest/collect/lint/schema")
    args = parser.parse_args()

    _guarded("TMDL-022 主循环单一模型构造点", check_single_construction)
    _guarded("TMDL-023 get_llm 非死代码且 llm_utils 未改", check_factory_callers)
    if args.skip_suite:
        _skip("TMDL-024 默认关闭且 pytest 230 passed", "--skip-suite")
    else:
        _guarded("TMDL-024 默认关闭且 pytest 230 passed", check_defaults_and_pytest)
    if args.skip_live:
        for name in (
            "TMDL-025 默认关闭真实对话",
            "TMDL-026 坏主好备真实降级",
            "TMDL-027 双坏明确报错",
            "TMDL-028 未配单价计费",
            "TMDL-029 配单价计费",
        ):
            _skip(name, "--skip-live")
    else:
        _guarded("TMDL-025 默认关闭真实对话", check_live_flag_off)
        _guarded("TMDL-026 坏主好备真实降级", check_live_failover)
        _guarded("TMDL-027 双坏明确报错", check_live_both_broken)
        _guarded("TMDL-028 未配单价计费", check_live_no_price)
        _guarded("TMDL-029 配单价计费", check_live_with_price)
    _guarded("TMDL-030 契约与 span attrs 白名单未动", check_contracts_untouched)
    _guarded("TMDL-031 文档：模型接入层", check_architecture_doc)
    if args.skip_suite:
        _skip("TMDL-032 lint-imports 与 collect", "--skip-suite")
        _skip("TMDL-033 工具指纹与 CI", "--skip-suite")
    else:
        _guarded("TMDL-032 lint-imports 与 collect", check_lint_and_collect)
        _guarded("TMDL-033 工具指纹与 CI", check_no_new_tools_and_ci)

    passed = sum(1 for ok, _, _ in RESULTS if ok)
    failed = len(RESULTS) - passed
    print(f"RESULT: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
