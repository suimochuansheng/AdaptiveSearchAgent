#!/usr/bin/env python
"""TMDL 模型接入层（failover + 计费）—— 卡级独立验收脚本。

用途：
    验收「模型接入层：failover + 按单价估算成本」这张卡：
    开关矩阵、三类触发条件、降级计数、真实对话驱动的 failover / 双坏报错、
    计费口径与未配置单价口径，以及 pytest / collect / lint-imports / schema 指纹不变。

用法（仓库根目录，任意 cwd 均可）：
    poetry run python "tests/test_agent_cases/TMDL-模型failover/tmdl_checks.py"

    离线（没有 DeepSeek Key / 不想起真实服务）时跳过真实对话部分：
    poetry run python "tests/test_agent_cases/TMDL-模型failover/tmdl_checks.py" --skip-live

    慢检查（pytest / collect / lint-imports）可以单独跳过：
    poetry run python "tests/test_agent_cases/TMDL-模型failover/tmdl_checks.py" --skip-suite

判定与退出码：
    每项一行 `[PASS]/[FAIL] TMDL-xxx 名称 — 证据`；末行
    `RESULT: n passed, m failed` 与 `EXIT=<0|1>`。

为什么不是 `test_*.py`：
    会被 pytest 收集，`--collect-only` 从 234/238 变成 234+N，`docs/baseline.md`
    §2 的 nodeids 哈希立刻失效（见 tests/test_agent_cases/README.md）。

真实对话说明（--live，默认开）：
    脚本自己 `python -m uvicorn api_main:app` 起临时后端（随机端口、独立日志在系统临时目录），
    用 `POST /chat/conversation` 驱动，结束后 terminate。需要本地 Ollama（基础用例）
    与 `.env` 里可用的 `DEEPSEEK_API_KEY`（failover 用例）。会写会话 checkpoint / Redis
    锁键与 `logs/trace/`（均已 gitignore），不写仓库内其他文件。
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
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

if TYPE_CHECKING:
    from collections.abc import Iterator

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import httpx  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

from agent.observability import metrics  # noqa: E402
from agent.observability import turn as turn_mod  # noqa: E402
from config import settings  # noqa: E402
from src.utils import llm_factory  # noqa: E402

CARD_DIR = Path(__file__).resolve().parent
ARCH_DOC = REPO_ROOT / "docs" / "architecture.md"
TRACE_CONTRACT = REPO_ROOT / "docs" / "contracts" / "trace-span.md"
SCHEMA_BASELINE = "c48c9d4886caf77908fe850229bc04ae9b7ea60b3750bdba707ff815fcea2a99"

#: faifover 相关配置的默认值（卡面冻结口径）
CONFIG_DEFAULTS = {
    "MODEL_FALLBACK_ENABLED": False,
    "MODEL_PRIMARY_PROVIDER": "ollama",
    "MODEL_FALLBACK_PROVIDER": "deepseek",
    "MODEL_CALL_TIMEOUT_SECONDS": 60.0,
    "MODEL_PRICE_INPUT_PER_MTOK": 0.0,
    "MODEL_PRICE_OUTPUT_PER_MTOK": 0.0,
}

#: trace-span 契约的 attrs 白名单（v2：非 turn 六键 + turn 专用两键）
SPAN_ATTRS = ["tool", "tokens_in", "tokens_out", "cost", "error_kind", "approval_id"]
TURN_ATTRS = ["tools", "span_count"]

RESULTS: list[tuple[bool, str, str]] = []


def check(ok: bool, name: str, evidence: str) -> None:
    RESULTS.append((ok, name, evidence))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} — {evidence}")


# ── 通用小工具 ────────────────────────────────────────────────────────


def _counter_value(counter: Any, **labels: str) -> float:
    """读 counter 当前值；无标签的 counter 直接读 `_value`。"""
    child = counter.labels(**labels) if labels else counter
    return float(child._value.get())  # type: ignore[attr-defined]


def _fallback_value(from_provider: str, to_provider: str, reason: str) -> float:
    return _counter_value(
        metrics.MODEL_FALLBACKS,
        from_provider=from_provider,
        to_provider=to_provider,
        reason=reason,
    )


@contextmanager
def _model_settings(**overrides: Any) -> Iterator[None]:
    """临时改 settings（进程内），退出时无条件还原。"""
    saved = {key: getattr(settings, key) for key in overrides}
    try:
        for key, value in overrides.items():
            setattr(settings, key, value)
        yield
    finally:
        for key, value in saved.items():
            setattr(settings, key, value)


class _FakeModel:
    """最小假模型：ainvoke 返回脚本化结果或抛脚本化异常。"""

    def __init__(self, outcome: Any, *, delay: float = 0.0) -> None:
        self._outcome = outcome
        self._delay = delay
        self.calls = 0

    def bind_tools(self, tools: Any) -> _FakeModel:
        return self

    async def ainvoke(self, messages: Any) -> Any:
        self.calls += 1
        if self._delay:
            import asyncio

            await asyncio.sleep(self._delay)
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self._outcome


class _ServerError(Exception):
    """带 5xx 状态码的最小异常（模拟 provider 返回 503）。"""

    status_code = 503


def _http_status_error(code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://provider.invalid/api/chat")
    response = httpx.Response(code, request=request)
    return httpx.HTTPStatusError(f"HTTP {code}", request=request, response=response)


# ── TMDL-1：配置默认值（默认关闭）────────────────────────────────────


def check_config_defaults() -> str:
    actual = {key: getattr(settings, key) for key in CONFIG_DEFAULTS}
    assert actual == CONFIG_DEFAULTS, f"默认值不一致: {actual}"
    return (
        f"MODEL_FALLBACK_ENABLED={actual['MODEL_FALLBACK_ENABLED']}，"
        f"{actual['MODEL_PRIMARY_PROVIDER']} -> {actual['MODEL_FALLBACK_PROVIDER']}，"
        f"timeout={actual['MODEL_CALL_TIMEOUT_SECONDS']}s，单价全 0"
    )


# ── TMDL-2：触发条件判定（timeout / server_error / 空响应；4xx 不降级）──


def check_classify() -> str:
    classify = llm_factory._classify_failure
    cases = {
        "timeout": [
            TimeoutError("slow"),
            httpx.ConnectTimeout("connect timeout"),
            httpx.ConnectError("connection refused"),
            httpx.ReadError("read reset"),
        ],
        "server_error": [
            _ServerError("503"),
            _http_status_error(502),
        ],
        "none": [
            _http_status_error(401),
            _http_status_error(429),
            ValueError("bad request"),
        ],
    }
    for reason, errors in cases.items():
        for error in errors:
            got = classify(error)
            expect = None if reason == "none" else reason
            assert got == expect, f"{type(error).__name__} 判成 {got}，期望 {expect}"
    return "timeout<=超时/拒绝连接/协议中断；server_error<=5xx；401/429/ValueError 不降级（原样抛）"


# ── TMDL-3：开关关闭 = 一次调用、不降级 ──────────────────────────────


async def check_disabled_no_fallback() -> str:
    error = httpx.ConnectError("connection refused")
    primary = _FakeModel(error)
    fallback = _FakeModel(AIMessage(content="fallback-answer"))
    before = _fallback_value("ollama", "deepseek", "timeout")
    with _model_settings(MODEL_FALLBACK_ENABLED=False):
        try:
            await llm_factory.ainvoke_with_failover(
                primary,
                "hi",
                fallback_llm=fallback,
                from_provider="ollama",
                to_provider="deepseek",
                timeout_seconds=0.1,
            )
        except httpx.ConnectError:
            pass
        else:
            raise AssertionError("关闭开关时异常必须原样抛出")
    after = _fallback_value("ollama", "deepseek", "timeout")
    assert primary.calls == 1 and fallback.calls == 0, "关闭开关时不得调用备援"
    assert after == before, "关闭开关时不得累加降级计数"
    return f"原始异常上抛；主调用 {primary.calls} 次、备援 0 次；counter 不变（{before}）"


# ── TMDL-4：开启 + 5xx / 超时 / 空响应 → 各降级一次 ──────────────────


async def check_each_trigger() -> str:
    scenarios = [
        ("server_error", _FakeModel(_ServerError("503"))),
        ("timeout", _FakeModel(_ServerError("never"), delay=0.5)),
        ("empty", _FakeModel(AIMessage(content=""))),
    ]
    evidence = []
    with _model_settings(MODEL_FALLBACK_ENABLED=True):
        for reason, primary in scenarios:
            fallback = _FakeModel(AIMessage(content=f"ok-{reason}"))
            before = _fallback_value("ollama", "deepseek", reason)
            response = await llm_factory.ainvoke_with_failover(
                primary,
                "hi",
                fallback_llm=fallback,
                from_provider="ollama",
                to_provider="deepseek",
                timeout_seconds=0.1,
            )
            after = _fallback_value("ollama", "deepseek", reason)
            assert response.content == f"ok-{reason}", f"{reason} 未走备援"
            assert after - before == 1, f"{reason} 计数应为 +1，实际 {after - before}"
            assert primary.calls == 1 and fallback.calls == 1, f"{reason} 调用次数不对"
            evidence.append(f"{reason}+1")
    return "三类触发各降级一次：" + "、".join(evidence)


# ── TMDL-5：4xx 不降级；双坏不静默成功 ───────────────────────────────


async def check_no_fallback_on_4xx() -> str:
    primary_error = _http_status_error(401)
    primary = _FakeModel(primary_error)
    fallback = _FakeModel(AIMessage(content="should-not-happen"))
    before = _fallback_value("ollama", "deepseek", "server_error")
    with _model_settings(MODEL_FALLBACK_ENABLED=True):
        try:
            await llm_factory.ainvoke_with_failover(
                primary,
                "hi",
                fallback_llm=fallback,
                from_provider="ollama",
                to_provider="deepseek",
                timeout_seconds=1.0,
            )
        except httpx.HTTPStatusError as exc:
            assert exc.response.status_code == 401
        else:
            raise AssertionError("401 必须原样抛出")
    after = _fallback_value("ollama", "deepseek", "server_error")
    assert fallback.calls == 0 and after == before
    return "401 -> 原样抛、备援 0 次、计数不变（4xx 换 provider 救不回来）"


async def check_both_broken_raises() -> str:
    primary_error = httpx.ConnectError("primary down")
    fallback_error = _http_status_error(401)
    with _model_settings(MODEL_FALLBACK_ENABLED=True):
        before = _fallback_value("ollama", "deepseek", "timeout")
        try:
            await llm_factory.ainvoke_with_failover(
                _FakeModel(primary_error),
                "hi",
                fallback_llm=_FakeModel(fallback_error),
                from_provider="ollama",
                to_provider="deepseek",
                timeout_seconds=1.0,
            )
        except httpx.ConnectError as exc:
            assert str(exc) == "primary down", f"抛出的不是原始异常: {exc!r}"
            assert isinstance(exc.__cause__, httpx.HTTPStatusError), "备援失败应挂在 __cause__"
        else:
            raise AssertionError("两个 provider 都坏时必须抛出明确错误")
        after = _fallback_value("ollama", "deepseek", "timeout")
        assert after - before == 1
    return "抛主 provider 原始异常（备援 401 挂 __cause__），无空答案，降级计数 +1"


async def check_both_empty_raises() -> str:
    with _model_settings(MODEL_FALLBACK_ENABLED=True):
        try:
            await llm_factory.ainvoke_with_failover(
                _FakeModel(AIMessage(content="")),
                "hi",
                fallback_llm=_FakeModel(AIMessage(content="")),
                from_provider="ollama",
                to_provider="deepseek",
                timeout_seconds=1.0,
            )
        except llm_factory.ModelEmptyResponseError as exc:
            assert "空响应" in str(exc)
        else:
            raise AssertionError("主备都空响应时必须抛 ModelEmptyResponseError")
    return "主备均空响应 -> ModelEmptyResponseError（不把空答案当成功）"


# ── TMDL-6：计费口径（单价配置 / 未配置）─────────────────────────────


def check_billing_with_price() -> str:
    price_in, price_out = 0.27, 1.09
    tokens_in, tokens_out = 1000, 100
    expected = (tokens_in * price_in + tokens_out * price_out) / 1_000_000
    before = _counter_value(metrics.COST)
    with _model_settings(
        MODEL_PRICE_INPUT_PER_MTOK=price_in,
        MODEL_PRICE_OUTPUT_PER_MTOK=price_out,
    ):
        turn_mod._observe_turn_usage(
            "tmdl-billing-unit",
            {"tokens_in": tokens_in, "tokens_out": tokens_out, "cost": 0.0},
        )
    delta = _counter_value(metrics.COST) - before
    assert abs(delta - expected) < 1e-9, f"费用增量 {delta} != tokens×单价 {expected}"
    return (
        f"{tokens_in}in×{price_in} + {tokens_out}out×{price_out} = {expected:.9f} 元（误差 <1e-9）"
    )


class _CollectHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def check_billing_without_price() -> str:
    handler = _CollectHandler()
    logger = logging.getLogger(turn_mod.__name__)
    old_level, old_propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.WARNING)
    logger.propagate = False
    turn_mod._PRICE_WARNED = False
    before = _counter_value(metrics.COST)
    try:
        with _model_settings(MODEL_PRICE_INPUT_PER_MTOK=0.0, MODEL_PRICE_OUTPUT_PER_MTOK=0.0):
            for _ in range(2):
                turn_mod._observe_turn_usage(
                    "tmdl-noprice-unit",
                    {"tokens_in": 800, "tokens_out": 80, "cost": 0.0},
                )
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logger.propagate = old_propagate
    delta = _counter_value(metrics.COST) - before
    warnings = [m for m in handler.messages if "未配置模型单价" in m]
    assert delta == 0, f"未配置单价时不得写费用，实际 +{delta}"
    assert len(warnings) == 1, f"未配置单价应只 warning 一次，实际 {len(warnings)} 次"
    return "两轮都不写费用（+0.0），warning 恰 1 次"


# ── TMDL-7：降级 counter 的指标名 / 标签 / 原因枚举 ─────────────────


def check_metric_contract() -> str:
    text = metrics.render()[0].decode("utf-8")
    assert "agent_model_fallbacks_total" in text
    assert "agent_model_fallbacks_total{from_provider=" in text, (
        "counter 标签必须含 from_provider/to_provider/reason"
    )
    assert set(metrics.FALLBACK_REASONS) == {"timeout", "server_error", "empty"}, (
        f"reason 枚举不对: {metrics.FALLBACK_REASONS}"
    )
    metrics.observe_model_fallback("ollama", "deepseek", "not-a-reason")
    assert "not-a-reason" not in metrics.render()[0].decode("utf-8"), "脏 reason 不得入标签"
    return "名字/三标签齐全；reason 只接受 timeout/server_error/empty（脏值丢弃，C1）"


# ── TMDL-8：span attrs 白名单与 5 份契约不变 ─────────────────────────


def _md_keys(text: str, block: str) -> list[str]:
    pattern = re.compile(
        rf"<!-- t12:keys {block} -->\n(.*?)<!-- /t12:keys {block} -->",
        re.S,
    )
    match = pattern.search(text)
    assert match, f"找不到契约机读锚点: {block}"
    keys = []
    for line in match.group(1).splitlines():
        cell = re.match(r"\|\s*`([^`]+)`", line)
        if cell:
            keys.append(cell.group(1))
    return keys


def check_span_contract_untouched() -> str:
    text = TRACE_CONTRACT.read_text(encoding="utf-8")
    assert _md_keys(text, "TraceSpan.attrs") == SPAN_ATTRS, "通用 attrs 六键被改"
    assert _md_keys(text, "TraceSpan.attrs.turn") == TURN_ATTRS, "turn 汇总键被改"
    diff = subprocess.run(
        ["git", "diff", "--quiet", "--", "docs/contracts"],
        cwd=REPO_ROOT,
        capture_output=True,
    )
    assert diff.returncode == 0, "docs/contracts 有改动（契约冻结）"
    return f"attrs 仍 {len(SPAN_ATTRS)} 键 + turn {len(TURN_ATTRS)} 键；git diff -- docs/contracts 为空"


# ── TMDL-9：文档新增「模型接入层」小节 ──────────────────────────────


def check_architecture_doc() -> str:
    text = ARCH_DOC.read_text(encoding="utf-8")
    tokens = ["## 模型接入层", "触发条件", "计费口径", "已知边界", "单次"]
    missing = [token for token in tokens if token not in text]
    assert not missing, f"docs/architecture.md 缺: {missing}"
    return "provider 抽象 / 触发条件 / 计费口径 / 已知边界（单次 failover，不做路由打分）齐全"


# ── TMDL-10：schema 指纹不变 ────────────────────────────────────────


def check_schema_fingerprint() -> str:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "smoke_tools_schema.py")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    output = proc.stdout + proc.stderr
    match = re.search(r"current_sha256\s*:\s*([0-9a-f]{64})", output)
    sha = match.group(1) if match else ""
    assert proc.returncode == 0 and "status: MATCH" in output, f"schema 冒烟失败: {output[-300:]}"
    assert sha == SCHEMA_BASELINE, f"schema 指纹变了: {sha} != {SCHEMA_BASELINE}"
    return f"{sha[:16]}… == 冻结基线，status: MATCH"


# ── 真实对话（POST /chat/conversation）────────────────────────────


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _metrics_text(port: int) -> str:
    return httpx.get(f"http://127.0.0.1:{port}/metrics", timeout=30).text


def _conversation(port: int, message: str) -> list[dict[str, Any]]:
    thread_id = f"tmdl-check-{uuid.uuid4().hex[:12]}"
    events: list[dict[str, Any]] = []
    url = f"http://127.0.0.1:{port}/chat/conversation"
    with httpx.stream(
        "POST", url, json={"thread_id": thread_id, "message": message}, timeout=240
    ) as response:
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
    for event in events:
        if event.get("type") == "final":
            return str(event.get("content") or "")
    return ""


@contextmanager
def _live_server(extra_env: dict[str, str]) -> Iterator[tuple[int, Path]]:
    """起一个临时后端（随机端口），退出时 terminate。"""
    port = _free_port()
    env = os.environ.copy()
    # 父进程里可能残留的覆盖项先清掉，避免"继承"出别的开关状态
    for key in (
        "OLLAMA_BASE_URL",
        "DEEPSEEK_API_KEY",
        "MODEL_FALLBACK_ENABLED",
        "MODEL_CALL_TIMEOUT_SECONDS",
        "MODEL_PRICE_INPUT_PER_MTOK",
        "MODEL_PRICE_OUTPUT_PER_MTOK",
        "ENABLE_TRACE",
    ):
        env.pop(key, None)
    env.update(extra_env)
    log_path = Path(tempfile.gettempdir()) / f"tmdl_uvicorn_{port}.log"
    with open(log_path, "w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "api_main:app", "--port", str(port)],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + 90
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
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


def check_live_flag_off() -> str:
    with _live_server({}) as (port, _log):
        events = _conversation(port, "只回一个字：好")
        text = _final_text(events)
        scraped = _metrics_text(port)
    assert text, f"关闭开关时真实对话必须成功，事件={[e.get('type') for e in events]}"
    assert "agent_model_fallbacks_total{" not in scraped, "关闭开关时不得出现降级计数"
    return f"关闭开关：真实对话成功（final={text[:18]}…），无 agent_model_fallbacks_total 序列"


def check_live_failover() -> str:
    env = {
        "MODEL_FALLBACK_ENABLED": "true",
        "MODEL_CALL_TIMEOUT_SECONDS": "10",
        "OLLAMA_BASE_URL": "http://localhost:59999",
    }
    with _live_server(env) as (port, _log):
        events = _conversation(port, "只回一个字：好")
        text = _final_text(events)
        scraped = _metrics_text(port)
    assert text, f"主 provider 坏掉时真实对话必须走备援成功，事件={[e.get('type') for e in events]}"
    match = re.search(
        r'agent_model_fallbacks_total\{from_provider="ollama",reason="timeout",'
        r'to_provider="deepseek"\}\s+([0-9.]+)',
        scraped,
    )
    assert match and float(match.group(1)) == 1.0, "reason=timeout 的降级计数应恰为 1"
    return f"真实对话成功（final={text[:18]}…）；timeout 降级计数=1（OLLAMA_BASE_URL 坏端口）"


def check_live_both_broken() -> str:
    env = {
        "MODEL_FALLBACK_ENABLED": "true",
        "MODEL_CALL_TIMEOUT_SECONDS": "10",
        "OLLAMA_BASE_URL": "http://localhost:59999",
        "DEEPSEEK_API_KEY": "sk-invalid-tmdl",
    }
    with _live_server(env) as (port, _log):
        events = _conversation(port, "只回一个字：好")
    errors = [e for e in events if e.get("type") == "error"]
    assert not _final_text(events), "两个 provider 都坏时不得返回 final 空答案"
    assert errors, (
        f"两个 provider 都坏时必须返回 error 事件，实际={[e.get('type') for e in events]}"
    )
    return f"真实对话返回 error 帧（{str(errors[0].get('message'))[:40]}…），无 final"


def check_live_billing() -> str:
    price_in, price_out = 0.27, 1.09
    env = {
        "ENABLE_TRACE": "true",
        "MODEL_PRICE_INPUT_PER_MTOK": str(price_in),
        "MODEL_PRICE_OUTPUT_PER_MTOK": str(price_out),
    }
    with _live_server(env) as (port, _log):
        before = _scrape_usage(port)
        events = _conversation(port, "用一句话说明你是谁")
        after = _scrape_usage(port)
    assert _final_text(events), "计费用例的真实对话必须成功"
    delta_in = after["in"] - before["in"]
    delta_out = after["out"] - before["out"]
    delta_cost = after["cost"] - before["cost"]
    expected = (delta_in * price_in + delta_out * price_out) / 1_000_000
    assert delta_in > 0 and delta_out > 0, "tokens 增量应大于 0（ENABLE_TRACE=true 才有 turn 汇总）"
    assert abs(delta_cost - expected) < 1e-6, f"cost {delta_cost} != {expected}"
    return (
        f"tokens {delta_in:g}in/{delta_out:g}out -> {delta_cost:.9f} 元，与 tokens×单价误差 <1e-6"
    )


def check_live_no_price() -> str:
    env = {"ENABLE_TRACE": "true"}
    with _live_server(env) as (port, log_path):
        before = _scrape_usage(port)
        for _ in range(2):
            events = _conversation(port, "只回一个字：好")
            assert _final_text(events), "未配单价的真实对话必须成功"
        after = _scrape_usage(port)
    delta_cost = after["cost"] - before["cost"]
    warnings = log_path.read_text(encoding="utf-8").count("未配置模型单价")
    assert delta_cost == 0, f"未配单价时费用不得增长，实际 +{delta_cost}"
    assert warnings == 1, f"'未配置单价' 应只 warning 一次，实际 {warnings} 次"
    return f"两轮真实对话：token 照记（{after['in']:g}in），费用 +0.0，warning 恰 1 次"


def _scrape_usage(port: int) -> dict[str, float]:
    text = _metrics_text(port)
    usage = {"in": 0.0, "out": 0.0, "cost": 0.0}
    for line in text.splitlines():
        if line.startswith('agent_tokens_total{direction="in"}'):
            usage["in"] = float(line.split()[-1])
        elif line.startswith('agent_tokens_total{direction="out"}'):
            usage["out"] = float(line.split()[-1])
        elif line.startswith("agent_cost_yuan_total "):
            usage["cost"] = float(line.split()[-1])
    return usage


# ── 套件门禁：pytest / collect / lint-imports / nodeids ────────────


def _run(cmd: list[str], timeout: int = 900) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout)
    return proc.returncode, proc.stdout + proc.stderr


def check_pytest() -> str:
    code, output = _run([sys.executable, "-m", "pytest", "-q"])
    tail = [line for line in output.strip().splitlines() if line.strip()][-1]
    assert code == 0, f"pytest 退出码 {code}: {tail}"
    assert "230 passed" in tail and "4 skipped" in tail and "4 deselected" in tail, tail
    return tail


def check_collect_and_nodeids() -> str:
    code, output = _run([sys.executable, "-m", "pytest", "--collect-only", "-q"])
    tail = [line for line in output.strip().splitlines() if line.strip()][-1]
    assert code == 0, f"collect 退出码 {code}: {tail}"
    assert "234/238 tests collected (4 deselected)" in tail, tail
    cache = REPO_ROOT / ".pytest_cache" / "v" / "cache" / "nodeids"
    digest = hashlib.sha256(cache.read_bytes()).hexdigest()
    assert digest == "fd1aba40e9fa33ce359d1a903f09f2473d32b1c4231d90f0272924ae60765f5b", (
        f"nodeids 哈希变了: {digest}"
    )
    return f"{tail}；nodeids sha256 {digest[:16]}… 未变"


def check_lint_imports() -> str:
    tool = Path(sys.executable).with_name("lint-imports")
    assert tool.exists(), f"找不到 lint-imports: {tool}"
    code, output = _run([str(tool)])
    assert code == 0, f"lint-imports 退出码 {code}"
    assert "Contracts: 3 kept, 0 broken." in output, output[-300:]
    return "Contracts: 3 kept, 0 broken."


# ── main ────────────────────────────────────────────────────────────


def _run_checks(items: list[tuple[str, Any]]) -> None:
    """逐项执行；失败只记录，不影响后面的检查。"""
    for name, func in items:
        try:
            check(True, name, func())
        except Exception as exc:  # noqa: BLE001 - 验收脚本：失败也要继续跑下一项
            check(False, name, f"{type(exc).__name__}: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="TMDL 模型接入层卡级验收")
    parser.add_argument("--skip-live", action="store_true", help="跳过真实对话（离线环境）")
    parser.add_argument(
        "--skip-suite", action="store_true", help="跳过 pytest/collect/lint-imports"
    )
    args = parser.parse_args()

    print("== 配置 & 触发条件 ==")
    _run_checks(
        [
            ("TMDL-1 配置默认值（failover 默认关闭）", check_config_defaults),
            ("TMDL-2 触发条件判定矩阵", check_classify),
            (
                "TMDL-3 关闭开关：一次调用、不降级",
                lambda: asyncio.run(check_disabled_no_fallback()),
            ),
            ("TMDL-4 三类触发各降级一次", lambda: asyncio.run(check_each_trigger())),
            ("TMDL-5 4xx 不降级", lambda: asyncio.run(check_no_fallback_on_4xx())),
            (
                "TMDL-5b 双坏抛原始异常（不静默成功）",
                lambda: asyncio.run(check_both_broken_raises()),
            ),
            (
                "TMDL-5c 主备均空响应抛明确错误",
                lambda: asyncio.run(check_both_empty_raises()),
            ),
        ]
    )

    print("== 计费 & 指标 ==")
    _run_checks(
        [
            ("TMDL-6 配单价：费用 = tokens×单价", check_billing_with_price),
            ("TMDL-6b 未配单价：不写 0 元、warning 一次", check_billing_without_price),
            ("TMDL-7 降级 counter 名字/标签/原因枚举", check_metric_contract),
            ("TMDL-8 span attrs 白名单与契约不变", check_span_contract_untouched),
            ("TMDL-9 docs/architecture.md「模型接入层」", check_architecture_doc),
            ("TMDL-10 工具 schema 指纹不变", check_schema_fingerprint),
        ]
    )

    if args.skip_live:
        print("== 真实对话：已跳过（--skip-live） ==")
    else:
        print("== 真实对话（POST /chat/conversation） ==")
        _run_checks(
            [
                ("TMDL-11 关闭开关：真实对话照常、无降级计数", check_live_flag_off),
                ("TMDL-12 开启+坏 Ollama：对话成功、timeout+1", check_live_failover),
                ("TMDL-12b 开启+双坏：明确报错、无空答案", check_live_both_broken),
                ("TMDL-13 配单价：真实对话费用 = tokens×单价", check_live_billing),
                ("TMDL-13b 未配单价：真实对话费用不增长、warning 一次", check_live_no_price),
            ]
        )

    if args.skip_suite:
        print("== 套件门禁：已跳过（--skip-suite） ==")
    else:
        print("== 套件门禁 ==")
        _run_checks(
            [
                ("TMDL-14 pytest 仍 230 passed", check_pytest),
                ("TMDL-15 collect 234/238 且 nodeids 哈希不变", check_collect_and_nodeids),
                ("TMDL-16 lint-imports 仍 3 kept", check_lint_imports),
            ]
        )

    passed = sum(1 for ok, _, _ in RESULTS if ok)
    failed = len(RESULTS) - passed
    print(f"\nRESULT: {passed} passed, {failed} failed")
    print(f"EXIT={0 if failed == 0 else 1}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
