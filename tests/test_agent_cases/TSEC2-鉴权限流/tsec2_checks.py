#!/usr/bin/env python
"""TSEC2 鉴权 + 限流（最小版）—— 测试窗口独立验收脚本。

卡号：TSEC2「API Key 鉴权 + 按 key 限流」（HEAD 含 b451f72 feat(auth)）。
被测基线：`a952e8a`（卡 C 开工前 HEAD，见交接单）。

目的：不复用开发窗口的 `tsec2_devcheck.py`（那是单元级自检），本脚本只认
      **独立进程 + 真实 HTTP**：自己起服务、自己发请求、自己读日志与台账。

覆盖（与台账 TSEC2-001~012 一一对应）：

    TSEC2-001 A1a 默认关：pytest 230 passed、collect 234/238（未新增用例）
    TSEC2-002 A1b 默认关：e2e_flow.py（stub）不带 key 全绿
    TSEC2-003 A1c 默认关：evals.run --limit 1 不带 key 能跑完
    TSEC2-004 A2  开启 + 无 key / 错 key -> 401，响应不回显任何合法 key
    TSEC2-005 A3  开启 + 正确 key -> 200 且 content-type: text/event-stream
    TSEC2-006 A4  开启 + RATE_LIMIT_PER_MINUTE=2：第 3 次 429 且带 Retry-After
    TSEC2-007 A5  /health、/metrics 鉴权与限流都豁免（无 key 200）
    TSEC2-008 A6  开启 + API_KEY_MAP 为空 -> 启动失败，错误信息含配置示例
    TSEC2-009 A7  开启 + e2e_flow --api-key 全绿；evals.run --api-key --limit 1 跑完
    TSEC2-010 B1+B2 裁判客户端不携带内部 key；日志/异常不打印任何 key 原文
    TSEC2-011 B3  docs/security.md「鉴权与限流」：默认关原因/401/429/豁免/已知边界
    TSEC2-012 C1~C4 metrics 标签未变、baseline 零改动、台账由本窗口写、OI-LOCK-001 已登记

只读边界：不改 agent/、api_main.py、config.py、frontend/、evals/、docs/ 与台账；
          临时后端固定用 8211，每个用例结束 terminate 并复查端口释放；
          临时日志写系统临时目录，不落仓库。
退出码：0 = 全部 PASS；1 = 有 [FAIL]。

用法：
    poetry run python "tests/test_agent_cases/TSEC2-鉴权限流/tsec2_checks.py"
    ... --only TSEC2-010,TSEC2-012     # 只跑指定用例（复跑单条）
    ... --skip-gates                   # 跳过 pytest / collect（约 45s）
    ... --skip-live                    # 跳过 e2e / evals（需要模型与 DB/Redis）
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import httpx  # noqa: E402

CASES_DIR = REPO / "tests" / "test_agent_cases"
LEDGER = CASES_DIR / "台账用例.csv"
HANDOFF = Path(__file__).resolve().parent / "交接单.md"
SECURITY_DOC = REPO / "docs" / "security.md"

PORT = 8211
BASE_COMMIT = "a952e8a"  # 卡 C 开工前 HEAD（交接单「开工 HEAD」）
METRICS_FILE = "agent/observability/metrics.py"
BASELINE_FILE = "docs/baseline.md"

#: 本轮运行专属后缀：key/tenant 每轮唯一，避免上一轮同一分钟里的限流计数污染本轮
RUN = uuid.uuid4().hex[:8]
KEY_A = f"tsk-{RUN}-a"
KEY_B = f"tsk-{RUN}-b"
HEADER = "X-API-Key"

PASS, FAIL, SKIP = "[PASS]", "[FAIL]", "[SKIP]"
RESULTS: list[tuple[str, str, str, str]] = []  # (case_id, title, verdict, detail)

#: 起临时后端前要清掉的环境变量：父进程/`.env` 里任何开关都不能"继承"进来
_CLEAR_ENV = (
    "ENABLE_AUTH",
    "API_KEY_MAP",
    "RATE_LIMIT_PER_MINUTE",
    "API_KEY",
    "E2E_API_KEY",
    "ENABLE_HITL",
    "ENABLE_TOOL_POLICY",
    "ENABLE_TRACE",
    "ENABLE_METRICS",
    "ENABLE_SKILLS",
    "DEEP_RESEARCH_BACKEND",
)

#: e2e_flow 需要的开关（probe() 提示的同一组）；stub 让 deep_research 不跑真实 workflow
E2E_FLAGS = {
    "ENABLE_HITL": "true",
    "ENABLE_TOOL_POLICY": "true",
    "ENABLE_TRACE": "true",
    "ENABLE_METRICS": "true",
    # S4 要模型调 list_skills/load_skill，不开就只剩 5 个内置工具（TE2E 交接单 §3 的同一组开关）
    "ENABLE_SKILLS": "true",
    "DEEP_RESEARCH_BACKEND": "stub",
}
#: 评测 config A 的开关（evals/configs.py: tool_policy=False, trace=False, hitl=False）
EVAL_A_FLAGS = {
    "ENABLE_HITL": "false",
    "ENABLE_TOOL_POLICY": "false",
    "ENABLE_TRACE": "false",
    "DEEP_RESEARCH_BACKEND": "stub",
}

LOGS: list[Path] = []  # 本轮所有临时后端日志（B2 用）
TMP = Path(tempfile.gettempdir())


# ── 基础设施 ─────────────────────────────────────────────────────────


def record(case_id: str, title: str, ok: bool, detail: str = "", skipped: bool = False) -> None:
    verdict = SKIP if skipped else (PASS if ok else FAIL)
    RESULTS.append((case_id, title, verdict, detail))
    print(f"{verdict} {case_id} {title}" + (f" —— {detail}" if detail else ""), flush=True)


def run(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: float = 600.0,
    cwd: Path = REPO,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout, check=False
    )


def git(*args: str) -> str:
    return run(["git", *args], timeout=60).stdout


def _avoid_minute_boundary(threshold: float = 50.0) -> None:
    """固定窗口按分钟切：贴近整分钟时先等到下一个窗口，避免 3 次被拆成两段。"""
    second_in_minute = time.time() % 60
    if second_in_minute > threshold:
        time.sleep(60.0 - second_in_minute + 0.2)


def port_open(port: int = PORT) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def wait_port_free(port: int = PORT, timeout: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not port_open(port):
            return True
        time.sleep(0.3)
    return not port_open(port)


def base_env(**overrides: str) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key not in _CLEAR_ENV}
    env.update(overrides)
    return env


class Backend:
    """临时后端：固定 8211，起停都做健康检查与端口复查。"""

    def __init__(self, tag: str, env: dict[str, str]) -> None:
        self.tag = tag
        self.env = env
        self.log = TMP / f"tsec2_{tag}_{os.getpid()}_{RUN}.log"
        self.proc: subprocess.Popen[bytes] | None = None
        self._fh: Any = None
        self._startup_error = ""

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{PORT}"

    def __enter__(self) -> Backend:
        if port_open():
            raise RuntimeError(
                f"端口 {PORT} 已被占用：验收必须用独立实例，不占用 8200/8211 既有服务"
            )
        self._fh = open(self.log, "wb")
        LOGS.append(self.log)
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "api_main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(PORT),
            ],
            cwd=str(REPO),
            env=self.env,
            stdout=self._fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self._startup_error = self.log_text()[-2000:]
                raise RuntimeError(f"[{self.tag}] 后端启动即退出（exit={self.proc.returncode}）")
            try:
                if httpx.get(f"{self.url}/health", timeout=2.0).status_code == 200:
                    return self
            except Exception:  # noqa: BLE001 - 启动期连接失败是正常的
                pass
            time.sleep(0.5)
        raise RuntimeError(f"[{self.tag}] 后端 90s 内未就绪")

    def __exit__(self, *exc: Any) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), 15)
            except Exception:  # noqa: BLE001
                self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), 9)
                except Exception:  # noqa: BLE001
                    self.proc.kill()
                self.proc.wait(timeout=10)
        if self._fh is not None:
            self._fh.close()
        if not wait_port_free():
            raise RuntimeError(f"[{self.tag}] 结束 20s 后 {PORT} 仍被占用（端口未释放）")

    def log_text(self) -> str:
        try:
            return self.log.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""


def chat_payload(
    thread: str, message: str = "你好，请用一句话回答：1+1 等于几？"
) -> dict[str, Any]:
    return {"thread_id": thread, "message": message}


def stream_status(
    url: str, headers: dict[str, str], payload: dict[str, Any], read_body: bool = False
) -> tuple[int, dict[str, str], str, bytes]:
    """发一次 SSE 请求，只取状态码/头（可选读第一块），立刻断开，不陪模型跑完。"""
    with httpx.stream(
        "POST",
        f"{url}/chat/conversation",
        json=payload,
        headers=headers,
        timeout=httpx.Timeout(connect=5.0, read=120.0, write=10.0, pool=5.0),
    ) as resp:
        status = resp.status_code
        hdrs = dict(resp.headers)
        body = b""
        if read_body and status == 200:
            try:
                for chunk in resp.iter_bytes():
                    body += chunk
                    if len(body) > 4096:
                        break
            except Exception:  # noqa: BLE001 - 只取证据，不求读完
                pass
        return status, hdrs, resp.headers.get("content-type", ""), body


# ── A1 默认关闭 ──────────────────────────────────────────────────────


def c001_gates() -> tuple[bool, str]:
    """A1a：默认关（ENABLE_AUTH 未设）时既有测试口径不变。"""
    env = base_env()
    proc = run([sys.executable, "-m", "pytest", "-q"], env=env, timeout=900)
    tail = (proc.stdout.strip().splitlines() or [""])[-1]
    ok_230 = proc.returncode == 0 and re.search(r"\b230 passed\b", tail) is not None
    collect = run([sys.executable, "-m", "pytest", "--collect-only", "-q"], env=env, timeout=600)
    ctail = (collect.stdout.strip().splitlines() or [""])[-1]
    ok_collect = "234/238" in ctail
    detail = f"pytest: {tail}；collect: {ctail}"
    return ok_230 and ok_collect, detail


def c002_e2e_no_key() -> tuple[bool, str]:
    """A1b：默认关 + stub 后端，e2e_flow 不带 key 全绿。"""
    with Backend("e2e_nokey", base_env(**E2E_FLAGS)) as srv:
        proc = run(
            [sys.executable, "scripts/e2e_flow.py", "--api", srv.url],
            env={**base_env(), "DEEP_RESEARCH_BACKEND": "stub"},
            timeout=1200,
        )
        out = proc.stdout
        m = re.search(r"E2E: (\d+) passed, (\d+) failed, (\d+) skipped", out)
        counts = tuple(int(x) for x in m.groups()) if m else (0, 0, 0)
        rows = [
            line for line in out.splitlines() if "->" in line and ("PASS" in line or "FAIL" in line)
        ]
        ok = proc.returncode == 0 and counts[1] == 0 and counts[0] >= 4
        detail = (
            f"exit={proc.returncode}；{counts[0]} passed/{counts[1]} failed/{counts[2]} skipped；"
            + (
                "；".join(rows)
                if rows
                else out.strip().splitlines()[-1]
                if out.strip()
                else "无输出"
            )
        )
        return ok, detail


def c003_evals_no_key() -> tuple[bool, str]:
    """A1c：默认关，evals.run --limit 1 不带 key 能跑完。"""
    with Backend("eval_nokey", base_env(**EVAL_A_FLAGS)) as srv:
        proc = run(
            [
                sys.executable,
                "-m",
                "evals.run",
                "--use-running-backend",
                "--base-url",
                srv.url,
                "--configs",
                "A",
                "--limit",
                "1",
            ],
            env=base_env(),
            timeout=1200,
        )
        out = proc.stdout
        score = re.search(r"\[1/1\].*score=([\d.]+)", out)
        ok = proc.returncode == 0 and score is not None
        detail = f"exit={proc.returncode}；score={'有' if score else '无'}；" + (
            out.strip().splitlines()[-1][:160] if out.strip() else "无输出"
        )
        return ok, detail


# ── A2~A5 开启鉴权 ───────────────────────────────────────────────────


def _find_key_like(text: str) -> list[str]:
    """响应/日志里出现的本轮 key 或 key 前缀片段（用来判"回显"）。"""
    found = [key for key in (KEY_A, KEY_B) if key in text]
    # 也拦"回显了映射表里的其它 key"：本轮 key 都以 tsk-<RUN> 开头
    if f"tsk-{RUN}" in text and f"tsk-{RUN}" not in found:
        found.append(f"tsk-{RUN}*")
    return found


def c004_401() -> tuple[bool, str]:
    """A2：无 key / 错 key -> 401，且响应不回显任何合法 key。"""
    key_map = f"{KEY_A}:tenantA-{RUN},{KEY_B}:tenantB-{RUN}"
    with Backend("auth401", base_env(ENABLE_AUTH="true", API_KEY_MAP=key_map)) as srv:
        no_key = httpx.post(
            f"{srv.url}/chat/conversation",
            json=chat_payload(f"tsec2-nokey-{RUN}"),
            timeout=10.0,
        )
        bad = httpx.post(
            f"{srv.url}/chat/conversation",
            json=chat_payload(f"tsec2-badkey-{RUN}"),
            headers={HEADER: f"tsk-bogus-{RUN}"},
            timeout=10.0,
        )
        leaks = _find_key_like(no_key.text) + _find_key_like(bad.text)
        ok = no_key.status_code == 401 and bad.status_code == 401 and not leaks
        detail = (
            f"无 key -> {no_key.status_code}；错 key -> {bad.status_code}；"
            f"响应回显=[{', '.join(leaks)}]；"
            f"detail={no_key.json().get('detail', '') if no_key.status_code == 401 else no_key.text[:80]}"
        )
        return bool(ok), detail


def c005_sse() -> tuple[bool, str]:
    """A3：正确 key -> 200 且 text/event-stream。"""
    key_map = f"{KEY_A}:tenantA-{RUN}"
    with Backend("auth_sse", base_env(ENABLE_AUTH="true", API_KEY_MAP=key_map, **E2E_FLAGS)) as srv:
        status, hdrs, ctype, body = stream_status(
            srv.url, {HEADER: KEY_A}, chat_payload(f"tsec2-sse-{RUN}"), read_body=True
        )
        has_frame = b"data:" in body or b"event:" in body
        ok = status == 200 and "text/event-stream" in ctype.lower() and has_frame
        detail = (
            f"HTTP {status}；content-type={ctype or '(无)'}；"
            f"首块 {len(body)}B，含 data 帧={has_frame}；"
            f"retry-after={'有' if 'retry-after' in hdrs else '无'}"
        )
        return ok, detail


def c006_rate_limit() -> tuple[bool, str]:
    """A4：RATE_LIMIT_PER_MINUTE=2，同一 key 第 3 次 -> 429 + Retry-After。"""
    key_map = f"{KEY_B}:tenantRate-{RUN}"
    with Backend(
        "auth_rate",
        base_env(
            ENABLE_AUTH="true", API_KEY_MAP=key_map, RATE_LIMIT_PER_MINUTE="2", **EVAL_A_FLAGS
        ),
    ) as srv:
        statuses: list[int] = []
        retry_after = ""
        # 固定窗口按分钟切：贴边起跑会把 3 次拆到两个窗口，先避开边界
        _avoid_minute_boundary()
        for index in range(3):
            status, hdrs, _ctype, _body = stream_status(
                srv.url, {HEADER: KEY_B}, chat_payload(f"tsec2-rate-{RUN}-{index}")
            )
            statuses.append(status)
            if index == 2:
                retry_after = hdrs.get("retry-after", "")
        ok_retry = retry_after.isdigit() and 1 <= int(retry_after) <= 60
        ok = statuses[:2] == [200, 200] and statuses[2] == 429 and ok_retry
        detail = (
            f"3 次状态码={statuses}；第 3 次 retry-after={retry_after or '(缺失)'}；"
            "限流键 rl:tenantRate-…:{minute}（固定窗口）"
        )
        return ok, detail


def c007_exempt() -> tuple[bool, str]:
    """A5：/health 与 /metrics 不带 key 也 200（鉴权与限流都豁免）。"""
    key_map = f"{KEY_A}:tenantA-{RUN}"
    with Backend(
        "auth_exempt",
        base_env(ENABLE_AUTH="true", API_KEY_MAP=key_map, RATE_LIMIT_PER_MINUTE="2"),
    ) as srv:
        # 先把该 tenant 的限流额度打满（2/分钟 -> 第 3 次必 429），证明豁免不是"额度还没用完"
        for _ in range(3):
            stream_status(srv.url, {HEADER: KEY_A}, chat_payload(f"tsec2-exempt-{RUN}"))
        health = httpx.get(f"{srv.url}/health", timeout=10.0)
        metrics = httpx.get(f"{srv.url}/metrics", timeout=10.0)
        ok = health.status_code == 200 and metrics.status_code == 200
        detail = (
            f"无 key：/health -> {health.status_code}、/metrics -> {metrics.status_code}"
            f"（同分钟同 tenant 业务口已打满 3 次，豁免不受限流影响）；"
            f"metrics 含 fallback 计数={'agent_model_fallbacks_total' in metrics.text}"
        )
        return ok, detail


def c008_bad_config() -> tuple[bool, str]:
    """A6：开启鉴权但 API_KEY_MAP 为空 -> 启动即失败，错误信息含配置示例。"""
    if port_open():
        return False, f"端口 {PORT} 被占用，无法做启动失败用例"
    log = TMP / f"tsec2_badconfig_{os.getpid()}_{RUN}.log"
    LOGS.append(log)
    env = base_env(ENABLE_AUTH="true", API_KEY_MAP="")
    with open(log, "wb") as fh:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "api_main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(PORT),
            ],
            cwd=str(REPO),
            env=env,
            stdout=fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            returncode = proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), 9)
            proc.wait(timeout=10)
            wait_port_free()
            return False, "90s 内进程未退出（应为启动即失败）"
    text = log.read_text(encoding="utf-8", errors="replace")
    has_example = "API_KEY_MAP=" in text and "key1:tenantA" in text
    ok = returncode != 0 and has_example and not port_open()
    detail = f"exit={returncode}；含配置示例={has_example}；端口未占={not port_open()}；末行=" + (
        text.strip().splitlines()[-1][:140] if text.strip() else ""
    )
    return ok, detail


# ── A7 客户端带 key ──────────────────────────────────────────────────


def c009_clients_with_key() -> tuple[bool, str]:
    """A7：开启鉴权后，e2e_flow --api-key 全绿；evals.run --api-key --limit 1 跑完。"""
    key_map = f"{KEY_A}:tenantA-{RUN}"
    with Backend(
        "auth_e2e_client",
        base_env(ENABLE_AUTH="true", API_KEY_MAP=key_map, RATE_LIMIT_PER_MINUTE="600", **E2E_FLAGS),
    ) as srv:
        e2e = run(
            [sys.executable, "scripts/e2e_flow.py", "--api", srv.url, "--api-key", KEY_A],
            env={**base_env(), "DEEP_RESEARCH_BACKEND": "stub"},
            timeout=1200,
        )
        match = re.search(r"E2E: (\d+) passed, (\d+) failed, (\d+) skipped", e2e.stdout)
        counts = tuple(int(x) for x in match.groups()) if match else (0, 0, 0)
        e2e_ok = e2e.returncode == 0 and counts[1] == 0 and counts[0] >= 4

    # 评测按 config A 的开关另起一个实例（与 evals/configs.py 的口径一致）
    with Backend(
        "auth_eval_client",
        base_env(
            ENABLE_AUTH="true", API_KEY_MAP=key_map, RATE_LIMIT_PER_MINUTE="600", **EVAL_A_FLAGS
        ),
    ) as srv:
        evals = run(
            [
                sys.executable,
                "-m",
                "evals.run",
                "--use-running-backend",
                "--base-url",
                srv.url,
                "--api-key",
                KEY_A,
                "--configs",
                "A",
                "--limit",
                "1",
            ],
            env=base_env(),
            timeout=1200,
        )
        score = re.search(r"\[1/1\].*score=([\d.]+)", evals.stdout)
        evals_ok = evals.returncode == 0 and score is not None

    ok = e2e_ok and evals_ok
    detail = (
        f"e2e: exit={e2e.returncode} {counts[0]} passed/{counts[1]} failed/{counts[2]} skipped；"
        f"evals: exit={evals.returncode} score={score.group(1) if score else '无'}"
    )
    return ok, detail


# ── B1/B2 安全 ───────────────────────────────────────────────────────


def _call_spans(text: str, name: str) -> list[tuple[int, str]]:
    """返回 `name(...)` 的 (起始偏移, 整段括号内容)，用于判断某关键字是否在构造式内。"""
    spans: list[tuple[int, str]] = []
    for match in re.finditer(re.escape(name) + r"\(", text):
        depth = 1
        index = match.end()
        while depth and index < len(text):
            if text[index] == "(":
                depth += 1
            elif text[index] == ")":
                depth -= 1
            index += 1
        spans.append((match.start(), text[match.start() : index]))
    return spans


def _check_b1_judge_key() -> tuple[bool, str]:
    """B1：`default_headers` 只允许出现在后端请求，不允许出现在 OpenAI/DashScope 客户端构造里。"""
    source = (REPO / "evals" / "run.py").read_text(encoding="utf-8")
    grep = git("grep", "-n", "default_headers", "--", "evals/run.py").strip()
    offenders: list[str] = []
    for start, span in _call_spans(source, "OpenAI"):
        if "default_headers" in span:
            line = source[:start].count("\n") + 1
            offenders.append(f"evals/run.py:{line} OpenAI(...) 内含 default_headers")
    backend_ok = "backend_headers" in source and "headers=backend_headers" in source
    ok = not offenders and backend_ok
    detail = (
        f"B1 grep: {grep or '(无 default_headers)'}；裁判客户端违规={offenders or '无'}；"
        f"后端请求走 backend_headers={backend_ok}"
    )
    return ok, detail


def _check_b2_no_key_leak() -> tuple[bool, str]:
    """B2：401/429/200 与全部临时后端日志里都不出现任何 key 原文。"""
    aliyun = _env_value("ALIYUN_QWEN_API_KEY")
    key_map = f"{KEY_A}:tenantA-{RUN},{KEY_B}:tenantB-{RUN}"
    leaks: list[str] = []
    with Backend(
        "auth_leak",
        base_env(
            ENABLE_AUTH="true", API_KEY_MAP=key_map, RATE_LIMIT_PER_MINUTE="1", **EVAL_A_FLAGS
        ),
    ) as srv:
        bodies = [
            httpx.post(
                f"{srv.url}/chat/conversation",
                json=chat_payload(f"tsec2-leak-{RUN}"),
                timeout=10.0,
            ).text,
            httpx.post(
                f"{srv.url}/chat/conversation",
                json=chat_payload(f"tsec2-leak-{RUN}"),
                headers={HEADER: f"tsk-bogus-{RUN}"},
                timeout=10.0,
            ).text,
        ]
        for index in range(2):
            status, _hdrs, _ctype, raw_body = stream_status(
                srv.url, {HEADER: KEY_B}, chat_payload(f"tsec2-leak-{RUN}-{index}"), read_body=True
            )
            bodies.append(raw_body.decode("utf-8", "replace"))
            if status == 429:
                break
        # 本轮所有临时后端（含 A2~A7 的实例）的日志一起扫，不只扫这一个
        log_text = "\n".join(_read_log(path) for path in {srv.log, *LOGS})

    for key in (KEY_A, KEY_B, f"tsk-bogus-{RUN}"):
        if key in log_text:
            leaks.append(f"服务端日志含 key {key[:12]}…")
    if aliyun and aliyun in log_text:
        leaks.append("服务端日志含 ALIYUN_QWEN_API_KEY 原文")
    for index, payload_text in enumerate(bodies):
        for key in (KEY_A, KEY_B):
            if key in payload_text:
                leaks.append(f"响应体#{index} 回显 key {key[:12]}…")
    detail = f"B2 泄漏={leaks or '无'}；日志 {len(set(LOGS))} 份已扫描"
    return not leaks, detail


def c010_no_key_to_judge() -> tuple[bool, str]:
    """B1 裁判客户端不带内部 key；B2 日志/异常不打印 key 原文。"""
    b1_ok, b1_detail = _check_b1_judge_key()
    b2_ok, b2_detail = _check_b2_no_key_leak()
    return b1_ok and b2_ok, f"{b1_detail}；{b2_detail}"


def _read_log(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _env_value(name: str) -> str:
    """从仓库 `.env` 读一个值（只用于比对泄漏，任何情况下都不打印）。"""
    try:
        for line in (REPO / ".env").read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == name:
                return value.strip().strip('"').strip("'")
    except OSError:
        return ""
    return ""


def c011_security_doc() -> tuple[bool, str]:
    """B3：docs/security.md「鉴权与限流」写清默认关原因 / 401·429 / 豁免 / 已知边界。"""
    text = SECURITY_DOC.read_text(encoding="utf-8")
    start = text.find("鉴权与限流")
    section = text[start:] if start >= 0 else ""
    required = {
        "默认关闭原因": ("默认关闭", "零破坏性"),
        "401 语义": ("401", "缺少 X-API-Key"),
        "429 语义": ("429", "Retry-After"),
        "health/metrics 豁免": ("/health", "/metrics", "豁免"),
        "固定窗口非令牌桶": ("固定窗口", "令牌桶"),
        "无 tenant 配额": ("配额", "tenant"),
        "无审计日志": ("审计日志",),
    }
    missing = [name for name, tokens in required.items() if not all(t in section for t in tokens)]
    ok = bool(section) and not missing
    detail = f"小节长度={len(section)} 字；缺失项={missing or '无'}"
    return ok, detail


# ── C1~C4 不变量与记录 ───────────────────────────────────────────────


def c012_invariants_and_records() -> tuple[bool, str]:
    """C1 metrics 标签未变；C2 baseline 零改动；C3 台账本窗口写；C4 OI-LOCK-001 已登记。"""
    problems: list[str] = []
    notes: list[str] = []

    # C1：metrics.py 只允许新增行，agent_model_fallbacks_total 标签逐字不变
    diff = git("diff", "--unified=0", f"{BASE_COMMIT}..HEAD", "--", METRICS_FILE)
    removed = [
        line for line in diff.splitlines() if line.startswith("-") and not line.startswith("---")
    ]
    if removed:
        problems.append(f"C1 metrics.py 有删除行 {len(removed)} 条")
    old = git("show", f"{BASE_COMMIT}:{METRICS_FILE}")
    new = (REPO / METRICS_FILE).read_text(encoding="utf-8")
    label_old = [line.strip() for line in old.splitlines() if "agent_model_fallbacks_total" in line]
    label_new = [line.strip() for line in new.splitlines() if "agent_model_fallbacks_total" in line]
    if not label_old or label_old != label_new:
        problems.append("C1 agent_model_fallbacks_total 定义/标签发生变化")
    notes.append(f"C1 删除行={len(removed)}、标签行一致={label_old == label_new}")

    # C2：docs/baseline.md 零改动（含工作区）
    baseline_diff = git("diff", f"{BASE_COMMIT}..HEAD", "--", BASELINE_FILE).strip()
    baseline_dirty = git("status", "--porcelain", "--", BASELINE_FILE).strip()
    if baseline_diff or baseline_dirty:
        problems.append("C2 docs/baseline.md 有改动")
    notes.append(f"C2 baseline diff={len(baseline_diff.splitlines())} 行")

    # 契约与 CI 门禁同属不变量（开工前确认 4）
    guard = git("diff", f"{BASE_COMMIT}..HEAD", "--", "docs/contracts/", ".github/workflows/ci.yml")
    if guard.strip():
        problems.append("契约 docs/contracts/ 或 ci.yml 有改动")
    notes.append(f"契约/CI diff={len(guard.strip().splitlines())} 行")

    # C3：台账里本卡行由本窗口写；开发窗口若有写入按 D18 保留 + 标注自检
    rows = _ledger_rows()
    mine = [row for row in rows if row and row[0].startswith("TSEC2-")]
    expected = {f"TSEC2-{index:03d}" for index in range(1, 13)}
    got = {row[0] for row in mine}
    if got != expected:
        problems.append(
            f"C3 台账 TSEC2 行不完整：缺 {sorted(expected - got)}、多 {sorted(got - expected)}"
        )
    bad_shape = [row[0] for row in mine if len(row) != 15]
    if bad_shape:
        problems.append(f"C3 台账列数不是 15：{bad_shape}")
    other_window = [row[0] for row in mine if not row[12].startswith("test-C")]
    dev_rows = [row[0] for row in mine if row[12].startswith("dev")]
    unmarked = [row[0] for row in mine if row[12].startswith("dev") and "自检" not in row[13]]
    if other_window and not dev_rows:
        problems.append(f"C3 台账 TSEC2 行 run_by 非本窗口：{other_window}")
    if unmarked:
        problems.append(f"C3 开发窗口写入未按 D18 标注自检：{unmarked}")
    notes.append(f"C3 本卡行={len(mine)}（run_by=test-C {len(mine) - len(other_window)} 条）")

    # C4：OI-LOCK-001（锁 TTL 600s 与长任务不匹配）已登记
    ledger_text = LEDGER.read_text(encoding="gb18030")
    oi_in_ledger = "OI-LOCK-001" in ledger_text
    handoff = HANDOFF.read_text(encoding="utf-8")
    oi_in_handoff = "OI-LOCK-001" in handoff
    lock_evidence = "timeout=600" in handoff or "锁 TTL 600" in handoff or "lock TTL 600" in handoff
    if not (oi_in_ledger and lock_evidence):
        problems.append(
            f"C4 OI-LOCK-001 未登记（台账={oi_in_ledger}、交接单编号={oi_in_handoff}、锁 TTL 证据={lock_evidence}）"
        )
    notes.append(f"C4 OI-LOCK-001 台账={oi_in_ledger}、交接单现象={lock_evidence}")

    return not problems, "；".join(problems) if problems else "；".join(notes)


def _ledger_rows() -> list[list[str]]:
    if not LEDGER.exists():
        return []
    text = LEDGER.read_bytes().decode("gb18030")
    return list(csv.reader(io.StringIO(text)))


# ── 调度 ─────────────────────────────────────────────────────────────

CHECKS: list[tuple[str, str, Callable[[], tuple[bool, str]]]] = [
    ("TSEC2-001", "A1a 默认关 pytest 230 + collect 234/238", c001_gates),
    ("TSEC2-002", "A1b 默认关 e2e_flow（stub）不带 key 全绿", c002_e2e_no_key),
    ("TSEC2-003", "A1c 默认关 evals.run --limit 1 不带 key", c003_evals_no_key),
    ("TSEC2-004", "A2 无 key/错 key -> 401 且不回显合法 key", c004_401),
    ("TSEC2-005", "A3 正确 key -> 200 + text/event-stream", c005_sse),
    ("TSEC2-006", "A4 限流 2/分钟：第 3 次 429 + Retry-After", c006_rate_limit),
    ("TSEC2-007", "A5 /health、/metrics 豁免鉴权与限流", c007_exempt),
    ("TSEC2-008", "A6 API_KEY_MAP 空 -> 启动失败且含配置示例", c008_bad_config),
    ("TSEC2-009", "A7 e2e --api-key 全绿 + evals --api-key 跑完", c009_clients_with_key),
    ("TSEC2-010", "B1+B2 裁判客户端不带内部 key、日志不泄 key", c010_no_key_to_judge),
    ("TSEC2-011", "B3 docs/security.md 鉴权与限流四要素", c011_security_doc),
    ("TSEC2-012", "C1~C4 不变量（metrics/baseline/台账/OI）", c012_invariants_and_records),
]

SKIP_GATES = {"TSEC2-001"}
SKIP_LIVE = {"TSEC2-002", "TSEC2-003", "TSEC2-005", "TSEC2-006", "TSEC2-009"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TSEC2 鉴权 + 限流：测试窗口独立验收")
    parser.add_argument(
        "--only", default="", help="只跑指定用例（逗号分隔，如 TSEC2-010,TSEC2-012）"
    )
    parser.add_argument("--skip-gates", action="store_true", help="跳过 pytest / collect")
    parser.add_argument("--skip-live", action="store_true", help="跳过需要模型/DB/Redis 的用例")
    args = parser.parse_args(argv)

    only = {item.strip() for item in args.only.split(",") if item.strip()}
    print(f"TSEC2 独立验收 · REPO={REPO} · HEAD={git('rev-parse', '--short', 'HEAD').strip()}")
    print(f"临时后端端口={PORT} · RUN={RUN} · 基线提交={BASE_COMMIT}", flush=True)

    expired: list[str] = []
    for case_id, title, func in CHECKS:
        if only and case_id not in only:
            continue
        if args.skip_gates and case_id in SKIP_GATES:
            record(case_id, title, False, "按 --skip-gates 跳过", skipped=True)
            continue
        if args.skip_live and case_id in SKIP_LIVE:
            record(case_id, title, False, "按 --skip-live 跳过", skipped=True)
            continue
        started = time.monotonic()
        try:
            ok, detail = func()
        except Exception as exc:  # noqa: BLE001 - 单条异常不拖垮整轮
            ok, detail = False, f"异常：{type(exc).__name__}: {exc}"
            # 用例失败时兜底收尸，避免下一轮 8211 被占
            wait_port_free()
        record(case_id, title, ok, f"{detail}（{time.monotonic() - started:.1f}s）")

    passed = sum(1 for _, _, verdict, _ed in RESULTS if verdict == PASS)
    failed = sum(1 for _, _, verdict, _ed in RESULTS if verdict == FAIL)
    skipped = sum(1 for _, _, verdict, _ed in RESULTS if verdict == SKIP)
    print(f"\nTSEC2: {passed} passed, {failed} failed, {skipped} skipped")

    if port_open():
        print(f"[FAIL] 端口 {PORT} 结束时仍被占用")
        expired.append("port")

    return 0 if failed == 0 and not expired else 1


if __name__ == "__main__":
    raise SystemExit(main())
