#!/usr/bin/env python
"""TSEC2 鉴权 + 限流（最小版）—— 开发窗口自检脚本（不写台账、不被 pytest 收集）。

用法（仓库根目录）：

    poetry run python "tests/test_agent_cases/TSEC2-鉴权限流/tsec2_devcheck.py"
    poetry run python "tests/test_agent_cases/TSEC2-鉴权限流/tsec2_devcheck.py" --with-gates

覆盖：

    A1  默认关闭：require_api_key 返回 "default"，且把 Redis 客户端换成"一碰就炸"也不报错
    A2  默认关闭：rate_limit 直接放行，零 Redis 调用
    A3  API_KEY_MAP 解析：空格 / 坏段跳过，key 不进日志
    A4  开启 + 缺失 / 错 key -> 401（HTTPException 401），正确 key -> tenant
    A5  开启 + API_KEY_MAP 为空 -> validate_auth_config 抛 RuntimeError 且含配置示例
    A6  开启 + 限流 2/分钟：假 Redis 下第 3 次 429 且带 Retry-After
    A7  路由依赖：/health、/metrics、/demo/tools、/chat/stream 无依赖；
        会话主链路 2 条 + /tasks/* 4 条挂 rate_limit
    B1  docs/contracts 与 ci.yml 的 git diff 为空
    B2  agent/observability/metrics.py 的 git diff 为空（标签未动）
    B3  客户端适配：frontend/app.py 有 API_KEY + X-API-Key；e2e/evals 有 --api-key
    B4  docs/security.md 有「鉴权与限流」小节与四条已知边界
    G*  仅 --with-gates：pytest 230 passed / collect 234-238 / lint-imports 3 kept / schema MATCH

退出码：0 = 全部通过；1 = 至少一项失败。

为什么不是 `test_*.py`：会被 pytest 收集，改变 `--collect-only` 计数，
让 `docs/baseline.md §2` 冻结的 nodeids 哈希失效（见 tests/test_agent_cases/README.md）。
"""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from fastapi import HTTPException  # noqa: E402

from agent.adapters.api import auth  # noqa: E402
from config import settings  # noqa: E402

PASS = "[PASS]"
FAIL = "[FAIL]"
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"{PASS if ok else FAIL} {name}" + (f" —— {detail}" if detail else ""))


def _reset_auth(enable: bool, key_map: str, limit: int = 60) -> None:
    """改运行时配置并清掉解析缓存（自检专用，不改 .env）。"""
    settings.ENABLE_AUTH = enable
    settings.API_KEY_MAP = key_map
    settings.RATE_LIMIT_PER_MINUTE = limit
    auth._key_map_cache = None


class _BoomRedis:
    """任何访问都爆炸：用来证明'默认关闭时零 Redis 调用'。"""

    def pipeline(self, *a: Any, **k: Any) -> Any:
        raise AssertionError("默认关闭时不应访问 Redis")

    def __getattr__(self, item: str) -> Any:
        raise AssertionError(f"默认关闭时不应访问 Redis（{item}）")


class _FakePipe:
    """把 INCR / EXPIRE 在内存里执行一遍，形状与 redis.asyncio 的 pipeline 一致。"""

    def __init__(self, store: dict[str, int], expires: list[tuple[str, int]]) -> None:
        self._store = store
        self._expires = expires
        self._ops: list[tuple[str, str, int | None]] = []

    async def __aenter__(self) -> _FakePipe:
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False

    def incr(self, key: str) -> None:
        self._ops.append(("incr", key, None))

    def expire(self, key: str, ttl: int) -> None:
        self._ops.append(("expire", key, ttl))

    async def execute(self) -> list[Any]:
        out: list[Any] = []
        for op, key, ttl in self._ops:
            if op == "incr":
                self._store[key] = self._store.get(key, 0) + 1
                out.append(self._store[key])
            else:
                if ttl is not None:
                    self._expires.append((key, ttl))
                out.append(True)
        return out


def _boom_factory() -> Any:
    """把 auth._redis_client 换成一碰就炸的假客户端（返回 Any 以兼容 Redis 类型）。"""
    return _BoomRedis()


class _FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, int] = {}
        self.expires: list[tuple[str, int]] = []

    def pipeline(self, transaction: bool = True) -> _FakePipe:
        return _FakePipe(self.store, self.expires)


def _call_rate_limit(tenant: str) -> HTTPException | None:
    try:
        asyncio.run(auth.rate_limit(tenant))
    except HTTPException as exc:  # 预期：429
        return exc
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TSEC2 鉴权/限流开发自检")
    parser.add_argument("--with-gates", action="store_true", help="额外跑 pytest / schema 等门禁")
    args = parser.parse_args(argv)

    original = (settings.ENABLE_AUTH, settings.API_KEY_MAP, settings.RATE_LIMIT_PER_MINUTE)
    original_redis = auth._redis_client
    try:
        # ── A1 / A2：默认关闭零行为变化 ──
        _reset_auth(False, "")
        auth._redis_client = _boom_factory  # type: ignore[assignment]
        check(
            "A1 默认关 require_api_key -> default（不碰 Redis）",
            auth.require_api_key(None) == "default",
        )
        try:
            got = asyncio.run(auth.rate_limit("default"))
            check("A2 默认关 rate_limit 直接放行（零 Redis）", got == "default")
        except AssertionError as exc:
            check("A2 默认关 rate_limit 直接放行（零 Redis）", False, str(exc))

        # ── A3：映射解析 ──
        mapping = auth._parse_key_map(" k1 : tA , broken , k2:tB , :tC , k3: ")
        check(
            "A3 映射解析（空格/坏段）",
            mapping == {"k1": "tA", "k2": "tB"},
            f"{mapping}",
        )

        # ── A4：401 语义 ──
        _reset_auth(True, "k1:tenantA,k2:tenantB")
        missing = None
        try:
            auth.require_api_key(None)
        except HTTPException as exc:
            missing = exc
        check(
            "A4a 开 + 无 key -> 401 且不回显合法 key",
            missing is not None
            and missing.status_code == 401
            and "k1" not in str(missing.detail)
            and "tenantA" not in str(missing.detail),
            getattr(missing, "detail", ""),
        )
        wrong = None
        try:
            auth.require_api_key("nope")
        except HTTPException as exc:
            wrong = exc
        check(
            "A4b 开 + 错 key -> 401",
            wrong is not None and wrong.status_code == 401,
            getattr(wrong, "detail", ""),
        )
        check("A4c 开 + 正确 key -> tenant", auth.require_api_key("k2") == "tenantB")

        # ── A5：空映射启动即失败 ──
        _reset_auth(True, "")
        failed = None
        try:
            auth.validate_auth_config()
        except RuntimeError as exc:
            failed = exc
        check(
            "A5 开 + API_KEY_MAP 空 -> 启动失败且给出配置示例",
            failed is not None and "API_KEY_MAP" in str(failed) and "key1:tenantA" in str(failed),
        )

        # ── A6：固定窗口限流 2/分钟 ──
        _reset_auth(True, "k1:tenantA", limit=2)
        fake = _FakeRedis()

        def _fake_factory() -> Any:
            return fake

        auth._redis_client = _fake_factory  # type: ignore[assignment]
        first = _call_rate_limit("tenantA")
        second = _call_rate_limit("tenantA")
        third = _call_rate_limit("tenantA")
        check(
            "A6a 前两次放行",
            first is None and second is None,
            f"keys={list(fake.store)}",
        )
        check(
            "A6b 第 3 次 429",
            third is not None and third.status_code == 429,
            getattr(third, "detail", ""),
        )
        retry_after = (third.headers or {}).get("Retry-After") if third else None
        check(
            "A6c 429 带 Retry-After（1~60 秒）",
            retry_after is not None and 1 <= int(retry_after) <= 60,
            f"Retry-After={retry_after}",
        )
        check(
            "A6d 限流键形状 rl:{tenant}:{minute}",
            all(k.startswith("rl:tenantA:") and k.split(":")[-1].isdigit() for k in fake.store),
            f"{list(fake.store)}",
        )
    finally:
        settings.ENABLE_AUTH, settings.API_KEY_MAP, settings.RATE_LIMIT_PER_MINUTE = original
        auth._key_map_cache = None
        auth._redis_client = original_redis  # type: ignore[assignment]

    # ── A7：路由依赖 ──
    import api_main

    deps: dict[str, list[str]] = {}
    for route in api_main.app.routes:
        dep = getattr(route, "dependant", None)
        if dep is None:
            continue
        deps[str(getattr(route, "path", ""))] = [
            getattr(d.call, "__name__", "") for d in dep.dependencies
        ]
    guarded = [
        "/chat/conversation",
        "/chat/conversation/{thread_id}/resume",
        "/tasks/conversation",
        "/tasks/{task_id}/status",
        "/tasks/{task_id}/result",
        "/tasks/{task_id}/cancel",
    ]
    check(
        "A7a 六条业务路由挂 rate_limit",
        all("rate_limit" in deps.get(path, []) for path in guarded),
        f"{[(p, deps.get(p)) for p in guarded]}",
    )
    exempt = ["/health", "/metrics", "/demo/tools", "/chat/stream"]
    check(
        "A7b /health /metrics /demo/tools /chat/stream 无依赖",
        all(not deps.get(path) for path in exempt),
        f"{[(p, deps.get(p)) for p in exempt]}",
    )

    # ── B1/B2：未改动区 ──
    contracted = subprocess.run(
        ["git", "diff", "--stat", "--", "docs/contracts/", ".github/workflows/ci.yml"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    check(
        "B1 docs/contracts 与 ci.yml 无改动",
        contracted.stdout.strip() == "",
        contracted.stdout.strip(),
    )

    metrics_diff = subprocess.run(
        ["git", "diff", "--", "agent/observability/metrics.py"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    check(
        "B2 metrics.py 无改动（agent_model_fallbacks_total 标签不变）",
        metrics_diff.stdout.strip() == "",
    )

    # ── B3：客户端适配 ──
    frontend = (REPO / "frontend" / "app.py").read_text(encoding="utf-8")
    e2e = (REPO / "scripts" / "e2e_flow.py").read_text(encoding="utf-8")
    evals = (REPO / "evals" / "run.py").read_text(encoding="utf-8")
    check(
        "B3a frontend 有 API_KEY，且无值不发空头",
        'os.getenv("API_KEY"' in frontend
        and '{"X-API-Key": API_KEY} if API_KEY else {}' in frontend,
    )
    check(
        "B3b e2e_flow 有 --api-key 且默认 None 不发头",
        '"--api-key"' in e2e and '"X-API-Key": _API_KEY} if _API_KEY else {}' in e2e,
    )
    check(
        "B3c evals 有 --api-key 且默认 None 不发头",
        '"--api-key"' in evals
        and '"X-API-Key": args.api_key} if args.api_key else {}' in evals
        and 'default_headers={"X-API-Key": args.api_key} if args.api_key else None' in evals,
    )

    # ── B4：文档 ──
    security = (REPO / "docs" / "security.md").read_text(encoding="utf-8")
    need = ["鉴权与限流", "为什么默认关闭", "401 / 429", "/health", "固定窗口", "审计日志"]
    check("B4 security.md 覆盖四项约定", all(n in security for n in need))

    # ── 门禁（可选） ──
    if args.with_gates:
        pytest_run = subprocess.run(
            ["poetry", "run", "pytest", "-q"], cwd=REPO, capture_output=True, text=True
        )
        last = (pytest_run.stdout or "").strip().splitlines()[-1:] or [""]
        check("G1 pytest 230 passed", "230 passed" in last[0], last[0])

        collect = subprocess.run(
            ["poetry", "run", "pytest", "--collect-only", "-q"],
            cwd=REPO,
            capture_output=True,
            text=True,
        )
        tail = (collect.stdout or "").strip().splitlines()[-1:] or [""]
        check("G2 collect 234/238", "234/238" in tail[0], tail[0])

        lint = subprocess.run(
            ["poetry", "run", "lint-imports"], cwd=REPO, capture_output=True, text=True
        )
        check("G3 lint-imports 3 kept", "3 kept, 0 broken" in lint.stdout)

        schema = subprocess.run(
            ["poetry", "run", "python", "scripts/smoke_tools_schema.py"],
            cwd=REPO,
            capture_output=True,
            text=True,
        )
        check("G4 schema MATCH", "MATCH" in schema.stdout)

    passed_n = sum(1 for _, ok, _ in results if ok)
    failed_n = len(results) - passed_n
    print()
    print(f"RESULT: {passed_n} passed, {failed_n} failed")
    return 0 if failed_n == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
