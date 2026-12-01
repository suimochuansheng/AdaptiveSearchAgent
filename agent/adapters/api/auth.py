"""API Key 鉴权 + 按 tenant 的固定窗口限流（TSEC2，最小版）。

**默认关闭**（`ENABLE_AUTH=False`）：`require_api_key` 直接返回 `"default"`，
不解析 `API_KEY_MAP`、不连 Redis、不改任何状态码——与改造前零行为差异。

开启后：

- `require_api_key`：缺 `X-API-Key` 或不在 `API_KEY_MAP` 里 -> 401。
  响应体只说"缺什么 / 为什么无效"，**不回显任何合法 key**（避免枚举）。
- `rate_limit`：Redis 固定窗口 `rl:{tenant}:{minute}`，`INCR` + `EXPIRE 60`；
  超过 `RATE_LIMIT_PER_MINUTE` -> 429 + `Retry-After`（秒）。
- `/health`、`/metrics` 不挂依赖，因此天然豁免鉴权与限流。

限流只做"按 key 的最低防线"：不是令牌桶、没有 tenant 配额隔离、不写审计日志
（边界见 `docs/security.md` §6.4）。
"""

from __future__ import annotations

import time
from typing import Annotated

from fastapi import Depends, Header, HTTPException
from redis import asyncio as aioredis

from config import settings
from src.utils.logger import get_logger

logger = get_logger()

#: 固定窗口长度（秒）：窗口编号 = `epoch_seconds // 60`
WINDOW_SECONDS = 60

_key_map_cache: dict[str, str] | None = None
_redis: aioredis.Redis | None = None
_redis_degrade_warned = False


# ── 配置解析与启动自检 ───────────────────────────────────────────────


def _parse_key_map(raw: str) -> dict[str, str]:
    """把 `"key1:tenantA,key2:tenantB"` 解成 `{key: tenant}`。

    空白段跳过；`key` 或 `tenant` 为空 / 缺冒号的段只 warning 一次并丢弃，
    **绝不把 key 本身写进日志**。
    """
    mapping: dict[str, str] = {}
    bad_chunks = 0
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        key, sep, tenant = chunk.partition(":")
        key, tenant = key.strip(), tenant.strip()
        if not sep or not key or not tenant:
            bad_chunks += 1
            continue
        mapping[key] = tenant
    if bad_chunks:
        logger.warning(
            "API_KEY_MAP 有 %s 个条目无法解析（应为 key:tenant），已跳过；合法条目数=%s",
            bad_chunks,
            len(mapping),
        )
    return mapping


def key_map() -> dict[str, str]:
    """解析后的 `{key: tenant}`（首次调用时解析，之后复用缓存）。"""
    global _key_map_cache
    if _key_map_cache is None:
        _key_map_cache = _parse_key_map(settings.API_KEY_MAP)
    return _key_map_cache


def validate_auth_config() -> None:
    """启动自检：`ENABLE_AUTH=True` 却没有任何可用 key 时直接失败。

    放在启动阶段而不是请求阶段，是为了"配置错了就别开门"：进程起不来，
    错误信息里带配置示例，照抄即可修好。
    """
    if not settings.ENABLE_AUTH:
        return
    if key_map():
        return
    raise RuntimeError(
        "ENABLE_AUTH=True 但 API_KEY_MAP 为空或格式不合法，服务拒绝启动。\n"
        '  配置方式（仓库根 .env）：API_KEY_MAP="key1:tenantA,key2:tenantB"\n'
        "  格式：逗号分隔的 key:tenant，key 与 tenant 都不能为空。\n"
        "  只想本地不带鉴权跑：把 ENABLE_AUTH 设为 false（或删掉这一行）。"
    )


# ── 鉴权依赖 ─────────────────────────────────────────────────────────


def require_api_key(x_api_key: str | None = Header(None)) -> str:
    """校验 `X-API-Key`，返回 tenant。

    开关关闭时**立即**返回 `"default"`：不读映射、不碰 Redis、不设状态码。
    开启后缺失与无效都返回 401，响应体不泄漏合法 key。
    """
    if not settings.ENABLE_AUTH:
        return "default"

    if not x_api_key:
        raise HTTPException(
            status_code=401,
            detail="缺少 X-API-Key 请求头：请携带有效的 X-API-Key（见服务端 API_KEY_MAP 配置）",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    tenant = key_map().get(x_api_key)
    if tenant is None:
        raise HTTPException(
            status_code=401,
            detail="X-API-Key 无效：未在该服务的 API_KEY_MAP 中登记",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return tenant


# ── 限流依赖 ─────────────────────────────────────────────────────────


def _redis_client() -> aioredis.Redis:
    """限流专用 Redis 连接（懒建；不复用 api_main 的客户端，避免循环导入）。"""
    global _redis
    if _redis is None:
        _redis = aioredis.from_url(settings.REDIS_URL, decode_responses=True)
    return _redis


async def rate_limit(tenant: Annotated[str, Depends(require_api_key)]) -> str:
    """按 tenant 的固定窗口限流；超限抛 429 + `Retry-After`（秒）。

    开关关闭时直接放行（不产生任何 Redis 调用）。Redis 不可用时降级为放行并
    warning 一次：鉴权已经过了，限流是增强项，不该把整个 API 拖死。
    """
    global _redis_degrade_warned

    if not settings.ENABLE_AUTH or settings.RATE_LIMIT_PER_MINUTE <= 0:
        return tenant

    now = time.time()
    bucket = f"rl:{tenant}:{int(now // WINDOW_SECONDS)}"

    try:
        async with _redis_client().pipeline(transaction=True) as pipe:
            pipe.incr(bucket)
            pipe.expire(bucket, WINDOW_SECONDS)
            count, _ = await pipe.execute()
    except Exception as exc:  # noqa: BLE001 - 限流降级不能连累已通过鉴权的请求
        if not _redis_degrade_warned:
            _redis_degrade_warned = True
            logger.warning("限流依赖的 Redis 不可用，降级为放行（本进程不再重复告警）：%s", exc)
        return tenant

    if int(count) > settings.RATE_LIMIT_PER_MINUTE:
        retry_after = max(1, WINDOW_SECONDS - int(now) % WINDOW_SECONDS)
        raise HTTPException(
            status_code=429,
            detail=(
                f"请求过于频繁：tenant={tenant} 每分钟最多 {settings.RATE_LIMIT_PER_MINUTE} 次"
            ),
            headers={"Retry-After": str(retry_after)},
        )
    return tenant


__all__ = [
    "WINDOW_SECONDS",
    "key_map",
    "rate_limit",
    "require_api_key",
    "validate_auth_config",
]
