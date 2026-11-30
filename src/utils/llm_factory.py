"""LLM 模型工厂模块（模型接入层）。

通过 LangGraph RunnableConfig 实现请求级模型动态切换（DeepSeek / Ollama）。
provider 解析优先级：

1. ``llm_provider`` 参数（仅供测试直接调用）
2. ``config["configurable"]["llm_provider"]``（生产路径，唯一外部入口）
3. ``MODEL_FALLBACK_ENABLED=True`` 时取 ``MODEL_PRIMARY_PROVIDER``；关闭时仍是 ``ollama``

failover（``MODEL_FALLBACK_ENABLED``，默认关闭）：

- 触发：调用超时 / HTTP 5xx / 空响应（content 为空且无 tool_calls）
- 行为：切 ``MODEL_FALLBACK_PROVIDER`` 重试**一次**；仍失败向上抛原始异常（不吞、不回空答案）
- 关闭时 ``ainvoke_with_failover`` 只做一次普通 ``ainvoke``，不建备援模型、不计降级数

降级可观测：每次触发记 ``agent_model_fallbacks_total{from_provider,to_provider,reason}``，
**不往 span attrs 加任何字段**（trace-span 契约的 attrs 白名单冻结）。
"""

import asyncio
import logging
from typing import Any

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langchain_deepseek import ChatDeepSeek
from langchain_ollama import ChatOllama
from pydantic import SecretStr

from agent.observability.metrics import observe_model_fallback
from config import settings

logger = logging.getLogger(__name__)

# 降级原因（有限枚举，与 metrics.FALLBACK_REASONS 保持一致）
REASON_TIMEOUT = "timeout"
REASON_SERVER_ERROR = "server_error"
REASON_EMPTY = "empty"

# 连接级失败的类名白名单：deepseek(openai) 会把 httpx 的 ConnectError 包一层，
# 对外语义都是"在该 provider 上等不到可用响应"，统一归入 timeout。
# 这与 OLLAMA_BASE_URL 指向坏端口时的验收口径一致（见 docs/architecture.md）。
_CONNECTION_ERROR_NAMES = frozenset(
    {
        "APIConnectionError",
        "APITimeoutError",
        "ConnectionError",
        "NetworkError",
        "NewConnectionError",
        "ProtocolError",
        "RemoteProtocolError",
    }
)

# 全局信号量（在模块加载时创建）
# 这是一个全局唯一的闸机
# 整个程序从头到尾只创建一个
# 所有协程都共用它来限流
_llm_semaphore = None


class ModelEmptyResponseError(RuntimeError):
    """主/备 provider 都返回空响应（content 为空且无 tool_calls）。"""


def _resolve_provider(config: RunnableConfig | None = None) -> str | None:
    """从请求级 config 中解析 LLM provider，不读取全局 env。"""
    if config and "configurable" in config:
        provider: str | None = config["configurable"].get("llm_provider")
        if provider:
            return provider
    return None


def resolve_primary_provider(config: RunnableConfig | None = None) -> str:
    """解析主 provider：显式 config 优先，其次开关开启时的 ``MODEL_PRIMARY_PROVIDER``。

    关闭开关时恒定返回 ``ollama``——与改造前的主循环硬编码保持一致。
    """
    provider = _resolve_provider(config)
    if provider:
        return provider
    if settings.MODEL_FALLBACK_ENABLED:
        return settings.MODEL_PRIMARY_PROVIDER
    return "ollama"


def get_llm(
    temperature: float = 0,
    llm_provider: str | None = None,
    config: RunnableConfig | None = None,
    num_ctx: int | None = None,
    ollama_cls: type[BaseChatModel] | None = None,
) -> BaseChatModel:
    """获取 LLM 大模型实例（工厂方法，模型接入层的唯一构造点）。

    生产路径通过 graph.ainvoke 的 config 参数传入 provider：
        graph.ainvoke(input, config={"configurable": {"llm_provider": "deepseek"}})
    测试路径可显式传 llm_provider 参数，不暴露给外部调用方。

    Args:
        temperature: 温度系数（0 = 最稳定）。
        llm_provider: 直接指定 provider，仅供测试使用。
        config: LangGraph RunnableConfig，生产路径的唯一 provider 来源。
        num_ctx: Ollama 上下文窗口；``None`` 表示不传（沿用模型默认值）。
        ollama_cls: Ollama 构造类，默认 ``ChatOllama``。保留给既有测试注入假模型
            （``tests/`` 用 ``monkeypatch.setattr(cg, "ChatOllama", ...)``）。

    Returns:
        对应的 LangChain LLM 聊天模型实例。
    """
    provider = llm_provider or resolve_primary_provider(config)

    if provider == "deepseek":
        return ChatDeepSeek(
            model=settings.DEEPSEEK_MODEL_NAME or "deepseek-chat",
            api_key=SecretStr(settings.deepseek_api_key),
            temperature=temperature,
        )

    ollama_factory = ollama_cls or ChatOllama
    kwargs: dict[str, Any] = {
        "model": settings.ollama_model_name,
        "base_url": settings.ollama_base_url,
        "temperature": temperature,
    }
    if num_ctx is not None:
        kwargs["num_ctx"] = num_ctx
    return ollama_factory(**kwargs)


# ── failover：只对"超时 / 5xx / 空响应"三类触发，其余异常原样抛 ──────────────


def _status_code(exc: BaseException) -> int | None:
    """从异常（或它的 response）里取 HTTP 状态码；取不到返回 None。"""
    for candidate in (exc, getattr(exc, "response", None)):
        code = getattr(candidate, "status_code", None)
        if isinstance(code, int):
            return code
    return None


def _classify_failure(exc: BaseException) -> str | None:
    """把异常判定成降级原因；不属于三类触发条件时返回 None（不降级）。"""
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return REASON_TIMEOUT
    if isinstance(exc, httpx.HTTPStatusError):
        return REASON_SERVER_ERROR if 500 <= exc.response.status_code <= 599 else None
    code = _status_code(exc)
    if code is not None:
        # 4xx 属于"请求本身有问题"，换 provider 也救不回来，不降级
        return REASON_SERVER_ERROR if 500 <= code <= 599 else None
    if isinstance(exc, httpx.TransportError) or type(exc).__name__ in _CONNECTION_ERROR_NAMES:
        # 连接被拒 / 建连失败 / 协议中断：等不到可用响应，按 timeout 计
        return REASON_TIMEOUT
    return None


def _is_empty_response(response: Any) -> bool:
    """空响应判定：content 为空且没有 tool_calls。"""
    if getattr(response, "tool_calls", None):
        return False
    content = getattr(response, "content", None)
    if isinstance(content, str):
        return not content.strip()
    if isinstance(content, list):
        return not any(content)
    return content is None


def _record_fallback(
    from_provider: str,
    to_provider: str,
    reason: str,
    error: BaseException | None,
) -> None:
    """落一条降级日志并累加 counter（metrics 开关关闭时薄封装直接 return）。"""
    if error is None:
        logger.warning(
            "模型降级触发：%s -> %s（reason=%s，空响应）", from_provider, to_provider, reason
        )
    else:
        logger.warning(
            "模型降级触发：%s -> %s（reason=%s）：%r",
            from_provider,
            to_provider,
            reason,
            error,
        )
    observe_model_fallback(from_provider, to_provider, reason)


async def _invoke_fallback(
    fallback_llm: BaseChatModel,
    messages: Any,
    *,
    timeout_seconds: float,
    from_provider: str,
    to_provider: str,
    primary_error: BaseException | None,
) -> Any:
    """在备 provider 上重试一次；再失败就抛（不回空答案）。"""
    try:
        response = await asyncio.wait_for(fallback_llm.ainvoke(messages), timeout=timeout_seconds)
    except Exception as fallback_error:  # noqa: BLE001 - 备援失败必须上抛，不能静默成功
        logger.error("模型降级后仍失败：%s -> %s：%r", from_provider, to_provider, fallback_error)
        if primary_error is not None:
            # 保留"原始异常"（主 provider 的失败）作为对外错误，备援失败挂在 __cause__ 上
            raise primary_error from fallback_error
        raise

    if _is_empty_response(response):
        error = ModelEmptyResponseError(
            f"模型调用失败：主 provider={from_provider} 与备 provider={to_provider} 均返回空响应"
        )
        if primary_error is not None:
            raise error from primary_error
        raise error

    logger.info("模型降级成功：%s -> %s", from_provider, to_provider)
    return response


async def ainvoke_with_failover(
    primary_llm: BaseChatModel,
    messages: Any,
    *,
    fallback_llm: BaseChatModel | None = None,
    from_provider: str = "ollama",
    to_provider: str = "deepseek",
    timeout_seconds: float | None = None,
) -> Any:
    """带单次 failover 的模型调用（仅 ``MODEL_FALLBACK_ENABLED`` 开启时由调用方使用）。

    关闭开关（或主备同名）时退化成一次 ``await primary_llm.ainvoke(messages)``：
    不设超时、不建备援、不计数，与改造前的调用逐字节一致。

    Args:
        primary_llm: 已构造（可已 bind_tools）的主模型。
        messages: 传给 ``ainvoke`` 的消息。
        fallback_llm: 已按同一套工具绑定好的备模型；``None`` 时按 ``to_provider`` 现建。
        from_provider: 主 provider 名（counter 标签，有限集合）。
        to_provider: 备 provider 名（counter 标签，有限集合）。
        timeout_seconds: 单次调用超时；``None`` 取 ``MODEL_CALL_TIMEOUT_SECONDS``。

    Returns:
        主或备 provider 的成功响应（AIMessage）。

    Raises:
        Exception: 非触发类异常原样抛；备援仍失败时抛主 provider 的原始异常；
            主备均空响应时抛 :class:`ModelEmptyResponseError`。
    """
    if not settings.MODEL_FALLBACK_ENABLED or from_provider == to_provider:
        # 关闭 / 主备同名：零新增分支——就是原来那一次调用
        return await primary_llm.ainvoke(messages)

    effective_timeout = (
        timeout_seconds if timeout_seconds is not None else settings.MODEL_CALL_TIMEOUT_SECONDS
    )
    backup = fallback_llm if fallback_llm is not None else get_llm(llm_provider=to_provider)

    try:
        response = await asyncio.wait_for(primary_llm.ainvoke(messages), timeout=effective_timeout)
    except Exception as primary_error:  # noqa: BLE001 - 只对三类触发条件降级，其余原样抛
        reason = _classify_failure(primary_error)
        if reason is None:
            raise
        _record_fallback(from_provider, to_provider, reason, primary_error)
        return await _invoke_fallback(
            backup,
            messages,
            timeout_seconds=effective_timeout,
            from_provider=from_provider,
            to_provider=to_provider,
            primary_error=primary_error,
        )

    if _is_empty_response(response):
        _record_fallback(from_provider, to_provider, REASON_EMPTY, None)
        return await _invoke_fallback(
            backup,
            messages,
            timeout_seconds=effective_timeout,
            from_provider=from_provider,
            to_provider=to_provider,
            primary_error=None,
        )

    return response


# 就是个获取闸机的函数
# 第一次调用 → 创建闸机（最多放 2 个）
# 之后调用 → 直接返回已经创建好的闸机
# 保证全局唯一、不重复创建，限流才有效
def get_llm_semaphore(limit: int = 2):
    """获取全局 LLM 调用信号量，控制并发调用数。"""
    global _llm_semaphore
    if _llm_semaphore is None:
        # 第一次调用时创建信号量，后续调用复用同一个实例
        # Semaphore理解为一个限流闸机，允许同时通过的最大数量为 limit，多余的调用会被阻塞等待
        _llm_semaphore = asyncio.Semaphore(limit)
    return _llm_semaphore


async def limited_llm_call(llm: BaseChatModel, prompt: str) -> str:
    """带并发限制的 LLM 调用。"""
    sem = get_llm_semaphore()  # 获取全局信号量实例-拿到全局闸机
    # async with 是Python 固定异步语法，同一时刻，最多只有 sem 限定数量的异步任务在并发执行
    async with sem:  # 👇 这行 = 排队进闸机，最多2个同时进
        response = await llm.ainvoke(prompt)
        # 显式标注类型，消除 mypy 的 Any 污染
        raw: object = response.content
        content: str = raw if isinstance(raw, str) else str(raw)
        return content
