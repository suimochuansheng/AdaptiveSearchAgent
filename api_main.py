"""
AdaptiveSearchAgent 的 FastAPI 入口模块

提供生产级流式 API，支持：
- 多会话隔离（thread_id）
- 分布式锁（Redis）防止并发冲突
- 任务状态管理（PostgreSQL）
- Human-in-the-Loop 中断恢复
- SSE 流式输出
"""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv

# ——————————————————————————————————langfuse加载开始——————————————————————————————
# 将 .env 注入 os.environ（langfuse SDK 从环境变量读取配置）
_ENV_FILE = Path(__file__).resolve().parent / ".env"
if _ENV_FILE.exists():
    load_dotenv(_ENV_FILE)

import asyncio
import json
import time

from src.utils.logger import get_logger

# ——————————————————————————————————————日志记录工具加载开始————————————————————————————
# 用项目统一的 JSON logger（adaptive_agent，INFO 级、带 handler）；
# 用 logging.getLogger(__name__) 会冒泡到 root 的 WARNING 默认级别，INFO 会静默丢失
logger = get_logger()
from contextlib import asynccontextmanager, nullcontext
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

# Sentry 崩溃自动捕获（仅当配置了 DSN 时启用）
import sentry_sdk
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from langchain_core.messages import HumanMessage
from langgraph.errors import GraphInterrupt
from langgraph.types import Command
from pydantic import BaseModel
from redis import asyncio as aioredis

from agent.adapters.api.auth import rate_limit, validate_auth_config
from agent.adapters.api.hitl import frame_type
from agent.adapters.api.hitl import router as hitl_router
from agent.observability.langchain_handler import build_callbacks
from agent.observability.metrics import observe_error, observe_request, render
from agent.observability.tracer import get_tracer
from agent.observability.turn import next_turn_index, turn_span
from config import settings
from src.checkpointer import get_business_pool

if settings.SENTRY_DSN:
    sentry_sdk.init(
        dsn=settings.SENTRY_DSN,
        traces_sample_rate=1.0,
        environment=settings.ENV,
    )
    logger.info("✅ Sentry 已启用 (environment=%s)", settings.ENV)

# Langfuse 可观测性（仅当启用且密钥非空时初始化）
langfuse_handler: Any = None
if settings.LANGFUSE_ENABLED and settings.LANGFUSE_PUBLIC_KEY:
    from langfuse.langchain import CallbackHandler

    langfuse_handler = CallbackHandler()
    logger.info("✅ Langfuse 追踪已启用 (host=%s)", settings.LANGFUSE_HOST)
else:
    logger.warning("⚠️ Langfuse 未启用 (检查 LANGFUSE_ENABLED 和 LANGFUSE_PUBLIC_KEY)")

# 导入公共图工厂和状态
from src.checkpointer import close_checkpointer, init_checkpointer
from src.graph_factory import get_graph

if TYPE_CHECKING:
    from src.state import AgentState

# 用于跟踪后台任务，以便在 shutdown 时优雅取消
cleanup_task = None
async_maintenance_task = None

# ---------- Redis 客户端（用于分布式锁）----------
redis_client = aioredis.from_url(settings.REDIS_URL, decode_responses=True)


# ---------- Pydantic 请求模型（自动校验请求体）----------
class ChatRequest(BaseModel):
    thread_id: str  # 会话唯一标识
    message: str | None = None  # 首次请求时传入的用户消息
    resume_value: Any | None = None  # 恢复时传入的用户审批结果（如 "yes"/"no"）


class DemoRequest(BaseModel):
    """ReAct 工具调用演示接口请求体。"""

    query: str  # 用户问题，可直接用 DEMO_REACT_PROMPT 作为面试演示用例
    model: str | None = None  # 预留字段：当前 demo 图固定使用 settings.ollama_model_name


class ConversationRequest(BaseModel):
    """会话式 Agent（阶段 A）请求体。"""

    thread_id: str  # 会话唯一标识（同一 thread_id 多轮对话自动衔接）
    message: str  # 本轮用户消息
    user_id: str | None = None  # 跨会话画像的身份；缺省回退 thread_id


class AsyncConversationRequest(BaseModel):
    """异步长任务（阶段 C1）请求体。"""

    thread_id: str  # 会话唯一标识（结果写回同一会话存档）
    message: str  # 本轮用户消息
    user_id: str | None = None  # 缺省时退回 thread_id，日志里会标 identity=thread_fallback


# ---------- PostgreSQL 任务状态表管理 ----------
async def ensure_task_states_table():
    """确保 task_states 表存在，用于记录每个 thread_id 的执行状态"""
    from src.checkpointer import get_business_pool

    assert get_business_pool() is not None, "数据库连接池未初始化"
    async with get_business_pool().connection() as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS task_states (
                thread_id TEXT PRIMARY KEY,
                state TEXT NOT NULL DEFAULT 'idle',
                interrupt_time TIMESTAMP
            )
        """)


async def get_task_state(thread_id: str) -> str:
    """查询任务状态：idle, running, interrupted, completed, failed"""

    # assert 强制检查
    assert get_business_pool() is not None, "数据库连接池未初始化"
    async with get_business_pool().connection() as conn:
        # 查这个task_states表看这个thread_id的状态是什么，如果没有记录就默认idle
        result = await conn.execute(
            "SELECT state FROM task_states WHERE thread_id = %s", (thread_id,)
        )
        # fetchone() = 只拿第一条记录，返回一个 dict（psycopg 的 dict_row row_factory），如果没有记录则返回 None
        row = await result.fetchone()
    # cast(str, ...) 告诉 mypy “相信我，这个值一定是 str 类型”
    # 返回对应session_id的状态，如果没有记录就返回默认状态 "idle"
    return cast("str", row["state"]) if row else "idle"


async def set_task_state(thread_id: str, state: str, interrupt_time=None):
    """更新任务状态，可选记录中断时间（用于超时清理）"""

    assert get_business_pool() is not None, "数据库连接池未初始化"
    async with get_business_pool().connection() as conn:
        await conn.execute(
            """
            INSERT INTO task_states (thread_id, state, interrupt_time)
            VALUES (%s, %s, %s)
            ON CONFLICT (thread_id) DO UPDATE
            SET state = %s, interrupt_time = %s
        """,
            (thread_id, state, interrupt_time, state, interrupt_time),
        )


async def release_session_lock(thread_id: str, client: Any | None = None) -> bool:
    """删除会话锁并确认键真的消失（OI-T92-002）。

    残留锁可能由**别的进程**持有，本进程没有 token；`Lock.release()` 会抛
    `LockError` 且锁原地不动。清理任务只需要让下一次请求能进来，所以直接
    `DEL agent_lock:<thread_id>`，删完再用 `EXISTS` 确认（不把异常吞掉了事）。

    Args:
        thread_id: 会话 id。
        client: 可注入的 Redis 客户端（测试用）；默认用模块级 `redis_client`。

    Returns:
        True 表示键最终不存在；False 表示删除后仍存在（需要人工排查）。
    """
    redis = client or redis_client
    key = f"agent_lock:{thread_id}"
    if not await redis.exists(key):
        return True
    await redis.delete(key)
    return not await redis.exists(key)


# ---------- 后台维护：异步任务僵尸回收与清理（阶段 C2）----------
async def maintain_async_tasks_once(
    *,
    requeue_stale,
    fail_stale_exhausted,
    purge_finished,
    enqueue,
) -> dict[str, int]:
    """跑一轮维护，返回统计。

    抽成独立函数是为了可测：日志漏打是"能测出来"的问题（验收时真的漏了）。
    """
    stale = await requeue_stale(settings.ASYNC_STALE_SECONDS, settings.ASYNC_MAX_ATTEMPTS)
    for task_id in stale:
        enqueue(task_id)
    failed = await fail_stale_exhausted(settings.ASYNC_STALE_SECONDS, settings.ASYNC_MAX_ATTEMPTS)
    purged = await purge_finished(settings.ASYNC_PURGE_DAYS)

    stats = {"requeued": len(stale), "failed": failed, "purged": purged}
    if any(stats.values()):
        logger.info("异步任务维护完成", extra=stats)
    return stats


async def maintain_async_tasks_loop():
    """每 5 分钟回收一次僵尸异步任务，并清理过期终态行。

    - running 超过 ASYNC_STALE_SECONDS 没更新 → 认为 Worker 没了：
      重试次数未用尽就重新入队，用尽则置 failed；
    - 终态任务行超过 ASYNC_PURGE_DAYS 天 → 删除（结果本身在 Redis 有 TTL）。
    """
    from src.async_tasks_store import fail_stale_exhausted, purge_finished, requeue_stale
    from src.tasks_conversation import enqueue_conversation_task

    while True:
        await asyncio.sleep(settings.ASYNC_MAINTENANCE_INTERVAL_SECONDS)
        try:
            await maintain_async_tasks_once(
                requeue_stale=requeue_stale,
                fail_stale_exhausted=fail_stale_exhausted,
                purge_finished=purge_finished,
                enqueue=enqueue_conversation_task,
            )
        except Exception:  # noqa: BLE001 - 维护失败不能拖垮服务
            logger.exception("异步任务维护失败")


# ---------- 后台清理任务：清理超时中断的会话 ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # ---------- 启动阶段 ----------
    # 0. 鉴权配置自检（TSEC2）：ENABLE_AUTH=True 但 API_KEY_MAP 为空 -> 启动即失败
    validate_auth_config()
    # 1. 初始化数据库连接和任务表
    await init_checkpointer()
    await ensure_task_states_table()
    # 异步任务表（阶段 C1）：与 task_states 分开，旧表一行不动
    from src.async_tasks_store import ensure_async_tasks_table
    from src.memory.profile_context import ensure_user_profiles_table

    await ensure_async_tasks_table()
    # 跨会话画像表（阶段 C3）：schema.sql 不会自动执行，这里幂等补齐
    await ensure_user_profiles_table()

    # 2. 启动后台清理任务
    async def clean_interrupted_tasks():
        while True:
            await asyncio.sleep(60)  # 每分钟执行一次
            get_business_pool()

            if get_business_pool() is None:
                continue
            async with get_business_pool().connection() as conn:
                result = await conn.execute("""
                    SELECT thread_id FROM task_states
                    WHERE state = 'interrupted'
                    AND interrupt_time < NOW() - INTERVAL '10 minutes'
                """)
                rows = await result.fetchall()
            for row in rows:
                thread_id = row["thread_id"]
                await set_task_state(thread_id, "failed")
                # 直接删键并确认：锁可能由别的进程持有，本进程 release() 必抛 LockError
                if await release_session_lock(thread_id):
                    logger.info("清理超时中断会话并确认会话锁已释放: %s", thread_id)
                else:
                    logger.warning("清理超时中断会话，但会话锁删除后仍存在: %s", thread_id)

    global cleanup_task, async_maintenance_task
    cleanup_task = asyncio.create_task(clean_interrupted_tasks())
    async_maintenance_task = asyncio.create_task(maintain_async_tasks_loop())
    logger.info("后台清理任务已启动")
    # 3. MCP 工具热插拔（T9-3）：默认关闭；失败只 warning，不阻塞启动
    await _register_mcp_tools()
    # 4. 子代理工具（T9-4）：默认关闭；开启时登记 subagent_task 并重建会话图
    _register_subagent_tool()
    # 5. Skills 工具（T6-4）：默认关闭；开启时登记 list_skills / load_skill 并重建会话图
    _register_skills_tools()
    logger.info("FastAPI 启动完成")

    yield  #  FastAPI 应用启动时从开头执行到这里，关闭时从这里继续执行到末尾

    # ---------- 关闭阶段 ----------
    # 1. 取消后台清理任务
    if cleanup_task:
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            logger.info("后台清理任务已取消")

    if async_maintenance_task:
        async_maintenance_task.cancel()
        try:
            await async_maintenance_task
        except asyncio.CancelledError:
            logger.info("异步任务维护已取消")

    # 2. 关闭 MCP 子进程（T9-3）：没开开关 / 没连上时是 no-op
    if settings.ENABLE_MCP:
        from agent.adapters.tools.mcp_client import close_mcp_session

        await close_mcp_session()

    # 3. 关闭数据库和 Redis 连接
    await close_checkpointer()
    await redis_client.close()
    logger.info("FastAPI 关闭")


app = FastAPI(lifespan=lifespan)
# G7/T9-2：外层 HITL resume 路由（ENABLE_HITL 关闭时 handler 直接 404）
app.include_router(hitl_router)
if settings.ENABLE_HITL and not settings.ENABLE_TOOL_POLICY:
    logger.warning("ENABLE_HITL 已开启但 ENABLE_TOOL_POLICY 未开启，工具不会被包装，审批不会触发")

# ---------- CORS 中间件（允许前端 file:// 或 localhost 跨域访问）----------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 开发阶段允许所有来源；生产环境应限定域名
    allow_credentials=True,
    allow_methods=["*"],  # GET, POST, OPTIONS 等全部放开
    allow_headers=["*"],  # Content-Type, Authorization 等全部放开
)

# ---------- 统一 Agent 执行器（带分布式锁和中断处理）----------
# api_main.py 中修正后的执行器


# ruff: noqa: C901    先保证功能正确，后续再重构这个函数以降低复杂度
async def execute_agent(thread_id: str, user_input: str | None = None, resume_value: Any = None):
    """
    执行 LangGraph 图，产出 SSE 事件流。
    - 首次请求：使用 user_input 构建完整 AgentState。
    - 恢复请求：使用 Command(resume=...) 恢复被中断的图。
    产出事件类型：status（中间状态）、token（流式文本）、final（最终报告）、kpi、interrupt、error

    """
    import time as time_module
    from datetime import datetime

    from src.utils.llm_utils import get_model_switch_count, reset_model_switch_count

    # 【首次请求】重置模型切换计数器，避免历史会话数据干扰
    if resume_value is None:
        reset_model_switch_count()

    # 配置 LangGraph 会话ID + 使用的模型 + Langfuse 回调
    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id, "llm_provider": "ollama"},
    }
    # Langfuse 回调：仅在启用且密钥非空时添加
    if langfuse_handler:
        config["callbacks"] = [langfuse_handler]

    # ====================== 核心：分布式锁 ======================
    # 为每个 thread_id 创建 Redis 分布式锁，防止同一会话并发执行
    lock = redis_client.lock(f"agent_lock:{thread_id}", timeout=600)
    # 非阻塞获取锁：获取不到直接返回，不等待
    acquired = await lock.acquire(blocking=False)

    # 锁获取失败 → 分情况处理
    if not acquired:
        # 去数据库查询当前任务状态，判断是中断、完成还是正在运行
        status = await get_task_state(thread_id)
        if status == "interrupted":
            # 恢复请求：允许通过（锁由上次中断请求持有，会在 except 中释放）
            pass
        elif status in ("completed", "failed", "idle"):
            # 僵尸锁：任务已完成但 Redis 锁残留（服务重启/持久化导致）
            logger.warning("检测到僵尸锁(thread_id=%s, status=%s)，强制清理", thread_id, status)
            await redis_client.delete(f"agent_lock:{thread_id}")
            acquired = await lock.acquire(blocking=False)
            if not acquired:
                raise HTTPException(429, "该会话正忙，清理僵尸锁后仍无法获取，请稍后再试")
        else:
            # running 状态 → 真正在执行中
            raise HTTPException(429, "该会话正忙，请稍后再试")

    # 记录任务开始时间，用于计算耗时
    start_time = time_module.perf_counter()
    final_state = None  # 保存图执行的最终状态

    # 去重跟踪变量：仅在指标变化时才推送 SSE 事件，避免重复输出
    _last_conf: float = -1.0  # 上次已发送的置信度（-1 确保首次必定发送）
    _last_iter: int = -1  # 上次已发送的迭代轮次
    _last_result_count: int = 0  # 上次已发送的搜索结果数量

    try:
        # 标记任务为运行中
        await set_task_state(thread_id, "running")
        # 获取编译好的 LangGraph 执行图
        graph = await get_graph()

        # ====================== 分支1：恢复中断的任务 ======================
        if resume_value is not None:
            # 从 checkpoint 中恢复会话，继续执行
            async for event in graph.astream(
                Command(
                    resume=resume_value
                ),  # 恢复指令-从 human_approval 节点的 interrupt() 处恢复
                config=config,
                stream_mode="values",  # 以状态值模式流式返回
            ):
                final_state = event  # 更新最新状态

                # ── 中间状态：仅在置信度/轮次变化时推送，避免重复 ──
                cur_conf = final_state.get("confidence_score", 0.0)
                cur_iter = final_state.get("iteration", 0)
                # evaluator 尚未运行（iteration == 0）时跳过，避免“第 0 轮评估”占位
                if cur_iter > 0 and (cur_conf != _last_conf or cur_iter != _last_iter):
                    _last_conf = cur_conf
                    _last_iter = cur_iter
                    yield {
                        "type": "status",
                        "confidence": cur_conf,
                        "iteration": cur_iter,
                        "missing_info": final_state.get("missing_info", ""),
                    }

                # ── 搜索结果：仅在有新增时推送摘要 ──
                results = final_state.get("search_results", [])
                cur_count = len(results)
                if cur_count > _last_result_count:
                    new_results = results[_last_result_count:]
                    _last_result_count = cur_count
                    logger.info(
                        "📤 [resume] 发送 search_result 事件: count=%d, new=%d",
                        cur_count,
                        len(new_results),
                    )
                    for r in new_results:
                        kw = r.get("keyword", "")
                        ct = r.get("content", "")
                        logger.info(
                            "  → keyword=%s content_len=%d",
                            kw,
                            len(ct),
                        )
                        yield {
                            "type": "search_result",
                            "keyword": kw,
                            "content": ct[:300],
                        }

        # ====================== 分支2：首次执行新任务 ======================
        else:
            # 首次执行必须有 user_input
            assert user_input is not None, "首次执行必须提供 message"
            # 初始化 Agent 状态（全新会话）
            initial_state: AgentState = {
                "user_query": user_input,
                "plan": [],
                "search_results": [],
                "_search_accum": [],
                "confidence_score": 0.0,
                "missing_info": "",
                "user_feedback": "",
                "retry_keywords": [],
                "iteration": 0,
                "final_report": "",
                "task_id": thread_id,
                "total_tokens": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "current_llm": "ollama",
                "pending_keywords": [],
                "_batch_keywords": [],
                "hitl_decision": "",
            }

            # 流式执行图
            async for event in graph.astream(initial_state, config=config, stream_mode="values"):
                final_state = event

                # ── 中间状态：仅在置信度/轮次变化时推送，避免重复 ──
                cur_conf = final_state.get("confidence_score", 0.0)
                cur_iter = final_state.get("iteration", 0)
                # evaluator 尚未运行（iteration == 0）时跳过，避免“第 0 轮评估”占位
                if cur_iter > 0 and (cur_conf != _last_conf or cur_iter != _last_iter):
                    _last_conf = cur_conf
                    _last_iter = cur_iter
                    yield {
                        "type": "status",
                        "confidence": cur_conf,
                        "iteration": cur_iter,
                        "missing_info": final_state.get("missing_info", ""),
                    }

                # ── 搜索结果：仅在有新增时推送摘要 ──
                results = final_state.get("search_results", [])
                cur_count = len(results)
                if cur_count > _last_result_count:
                    new_results = results[_last_result_count:]
                    _last_result_count = cur_count
                    logger.info(
                        "📤 发送 search_result 事件: count=%d, new=%d",
                        cur_count,
                        len(new_results),
                    )
                    for r in new_results:
                        kw = r.get("keyword", "")
                        ct = r.get("content", "")
                        logger.info(
                            "  → keyword=%s content_len=%d",
                            kw,
                            len(ct),
                        )
                        yield {
                            "type": "search_result",
                            "keyword": kw,
                            "content": ct[:300],
                        }

        # ====================== 中断检测 ==============================
        # astream(stream_mode="values") 遇到 interrupt() 时不抛异常，
        # 而是把中断状态作为最后一个 event 正常返回。此处主动检测并触发。
        if final_state and "__interrupt__" in final_state:
            interrupt_payload = final_state["__interrupt__"]
            # __interrupt__ 是 tuple[Interrupt]，提取 .value
            if hasattr(interrupt_payload, "__iter__"):
                interrupt_payload = interrupt_payload[0]  # type: ignore[index]
            interrupt_value = getattr(interrupt_payload, "value", interrupt_payload)
            logger.info(
                "检测到中断状态(confidence=%.2f)，触发 GraphInterrupt",
                final_state.get("confidence_score", 0.0),
            )
            await set_task_state(thread_id, "interrupted", interrupt_time=datetime.now(UTC))
            raise GraphInterrupt(interrupt_value)

        # ====================== 任务正常完成：先 KPI，再最终报告 ======================
        elapsed = time_module.perf_counter() - start_time
        if final_state:
            # 诊断日志：检查 final_report 是否存在
            report = final_state.get("final_report", "")
            logger.info(
                "Agent 执行完成: elapsed=%.1fs, confidence=%.2f, final_report_len=%d, search_results=%d",
                elapsed,
                final_state.get("confidence_score", 0.0),
                len(report),
                len(final_state.get("search_results", [])),
            )
            kpi_data = {
                "total_tokens": final_state.get("total_tokens", 0),
                "input_tokens": final_state.get("input_tokens", 0),
                "output_tokens": final_state.get("output_tokens", 0),
                "current_llm": final_state.get("current_llm", "ollama"),
                "model_switches": get_model_switch_count(),  # 模型切换次数
                "thread_id": thread_id,
                "elapsed_seconds": elapsed,  # 执行耗时
                "human_approved": final_state.get("human_approved"),
                "confidence_score": final_state.get("confidence_score", 0.0),
            }
            # KPI 必须在 final 之前发送，确保前端在停止读取前收到
            yield {"type": "kpi", "data": kpi_data}

            # 最终报告最后发送（前端收到后即结束流）
            if report:
                yield {"type": "final", "content": report}

        # 更新任务状态：已完成
        await set_task_state(thread_id, "completed")
        # 释放 Redis 锁（仅当本请求获取了锁时）
        if acquired:
            await lock.release()

    # ====================== 异常处理 ======================
    # 客户端主动断开 → 释放锁并静默退出
    except GeneratorExit:
        if acquired:
            await lock.release()
        raise

    # 图被主动中断 → 释放锁让恢复请求可以重新获取
    except GraphInterrupt:
        await set_task_state(thread_id, "interrupted", interrupt_time=datetime.now(UTC))
        if acquired:
            await lock.release()
        raise  # 抛出给上层SSE处理

    # 其他异常 → 标记失败，强制释放锁
    except Exception:
        await set_task_state(thread_id, "failed")
        if acquired:
            await lock.release()
        raise


# ---------- SSE 流式端点（核心）----------
# 注册POST请求接口：前端通过 /chat/stream 地址调用该函数进行流式对话
@app.post("/chat/stream")
async def chat_stream(request: Request, body: ChatRequest):
    """
    流式对话端点。
    - 首次请求：传入 message 和 thread_id，开始执行图。
    - 恢复请求：传入 resume_value 和 thread_id，恢复被中断的图。
    返回 Server-Sent Events (SSE) 流，事件类型：token, interrupt, error

    args:
    - request: FastAPI 内置的功能，专门用来检测前端 / 客户端是否断开连接
    - body: ChatRequest 对象，包含 thread_id, message, resume_value
    """
    # 从请求体JSON中提取三个核心参数
    thread_id = body.thread_id  # 会话唯一ID，用于区分不同用户/对话
    user_input = body.message  # 用户输入的问题内容（首次请求必填）
    resume_value = body.resume_value  # 恢复中断会话的指令（yes/no，仅恢复时传）

    # ===================== 会话状态校验 =====================
    # 获取当前thread_id对应的任务状态：idle(空闲) / running(执行中) / interrupted(已中断)
    status = await get_task_state(thread_id)

    # 校验规则（自上而下优先级）：
    # 1. idle/completed/failed → 直接放行
    # 2. interrupted + 无 resume_value → 拒绝（必须走恢复流程）
    # 3. running + 无 resume_value → 检查 Redis 锁，僵尸则清理，否则拒绝
    if status == "idle":
        pass  # 正常放行
    elif status == "interrupted" and resume_value is None:
        raise HTTPException(429, "会话已中断，请提供 resume_value 恢复或刷新页面")
    elif status == "running" and resume_value is None:
        # 用户发了新消息 → 检查 Redis 锁是否残留（服务器重启后锁可能已消失）
        lock_key = f"agent_lock:{thread_id}"
        lock_exists = await redis_client.exists(lock_key)
        if not lock_exists:
            # 僵尸 running 状态：Redis 锁已消失但 task_states 未清理 → 自动修复
            logger.warning("检测到僵尸 running 状态(thread_id=%s)，自动清理", thread_id)
            await set_task_state(thread_id, "idle")
        else:
            raise HTTPException(429, "该会话正在执行中，请等待完成后再发送新消息")

    # ===================== SSE事件生成器（核心流式逻辑） =====================
    # 定义异步生成器：持续向后端推送流式数据（打字机效果/中断/错误）
    async def event_generator():
        try:
            # 调用核心Agent执行函数，异步迭代获取每一步的事件流
            async for event in execute_agent(thread_id, user_input, resume_value):
                # 监听客户端连接状态：如果用户关闭页面/断开连接，立即停止推送
                if await request.is_disconnected():
                    break
                evt_type = event.get("type", "?")
                logger.info("📡 SSE 推送: type=%s", evt_type)
                # yield是流式推送，按照SSE协议格式返回数据：data: JSON字符串\n\n
                yield f"data: {json.dumps(event)}\n\n"

        # ===================== 捕获客户端主动断开 =====================
        except GeneratorExit:
            # 前端关闭连接或刷新页面时触发，直接清理退出
            # 【严禁在此处 yield — 会抛出 RuntimeError】
            logger.info("SSE 连接被客户端关闭 (GeneratorExit), thread_id=%s", thread_id)
            return

        # ===================== 捕获Agent执行中断（需要用户审批） =====================
        except GraphInterrupt as e:
            # 从中断异常中提取数据（通常包含需要用户确认的问题）
            interrupt_data = e.args[0] if e.args else {"question": "需要您的批准"}

            # 构造标准中断事件，返回给前端
            interrupt_event = {
                "type": "interrupt",  # 事件类型：中断
                "question": interrupt_data.get("question", "请确认"),  # 给用户的提示
                "data": interrupt_data,  # 中断的完整上下文数据
            }
            # 推送给前端
            yield f"data: {json.dumps(interrupt_event)}\n\n"

        # ===================== 捕获其他所有异常 =====================
        except Exception as e:
            # 后台打印完整错误日志，方便排查问题
            logger.exception("Agent 执行错误")

            # 构造标准错误事件，返回给前端展示
            error_event = {
                "type": "error",  # 事件类型：错误
                "message": f"服务异常：{str(e)}",  # 错误提示信息
            }
            # 推送给前端
            yield f"data: {json.dumps(error_event)}\n\n"

    # ===================== 返回SSE流式响应 =====================
    # FastAPI将异步生成器包装成流式响应，媒体类型为 text/event-stream（SSE标准）
    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ---------- 状态查询端点 ----------
@app.get("/status/{thread_id}")
async def get_status(thread_id: str):
    """查询会话当前状态（用于前端重连时判断）"""
    try:
        state = await get_task_state(thread_id)
        return {"status": state}
    except Exception:
        logger.exception("获取状态失败")
        raise HTTPException(500, "无法获取会话状态") from None


# ---------- 健康检查 ----------
@app.get("/health")
async def health_check():
    """简单健康检查，确认服务存活"""
    return {"status": "ok", "message": "FastAPI + LangGraph 集成运行中"}


# ---------- 指标暴露（B 卡）----------
@app.get("/metrics")
async def metrics_endpoint() -> Response:
    """Prometheus 文本格式指标；开关关闭时按未启用处理（404，零副作用）。"""
    if not settings.ENABLE_METRICS:
        raise HTTPException(status_code=404, detail="指标未启用（ENABLE_METRICS=False）")
    payload, content_type = render()
    return Response(content=payload, media_type=content_type)


# ===== 会话式 Agent 端点（阶段 A：workflow 降级为工具后的产品主干） =====

# 会话式 Agent 图全局缓存（懒加载单例，复用全局 checkpointer 实现多轮衔接）
_conversation_graph = None


async def get_conversation_graph():
    """返回缓存的会话式 Agent 图（首次调用时构建，接入全局 checkpointer）。"""
    global _conversation_graph
    if _conversation_graph is None:
        from src.checkpointer import get_checkpointer
        from src.conversation_graph import build_conversation_graph

        saver = get_checkpointer()
        _conversation_graph = build_conversation_graph(checkpointer=saver)
    return _conversation_graph


def reset_conversation_graph() -> None:
    """丢弃缓存的会话图（T9-3：MCP 工具热注册后，下一次请求重建图就能看到新工具）。"""
    global _conversation_graph
    _conversation_graph = None


async def _register_mcp_tools() -> None:
    """启动阶段加载 MCP Server 的工具并热注册（T9-3）。

    只有 `ENABLE_MCP=True` 才会走到这里。失败（命令错 / 握手超时 / Server 不认协议）
    **只 warning 一次、不抛异常**：内置 5 个工具照常可用，注册表保持原状。
    """
    if not settings.ENABLE_MCP:
        return

    import shlex

    from agent.adapters.tools.mcp_client import load_mcp_tools
    from agent.adapters.tools.registry import register

    try:
        items = await load_mcp_tools(
            settings.MCP_SERVER_CMD,
            shlex.split(settings.MCP_SERVER_ARGS),
            timeout=settings.MCP_TIMEOUT_SECONDS,
        )
    except Exception as exc:  # noqa: BLE001 - 启动阶段的外部依赖失败不能拖垮服务
        logger.warning("MCP 工具加载失败，本次启动只提供内置工具：%s", exc)
        return

    registered: list[str] = []
    for tool_spec, fn in items:
        try:
            register(tool_spec.name, fn, tool_spec)
        except ValueError as exc:  # 重名由注册表拦截：跳过它，别让整批工具都注册不上
            logger.warning("跳过 MCP 工具 %s：%s", tool_spec.name, exc)
            continue
        registered.append(tool_spec.name)

    if registered:
        # 图是单例缓存：不重置的话模型下一轮仍然只看到旧工具（OI-P-006）
        reset_conversation_graph()
        logger.info("MCP 工具已热注册：%s", registered)


def _register_subagent_tool() -> bool:
    """启动阶段登记子代理工具（T9-4），只有 `ENABLE_SUBAGENT=True` 才会走到登记。

    Returns:
        本次是否真的登记（开关关闭 / 已登记时 False）。
    """
    if not settings.ENABLE_SUBAGENT:
        return False

    from agent.adapters.tools.subagent import register_subagent_tool

    if not register_subagent_tool():
        return False

    # 图是单例缓存：不重置的话模型下一轮仍然看不到 subagent_task
    reset_conversation_graph()
    logger.info("子代理工具已登记：subagent_task（独立上下文 + 摘要回传，递归上限 1 层）")
    return True


def _register_skills_tools() -> bool:
    """启动阶段登记 Skills 工具（T6-4），只有 `ENABLE_SKILLS=True` 才会走到登记。

    Returns:
        本次是否真的登记（开关关闭 / 已登记时 False）。
    """
    if not settings.ENABLE_SKILLS:
        return False

    from agent.adapters.tools.skills_tools import register_skills_tools

    if not register_skills_tools():
        return False

    # 图是单例缓存：不重置的话模型下一轮仍然看不到 list_skills / load_skill
    reset_conversation_graph()
    logger.info("Skills 工具已登记：list_skills / load_skill（渐进披露，正文按需读取）")
    return True


@app.post("/chat/conversation", dependencies=[Depends(rate_limit)])
async def chat_conversation(request: Request, body: ConversationRequest):
    """会话式 Agent 端点（SSE 流式）。

    - 同一 thread_id 多轮对话自动衔接（MessagesState + checkpointer）；
    - 复用与 workflow 端点相同的 Redis 会话锁与 task_states 状态机；
    - 工具自主选择：search_knowledge / search_tavily / calculator / deep_research；
    - 鉴权/限流（TSEC2）：依赖先校验 X-API-Key 再按 tenant 限流；
      `ENABLE_AUTH=False` 时依赖直接返回 "default"，零 Redis 调用。
    """
    thread_id = body.thread_id

    # 会话状态校验（与 /chat/stream 同款逻辑的简化版）
    status = await get_task_state(thread_id)
    if status == "running":
        # 僵尸 running 自愈：进程被杀/客户端断连后状态没清，但 Redis 锁已随 finally 释放
        if not await redis_client.exists(f"agent_lock:{thread_id}"):
            logger.warning("检测到僵尸 running 状态(thread_id=%s)，自动清理", thread_id)
            await set_task_state(thread_id, "idle")
        else:
            raise HTTPException(429, "该会话正在执行中，请稍后再试")
    elif status == "interrupted":
        # 挂起等审批与"正在执行"语义不同：409 让前端先完成审批，而不是 429 重试
        raise HTTPException(409, "该会话有待审批的请求，请先完成审批")

    lock = redis_client.lock(f"agent_lock:{thread_id}", timeout=600)
    acquired = await lock.acquire(blocking=False)
    if not acquired:
        # 僵尸锁自愈：任务不在运行中但锁残留 → 删除重试
        await redis_client.delete(f"agent_lock:{thread_id}")
        acquired = await lock.acquire(blocking=False)
        if not acquired:
            raise HTTPException(429, "该会话正忙，请稍后再试")

    async def event_generator():
        from src.conversation_stream import ConversationStreamError, stream_conversation

        started_at = time.monotonic()
        # 埋点只改记录，不改流程：interrupted > failed > completed
        outcome = "completed"
        try:
            await set_task_state(thread_id, "running")
            graph = await get_conversation_graph()
            config = {"configurable": {"thread_id": thread_id}}

            # 链路追踪（T7-0）：开关关闭时 trace 是空上下文，不碰 config、不建 span
            trace: Any = nullcontext()
            if settings.ENABLE_TRACE:
                config["callbacks"] = build_callbacks(get_tracer(), langfuse_handler)
                trace = turn_span(get_tracer(), thread_id, await next_turn_index(graph, config))

            # 五类事件：token（增量文本）/ tool_call / ping（心跳）/ final / error
            # 外层 HITL 还会出现 interrupt：挂起本轮流后把会话标成 interrupted
            interrupted = False
            async with trace:
                async for frame in stream_conversation(
                    graph,
                    {
                        "messages": [HumanMessage(content=body.message)],
                        "user_id": body.user_id or thread_id,
                    },
                    config,
                    is_disconnected=request.is_disconnected,
                ):
                    if frame_type(frame) == "interrupt":
                        interrupted = True
                    yield frame
                if interrupted:
                    outcome = "interrupted"
                    await set_task_state(thread_id, "interrupted", interrupt_time=datetime.now(UTC))
                else:
                    await set_task_state(thread_id, "completed")

        except ConversationStreamError:
            # error 事件已由 stream_conversation 推送，这里只收尾状态机
            outcome = "failed"
            observe_error("fatal")
            logger.exception("会话式 Agent 执行错误")
            await set_task_state(thread_id, "failed")
        except GeneratorExit:
            # 客户端断连：把状态放回 idle，否则下一次请求会被 429 永久挡住
            outcome = "failed"
            observe_error("transient")
            logger.info("SSE 连接被客户端关闭 (GeneratorExit), thread_id=%s", thread_id)
            await set_task_state(thread_id, "idle")
            return
        except Exception as e:
            outcome = "failed"
            observe_error("fatal")
            logger.exception("会话式 Agent 执行错误")
            yield f"data: {json.dumps({'type': 'error', 'message': f'服务异常：{str(e)}'})}\n\n"
            await set_task_state(thread_id, "failed")
        finally:
            # B 卡埋点：label 只用有限枚举（endpoint=conversation / outcome 四选一）
            observe_request("conversation", outcome, time.monotonic() - started_at)
            if acquired:
                await lock.release()

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ===== 异步长任务端点（阶段 C1，ENABLE_ASYNC_TASK 控制启用） =====


def _task_status_payload(task: dict) -> dict:
    """把 async_tasks 行转成接口返回结构（内部字段不外泄）。"""
    updated_at = task.get("updated_at")
    return {
        "task_id": task["task_id"],
        "thread_id": task["thread_id"],
        "state": task["state"],
        "progress": task.get("progress", 0),
        "error": task.get("error"),
        "updated_at": updated_at.isoformat() if updated_at else None,
    }


@app.post("/tasks/conversation", status_code=202, dependencies=[Depends(rate_limit)])
async def submit_conversation_task(body: AsyncConversationRequest):
    """提交一个异步会话任务，立即返回 task_id（不阻塞连接）。

    典型场景：深度调研要跑几分钟，用户不想一直挂着连接。
    """
    if not settings.ENABLE_ASYNC_TASK:
        raise HTTPException(403, "异步任务未启用（ENABLE_ASYNC_TASK=False）")

    from src.async_tasks_store import create_task, set_state
    from src.tasks_conversation import enqueue_conversation_task

    user_id = body.user_id or body.thread_id
    if not body.user_id:
        logger.info("异步任务未提供 user_id，退回 thread_id", extra={"thread_id": body.thread_id})

    task_id = await create_task(
        thread_id=body.thread_id,
        user_id=user_id,
        message=body.message,
    )
    try:
        enqueue_conversation_task(task_id)
    except Exception as exc:  # broker 不可用时给明确指引，而不是 500 空手
        await set_state(task_id, "failed", error=f"enqueue failed: {exc}")
        raise HTTPException(
            503, f"任务入队失败：{exc}（请确认 Redis 与 Celery Worker 可用）"
        ) from exc

    return {
        "task_id": task_id,
        "state": "queued",
        "status_url": f"/tasks/{task_id}/status",
        "result_url": f"/tasks/{task_id}/result",
    }


@app.get("/tasks/{task_id}/status", dependencies=[Depends(rate_limit)])
async def get_async_task_status(task_id: str):
    """查询异步任务状态与进度（前端轮询）。"""
    from src.async_tasks_store import get_task

    task = await get_task(task_id)
    if task is None:
        raise HTTPException(404, "Task not found")
    return _task_status_payload(task)


@app.get("/tasks/{task_id}/result", dependencies=[Depends(rate_limit)])
async def get_async_task_result(task_id: str):
    """取异步任务结果：完成返回答案；未完成 202；失败返回错误原因。"""
    from src.async_tasks_store import get_task
    from src.tasks_conversation import read_result

    task = await get_task(task_id)
    if task is None:
        raise HTTPException(404, "Task not found")

    if task["state"] == "completed":
        raw = await read_result(task_id)
        if raw is None:
            raise HTTPException(410, "任务结果已过期（默认保留 7 天），请重新提交")
        data = json.loads(raw)
        return {"task_id": task_id, **data, "state": "completed"}

    if task["state"] == "failed":
        return JSONResponse(
            status_code=200,
            content={"task_id": task_id, "state": "failed", "error": task.get("error")},
        )

    return JSONResponse(
        status_code=202,
        content={
            **_task_status_payload(task),
            "message": f"任务尚未完成，请轮询 /tasks/{task_id}/status",
        },
    )


@app.post("/tasks/{task_id}/cancel", dependencies=[Depends(rate_limit)])
async def cancel_async_task(task_id: str):
    """请求取消任务。真正的停止发生在执行器两个 superstep 之间（不硬杀进程）。"""
    from src.async_tasks_store import get_task, request_cancel

    task = await get_task(task_id)
    if task is None:
        raise HTTPException(404, "Task not found")
    accepted = await request_cancel(task_id)
    refreshed = await get_task(task_id) or task
    return {
        "task_id": task_id,
        "cancel_requested": accepted,
        "state": refreshed["state"],
    }


# ===== ReAct 工具调用演示端点（ENABLE_DYNAMIC_TOOLS 控制启用） =====

# 面试演示 Prompt：触发“先搜后算”的自主工具决策循环
DEMO_REACT_PROMPT = (
    "请先搜索 OpenAI 2025 年各季度营收，然后把四个季度的数字加起来，"
    "用 calculator 计算总和，最后用中文回答。"
)

# 动态工具图全局缓存（懒加载单例，避免每次请求重建 ChatOllama + ToolNode）
_demo_tool_graph = None


def _get_demo_tool_graph():
    """返回缓存的动态工具调用图（首次调用时构建）。"""
    global _demo_tool_graph
    if _demo_tool_graph is None:
        from src.agents.tool_demo import build_dynamic_tool_graph

        _demo_tool_graph = build_dynamic_tool_graph()
    return _demo_tool_graph


@app.post("/demo/tools")
async def demo_tools(request: DemoRequest):
    """
    ReAct 工具调用演示接口（带完整执行轨迹）
    """
    # 1. 检查开关
    if not settings.ENABLE_DYNAMIC_TOOLS:
        raise HTTPException(
            status_code=403,
            detail="ENABLE_DYNAMIC_TOOLS 未启用，请在 .env 中设置 ENABLE_DYNAMIC_TOOLS=True",
        )

    # 2. 获取或构建 Graph 单例
    graph = _get_demo_tool_graph()

    # 3. 执行
    query = request.query
    try:
        result = await graph.ainvoke({"messages": [HumanMessage(content=query)]})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

    # 4. 提取执行轨迹（核心新增逻辑）
    execution_trace = []
    tool_calls_log = []

    for idx, msg in enumerate(result.get("messages", [])):
        # 处理不同类型的消息
        if msg.type == "human":
            execution_trace.append({"step": idx, "type": "用户输入", "content": str(msg.content)})
        elif msg.type == "ai":
            # 如果有工具调用
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_name = tc.get("name", "unknown")
                    tool_args = tc.get("args", {})
                    tool_calls_log.append(f"{tool_name}({tool_args})")
                    execution_trace.append(
                        {
                            "step": idx,
                            "type": "🧠 LLM 决策",
                            "action": f"调用工具: {tool_name}",
                            "params": tool_args,
                        }
                    )
            else:
                # 没有工具调用的 AI 回复（通常是最终答案）
                execution_trace.append(
                    {
                        "step": idx,
                        "type": "💬 最终回答",
                        "content": str(msg.content)[:300],  # 截断以防过长
                    }
                )
        elif msg.type == "tool":
            execution_trace.append(
                {
                    "step": idx,
                    "type": "🔧 工具结果",
                    "content": str(msg.content)[:200],  # 截断以防过长
                }
            )

    # 5. 最终返回
    return {
        "query": query,
        "answer": result["messages"][-1].content,
        "tool_calls_log": tool_calls_log,
        "execution_trace": execution_trace,
        "model_used": settings.ollama_model_name,
    }


# ===== 新增端点：异步任务状态查询（ENABLE_ASYNC_TASK 控制启用） =====


@app.get("/api/task/{thread_id}/status")
async def get_task_status(thread_id: str):
    """查询异步任务的执行状态。

    复用 task_states 表（由 ensure_task_states_table 创建），
    返回 thread_id 对应的执行状态和最近更新时间。

    Args:
        thread_id: 会话/任务唯一标识。

    Returns:
        {"thread_id": str, "state": str, "updated_at": str | None}
        或 404 {"detail": "Task not found"}。
    """
    assert get_business_pool() is not None, "数据库连接池未初始化"

    async with get_business_pool().connection() as conn:
        result = await conn.execute(
            "SELECT state, interrupt_time FROM task_states WHERE thread_id = %s",
            (thread_id,),
        )
        row = await result.fetchone()

    if row is None:
        raise HTTPException(404, "Task not found")

    return {
        "thread_id": thread_id,
        "state": row["state"],
        "updated_at": row["interrupt_time"].isoformat() if row["interrupt_time"] else None,
    }


@app.get("/api/task/{thread_id}/result")
async def get_task_result(thread_id: str):
    """查询异步任务的最终执行结果。

    仅当任务状态为 completed 时返回 final_report；
    否则返回 202 引导前端轮询 /api/task/{thread_id}/status。

    Args:
        thread_id: 会话/任务唯一标识。

    Returns:
        completed → {"thread_id": str, "final_report": str, "total_tokens": int}
        未完成   → 202 {"message": str}
        未找到   → 404 {"detail": str}
    """
    # 1. 先查 task_states 确认状态
    assert get_business_pool() is not None, "数据库连接池未初始化"

    async with get_business_pool().connection() as conn:
        result = await conn.execute(
            "SELECT state FROM task_states WHERE thread_id = %s",
            (thread_id,),
        )
        row = await result.fetchone()

    if row is None:
        raise HTTPException(404, "Task not found")

    if row["state"] != "completed":
        return JSONResponse(
            status_code=202,
            content={
                "message": (f"Task is still processing, please check /api/task/{thread_id}/status"),
            },
        )

    # 2. 从 LangGraph Checkpointer 捞取最终状态
    graph = await get_graph()
    config = {"configurable": {"thread_id": thread_id}}
    final_state = await graph.aget_state(config)

    if final_state is None or not final_state.values:
        raise HTTPException(500, "已完成的任务无法读取最终状态，请联系管理员")

    values = final_state.values
    return {
        "thread_id": thread_id,
        "final_report": values.get("final_report", ""),
        "total_tokens": values.get("total_tokens", 0),
    }


# ═══════════════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api_main:app",
        host=settings.SERVICE_HOST,
        port=settings.SERVICE_PORT,
        reload=True,
    )
