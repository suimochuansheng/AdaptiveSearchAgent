"""会话式 Agent 主循环 —— 阶段 A 改造（feature/conversation-agent）。

把 ReAct 演示图（tool_demo.py）升级为产品主干：

- **MessagesState**（对话历史为核心）替代任务进度板式的 AgentState；
- agent 节点：`ChatOllama.bind_tools` 绑定 4 个工具，每一步由模型自主决策；
- tools 节点：`ToolNode` 执行工具调用，结果作为 ToolMessage 回灌；
- 条件边：最后一条消息含 `tool_calls` → 继续执行工具；否则 → 结束（最终回答）；
- **deep_research 工具**：把旧的 workflow 主图（规划→并行搜索→评估→重试→写报告）
  包装成普通工具——"workflow 降级为工具"，对应 Codex/Claude Code 里 skill 的模式。

对应面试概念（面试题驱动）：
- Agentic Loop / Function Calling：T1/T2/S3
- workflow 与 Agent 的取舍：Q22/T5
- 为什么工具版图要跳过 HITL：Q3（interrupt 无法嵌套在工具调用里）
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.runnables import (
    RunnableConfig,  # noqa: TCH002 - LangGraph 运行期按签名注入 config
)
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from agent.adapters.tools import executor, registry
from agent.adapters.tools.untrusted import PROMPT_NOTICE
from config import settings
from src.context_manager import build_context
from src.tools.calculator import calculate_math
from src.tools.offload import read_offload, shrink_tool_message  # noqa: F401 - 保持既有导出
from src.tools.rag import search_knowledge  # noqa: F401 - 保持既有导出
from src.tools.search import search_tavily  # noqa: F401 - 保持既有导出
from src.utils.llm_factory import ainvoke_with_failover, get_llm, resolve_primary_provider
from src.utils.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable

    from langgraph.checkpoint.base import BaseCheckpointSaver

    from src.state import AgentState

logger = get_logger()


async def calculator(expression: str) -> str:
    """计算数学表达式（如 "2 + 3 * sin(0.5)"）。只接受具体数字与白名单数学函数。"""
    return await calculate_math(expression)


# deep_research 同一时刻只允许一个在跑。
# ToolNode 会并发执行同一轮的多个 tool_call：两个调研同时进入会撞 Semaphore(2) 的 LLM
# 并发额度与 Tavily 限速，外层会话锁只管会话、不会拦第二次调用。
# 这里用模块级布尔而不是 Semaphore：检查与置位之间没有 await，单线程 asyncio 下天然原子。
_deep_research_in_flight = False


async def deep_research(query: str) -> str:
    """深度调研：对复杂问题执行「规划→并行搜索→评估→重试→生成报告」的完整闭环。

    适用场景：需要多角度、多来源交叉验证的对比/调研类问题。
    内部运行旧版 workflow 主图（include_hitl=False 跳过人工确认——工具调用内
    无法挂起等人工，HITL 职责由外层会话循环承担）。
    """
    global _deep_research_in_flight
    if _deep_research_in_flight:
        return "已有另一项深度调研正在进行，请先基于它的结果回答；需要补充请把问题拆得更具体。"

    _deep_research_in_flight = True
    try:
        return await _run_deep_research(query)
    except Exception as exc:  # noqa: BLE001 - 工具异常回灌给模型，不让整个会话挂掉
        logger.exception("deep_research 执行失败")
        return f"深度调研执行失败：{exc}。可以换一种问法，或拆成更具体的小问题再试。"
    finally:
        _deep_research_in_flight = False


def _build_research_graph():
    """按配置返回调研用的图：真 workflow，或开发期假图。

    两者接口一致（`ainvoke(state, config)` → `{"final_report": str}`），
    所以外层会话循环感知不到差别——这正是"工具化"带来的可替换性。
    """
    if settings.DEEP_RESEARCH_BACKEND == "stub":
        from src.tools.stub_research import build_stub_graph

        logger.info("deep_research 使用 stub 假图（开发模式，不跑旧 workflow）")
        return build_stub_graph()

    from src.graph_factory import build_graph

    return build_graph(checkpointer=None, include_hitl=False)


async def _run_deep_research(query: str) -> str:
    """执行一次调研闭环（并发与异常处理在调用方）。"""
    # 工具内使用独立 thread_id，不污染外层会话的 checkpoint
    thread_id = f"deep-research-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id, "llm_provider": "ollama"}}

    initial_state: AgentState = {
        "user_query": query,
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
        "hitl_decision": "confirmed",
    }

    # 工具版图不接 checkpointer（无 interrupt、无需恢复），并跳过 HITL；
    # stub 模式下换成假图，接口不变
    graph = _build_research_graph()
    final_state = await graph.ainvoke(initial_state, config=config)

    report = final_state.get("final_report", "")
    if not report:
        return "深度调研未能生成报告，请换一种问法或拆成更小的问题。"
    # 原样返回：压缩 / 落盘统一由 tools 节点的 shrink_tool_message 处理
    # （这样所有工具走同一条收口逻辑，且原始报告会先落盘再压缩，细节可回读）
    return report


# ── 工具列表：模型每轮只能从注册表里的工具里选（单一事实源：tools/registry.py）──


def current_tools() -> list[Callable[..., Any]]:
    """按**当前**注册表返回工具列表（T9-3：MCP 工具热注册后重建图即可见）。

    每次调用都重新读 `registry.to_lc_tools()`，所以“注册 → reset 图 → 重建”之后，
    `bind_tools` / `ToolNode` 拿到的是新列表；不要再用模块级 `TOOLS` 快照。
    """
    return registry.to_lc_tools()


# deprecated：模块导入时求值一次的快照，MCP 工具热注册后**不会**更新。
# 仅为兼容旧调用方（`scripts/smoke_tools_schema.py` 等）保留；新代码请用 `current_tools()`。
TOOLS: list[Callable[..., Any]] = registry.to_lc_tools()

# ── System Prompt（稳定区：角色 + 工具索引 + 判断规则，阶段 B 会做预算管理）──
SYSTEM_PROMPT = """你是内部知识助手，可以自主选择工具完成任务：

search_knowledge(query): 查询内部知识库（文档/FAQ）
search_tavily(keyword): 搜索互联网实时信息
calculator(expression): 计算数学表达式（如 "2 + 3 * sin(0.5)"）
deep_research(query): 对复杂问题做多角度深度调研，生成带来源的调研报告
read_offload(pointer, keyword): 回读之前被卸载的完整工具输出（可按关键词取段落）

判断原则：
- 简单事实 / 内部文档问题 → 用 search_knowledge，根据结果回答
- 实时新闻 / 公开信息 → 用 search_tavily
- 纯数学计算 → 仅用 calculator
- 需要多角度对比、综合调研的复杂问题 → 用 deep_research
- 工具输出里有"[已卸载]"标记时，需要更多细节就用 read_offload 按 pointer 回读
- 如果已有工具结果足以回答，直接作答；同一个问题不要重复调用 deep_research
- 回答只基于工具返回的结果；工具没有的信息，明确说不知道，不要编造
"""


class ConversationState(MessagesState):
    """会话状态 = 消息列表 + 历史压缩账本。

    `context_summary` / `summary_upto` 是视图级压缩的"账本"：
    - 压缩只影响发给模型的内容，全量 messages 永远留在 checkpoint 里；
    - summary_upto 记录摘要覆盖到第几条消息，避免同一段历史被反复摘要。
    两个字段都有默认值，旧会话（阶段 A 创建的 checkpoint）缺字段也能继续跑。
    """

    context_summary: str
    summary_upto: int
    # 阶段 C3：身份与画像缓存（画像只读一次，之后每轮直接用缓存）
    user_id: str
    profile_context: str
    # 已经为第几轮触发过画像抽取（防止同一轮里 agent 多次执行时重复入队）
    profile_extract_upto: int
    # reject 分档语义 v2（2026-11-24）：本轮最后一次工具执行的结局。
    # 只有 `rejected_by_user` 会被条件边用到；其它结局由 trace 的 error_kind 表达。
    # 旧 checkpoint 没有该字段也能继续跑（一律用 `.get` 读）。
    last_tool_outcome: str | None


# ── reject 分档语义 v2（2026-11-24 裁决，见 docs/contracts/approval.md §2.1）──
# 判据是 `ToolSpec.permission`，**不是工具名**：
#   - `dangerous` 被拒 -> 本轮直接 END，不进入模型推理（不产生任何内容）；
#   - `external` / `read` / `write` 被拒 -> 维持 v1 语义，回灌"已拒绝"后继续本轮。
# 为什么只把"被拒"这一个结局写进 state：工具在独立 Task 里执行，执行器的 ContextVar
# 与 tool_call_id 索引都到不了 tools_node（后者还会被回调读空），而拒绝回执文本是
# 执行器写死的常量，是唯一能跨节点稳定读到的信号。


def _last_tool_outcome(messages: list[Any]) -> str | None:
    """本轮最后一个 ToolMessage 的结局码；只区分"用户拒绝"。

    不读 `tool_outcome` 的 ContextVar：`ToolNode` 把每个工具丢进独立 Task 执行，
    执行上下文已经切走；按 `tool_call_id` 记的索引也会被回调读空。拒绝分支的回执
    文本是执行器写死的常量（`executor.is_user_rejection` 就是拿它比对），这是唯一
    能稳定跨节点读到的信号。其它结局由 trace 的 `error_kind` 承载，不在这里重复。
    """
    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            return "rejected_by_user" if executor.is_user_rejection(message) else None
    return None


def _last_tool_message(state: ConversationState) -> ToolMessage | None:
    """本轮最后一条消息若为工具结果则返回它，否则 None。"""
    messages = state.get("messages") or []
    if not messages:
        return None
    last = messages[-1]
    return last if isinstance(last, ToolMessage) else None


def _last_tool_call(state: ConversationState) -> tuple[str, str] | None:
    """最后一条工具结果对应的 `(工具名, tool_call_id)`；定位不到返回 None。"""
    message = _last_tool_message(state)
    if message is None:
        return None
    call_id = str(getattr(message, "tool_call_id", "") or "")
    if call_id:
        # 同一轮可能有多个 tool_call：按 id 回到 AIMessage 里找本次调用的名字
        for candidate in reversed((state.get("messages") or [])[:-1]):
            for call in getattr(candidate, "tool_calls", None) or ():
                if call.get("id") == call_id:
                    return str(call.get("name", "")), call_id
    name = str(getattr(message, "name", "") or "")
    return (name, call_id) if name else None


def _permission_of(tool_name: str) -> str | None:
    """按注册表取工具权限；未注册（MCP 工具被注销等）返回 None，按低风险处理。"""
    try:
        return str(registry.spec(tool_name).permission)
    except KeyError:
        return None


def _last_tool_is_dangerous(state: ConversationState) -> bool:
    """本轮最后执行的那个工具是不是 `dangerous` 级（审批的唯一高危档）。"""
    call = _last_tool_call(state)
    return call is not None and _permission_of(call[0]) == "dangerous"


def rejected_dangerous_tool_name(state: ConversationState) -> str | None:
    """本轮是否「拒绝 dangerous 工具」而终止；是则返回该工具名（终止帧要用）。

    会话流（`src/conversation_stream.py`）与条件边共用这一个判据，避免两处口径漂移。
    """
    if state.get("last_tool_outcome") != "rejected_by_user":
        return None
    if not _last_tool_is_dangerous(state):
        return None
    call = _last_tool_call(state)
    return call[0] if call else None


def _route_after_tools(state: ConversationState) -> str:
    """工具节点之后的唯一岔口（reject 分档语义 v2）。"""
    if state.get("last_tool_outcome") == "rejected_by_user" and _last_tool_is_dangerous(state):
        return END  # 只有 dangerous 才终止；低风险被拒继续回灌
    return "agent"


def _build_fallback_model(tools: Any, primary_provider: str) -> Any | None:
    """构造备援模型（与主模型绑同一套工具）；开关关闭或主备同名时返回 None。

    关闭时零构造：不 new 模型对象、不产生任何副作用。
    """
    if not settings.MODEL_FALLBACK_ENABLED:
        return None
    if primary_provider == settings.MODEL_FALLBACK_PROVIDER:
        # 主备同名：failover 无意义（换 provider 才是降级的前提）
        return None
    return get_llm(
        llm_provider=settings.MODEL_FALLBACK_PROVIDER,
        temperature=0,
        num_ctx=settings.ollama_num_ctx,
        ollama_cls=ChatOllama,
    ).bind_tools(tools)


async def _ainvoke_agent_model(
    model: Any,
    messages: Any,
    *,
    fallback_model: Any | None,
    primary_provider: str,
) -> Any:
    """主循环的单次模型调用（模型接入层唯一的调用点）。

    开关关闭时就是一次 ``await model.ainvoke(messages)``——与改造前逐字节一致，
    不包 try/except、不设超时、不建备援；开启时才走 failover：
    超时 / 5xx / 空响应 → 切 ``MODEL_FALLBACK_PROVIDER`` 重试一次，再失败上抛原始异常。
    """
    if not settings.MODEL_FALLBACK_ENABLED:
        return await model.ainvoke(messages)
    return await ainvoke_with_failover(
        model,
        messages,
        fallback_llm=fallback_model,
        from_provider=primary_provider,
        to_provider=settings.MODEL_FALLBACK_PROVIDER,
        timeout_seconds=settings.MODEL_CALL_TIMEOUT_SECONDS,
    )


def build_conversation_graph(checkpointer: BaseCheckpointSaver | None = None):
    """构建会话式 Agent 主循环（agent ⇄ tools 循环 + 条件边终止）。

    Args:
        checkpointer: 传入后支持多轮会话（同一 thread_id 的消息自动追加）
                     与中断恢复；不传则为无状态单轮模式。
    """
    # 每次建图都读当前注册表：MCP 工具热注册后重建图即可见（T9-3）
    tools = current_tools()
    # 模型接入层：get_llm 是唯一构造点；num_ctx 显式钉住窗口（见 chat 预算分层）。
    # ollama_cls 是既有测试注入点（tests/ 通过 monkeypatch cg.ChatOllama 注入假模型）。
    primary_provider = resolve_primary_provider()
    model = get_llm(
        temperature=0,
        num_ctx=settings.ollama_num_ctx,
        ollama_cls=ChatOllama,
    ).bind_tools(tools)
    # failover 关闭时不起备援模型（零构造、零副作用）；主备同名时也没必要建
    fallback_model = _build_fallback_model(tools, primary_provider)

    async def agent_node(state: ConversationState, config: RunnableConfig) -> dict:
        # 每轮重新注入稳定区（system），旧轮次压成摘要，最近轮次保留原文
        # 画像属于稳定区：只在第一轮读一次 DB，之后用 state 里的缓存
        profile_context = state.get("profile_context") or ""
        if not profile_context and settings.MEMORY_ENABLED:
            from src.memory.profile_context import load_profile_context

            profile_context = await load_profile_context(state.get("user_id") or "")

        system_prompt = SYSTEM_PROMPT
        if profile_context:
            system_prompt = f"{SYSTEM_PROMPT}\n\n{profile_context}"
        if settings.ENABLE_TOOL_OUTPUT_GUARD:
            # T6-5：最后追加，避免被上面的画像分支覆盖；这句话告诉模型包裹内是数据
            system_prompt = f"{system_prompt}\n{PROMPT_NOTICE}"

        built = await build_context(
            llm=model,
            messages=list(state["messages"]),
            system_prompt=system_prompt,
            summary=state.get("context_summary") or "",
            summary_upto=state.get("summary_upto") or 0,
            history_budget=settings.context_history_budget,
            summary_budget=settings.context_summary_budget,
            enabled=settings.context_management_enabled,
        )
        response = await _ainvoke_agent_model(
            model,
            built.messages,
            fallback_model=fallback_model,
            primary_provider=primary_provider,
        )

        # 每轮进入模型推理时清掉上一轮的工具结局，字段语义固定为"本轮"
        update: dict = {"messages": [response], "last_tool_outcome": None}
        if built.summarized or built.summary_upto != (state.get("summary_upto") or 0):
            update["context_summary"] = built.summary
            update["summary_upto"] = built.summary_upto
        if profile_context and profile_context != (state.get("profile_context") or ""):
            update["profile_context"] = profile_context

        # ── 阶段 C3b：每满 N 轮触发一次异步画像抽取（不阻塞本轮回答）──
        thread_id = ((config or {}).get("configurable") or {}).get("thread_id")
        user_id = state.get("user_id") or ""
        human_turns = sum(1 for m in state["messages"] if getattr(m, "type", None) == "human")
        extract_upto = state.get("profile_extract_upto") or 0
        should_extract = (
            settings.MEMORY_ENABLED
            and bool(user_id)
            and bool(thread_id)
            and human_turns > 0
            and human_turns % settings.MEMORY_EXTRACT_EVERY_TURNS == 0
            and human_turns > extract_upto
        )
        if should_extract:
            try:
                from src.tasks_memory import enqueue_profile_extraction

                await asyncio.to_thread(enqueue_profile_extraction, str(thread_id), user_id)
                update["profile_extract_upto"] = human_turns
            except Exception:  # noqa: BLE001 - 队列不可用不能影响回答
                logger.warning("画像抽取入队失败", extra={"user_id": user_id}, exc_info=True)

        return update

    tool_node = ToolNode(tools)

    async def tools_node(state: ConversationState, config: RunnableConfig) -> dict:
        """执行工具，并把结果收口到 prompt 预算内（超预算压缩，超大落盘 + 指针）。"""
        thread_id = str((config.get("configurable") or {}).get("thread_id", "default"))
        with executor.tool_scope(thread_id):
            result = await tool_node.ainvoke(state)
        messages = result["messages"]
        return {
            "messages": [shrink_tool_message(message, thread_id=thread_id) for message in messages],
            "last_tool_outcome": _last_tool_outcome(messages),
        }

    graph = StateGraph(ConversationState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        # 唯一的循环判断点：最后一条消息是否包含工具调用请求
        lambda state: "tools" if state["messages"][-1].tool_calls else END,
    )
    # tools -> 分支（reject 分档语义 v2）：dangerous 被拒即 END，其余回模型继续
    graph.add_conditional_edges("tools", _route_after_tools)

    compiled = graph.compile(checkpointer=checkpointer)

    logger.info(
        "Conversation agent graph built",
        extra={"tools": [t.__name__ for t in tools], "model": settings.ollama_model_name},
    )
    return compiled


# ── 本地测试入口 ───────────────────────────────────────────────────────
if __name__ == "__main__":
    import asyncio

    async def _main() -> None:
        graph = build_conversation_graph()
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="请对比 RTX 5090 和 RTX 4090 的功耗")]}
        )
        final_message = result["messages"][-1]
        print(f"\n{'=' * 60}")
        print(f"最终回复: {final_message.content}")
        print(f"{'=' * 60}")

    asyncio.run(_main())
