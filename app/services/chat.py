import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from app.config import Settings
from app.context import ContextBudgetError, build_agent_messages
from app.db.models import Message
from app.db.repositories.conversations import ConversationRepository
from app.prompts import render_agent_system_prompt
from app.tools.registry import ToolExecutionResult, ToolRegistry, build_default_registry

logger = logging.getLogger(__name__)


class ConversationNotFound(Exception):
    def __init__(self, conversation_id: int) -> None:
        self.conversation_id = conversation_id
        super().__init__(f"conversation {conversation_id} not found")


class ConversationLocks:
    def __init__(self) -> None:
        self._locks: dict[int, asyncio.Lock] = {}
        self._guard = asyncio.Lock()

    async def lock_for(self, conversation_id: int) -> asyncio.Lock:
        async with self._guard:
            lock = self._locks.get(conversation_id)
            if lock is None:
                lock = asyncio.Lock()
                self._locks[conversation_id] = lock
            return lock


def chunk_text(chunk: Any) -> str:
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return ""


def replayable_history(rows: list[Message]) -> list[BaseMessage]:
    replay: list[BaseMessage] = []
    pending_user: Message | None = None
    for row in rows:
        if row.role == "user":
            pending_user = row
            continue
        if row.role == "assistant":
            if not row.tool_calls and row.content:
                if pending_user is not None:
                    replay.append(HumanMessage(content=pending_user.content))
                    replay.append(AIMessage(content=row.content))
                pending_user = None
            continue
        # tool rows are skipped
    return replay


def normalize_tool_call(tool_call: Any) -> dict[str, Any]:
    if isinstance(tool_call, dict):
        name = tool_call.get("name") or ""
        args = tool_call.get("args") or {}
        call_id = tool_call.get("id") or uuid.uuid4().hex
    else:
        name = getattr(tool_call, "name", "") or ""
        args = getattr(tool_call, "args", {}) or {}
        call_id = getattr(tool_call, "id", "") or uuid.uuid4().hex
    return {"name": name, "args": args, "id": call_id}


class ChatService:
    def __init__(
        self,
        session_factory,
        decision_model,
        final_model,
        settings: Settings,
        locks: ConversationLocks,
        tool_registry_factory=build_default_registry,
    ) -> None:
        self.session_factory = session_factory
        self.decision_model = decision_model
        self.final_model = final_model
        self.settings = settings
        self.locks = locks
        self.tool_registry_factory = tool_registry_factory

    async def open_conversation(self, conversation_id: int | None) -> int:
        async with self.session_factory() as session:
            repo = ConversationRepository(session)
            if conversation_id is None:
                conversation = await repo.create(self.settings.demo_user_id)
            else:
                conversation = await repo.get(conversation_id)
                if conversation is None:
                    raise ConversationNotFound(conversation_id)
            await session.commit()
            return conversation.id

    async def stream_turn(
        self, conversation_id: int, message: str
    ) -> AsyncIterator[dict[str, Any]]:
        lock = await self.locks.lock_for(conversation_id)
        async with lock:
            try:
                async with self.session_factory() as session:
                    rows = await ConversationRepository(session).list_messages(
                        conversation_id
                    )
            except Exception:
                logger.exception(
                    "failed to load conversation history",
                    extra={"conversation_id": conversation_id},
                )
                yield {
                    "event": "error",
                    "data": {
                        "code": "database_error",
                        "message": "历史读取失败，请稍后重试",
                    },
                }
                return
            history = replayable_history(rows)

            try:
                async with self.session_factory() as session:
                    repo = ConversationRepository(session)
                    await repo.append_message(conversation_id, "user", message)
                    await session.commit()
            except Exception:
                logger.exception(
                    "failed to persist user message",
                    extra={"conversation_id": conversation_id},
                )
                yield {
                    "event": "error",
                    "data": {"code": "database_error", "message": "保存消息失败，请稍后重试"},
                }
                return

            system_prompt = render_agent_system_prompt(
                self.settings.brand_name,
                self.settings.service_channel,
            )
            try:
                messages = build_agent_messages(
                    system_prompt=system_prompt,
                    history=history,
                    user_input=message,
                    context_tokens=self.settings.llm_context_tokens,
                    max_output_tokens=self.settings.llm_max_output_tokens,
                )
            except ContextBudgetError:
                yield {
                    "event": "error",
                    "data": {
                        "code": "context_budget",
                        "message": "消息超过上下文预算，请缩短后重试",
                    },
                }
                return

            try:
                registry: ToolRegistry = self.tool_registry_factory(
                    self.session_factory, conversation_id, self.settings
                )
            except Exception:
                logger.exception(
                    "failed to build tool registry",
                    extra={"conversation_id": conversation_id},
                )
                yield {
                    "event": "error",
                    "data": {
                        "code": "database_error",
                        "message": "工具初始化失败，请稍后重试",
                    },
                }
                return

            try:
                decision = await self.decision_model.bind_tools(
                    registry.tools
                ).ainvoke(messages)
            except Exception:
                logger.exception(
                    "decision model failed",
                    extra={"conversation_id": conversation_id},
                )
                yield {
                    "event": "error",
                    "data": {
                        "code": "upstream_error",
                        "message": "模型服务暂时不可用，请稍后重试",
                    },
                }
                return

            tool_calls = decision.tool_calls or []
            if not tool_calls:
                async for event in self._stream_final(conversation_id, messages):
                    yield event
                return

            if len(tool_calls) > 1:
                logger.warning(
                    "multiple tool calls; only first executed",
                    extra={"conversation_id": conversation_id},
                )

            first = normalize_tool_call(tool_calls[0])
            name = first["name"]
            args = first["args"]
            call_id = first["id"]
            label = registry.label_for(name)

            try:
                async with self.session_factory() as session:
                    repo = ConversationRepository(session)
                    await repo.append_message(
                        conversation_id,
                        "assistant",
                        decision.content or None,
                        tool_calls=[first],
                    )
                    await session.commit()
            except Exception:
                logger.exception(
                    "failed to persist assistant decision",
                    extra={"conversation_id": conversation_id},
                )
                yield {
                    "event": "error",
                    "data": {"code": "database_error", "message": "保存消息失败，请稍后重试"},
                }
                return

            yield {
                "event": "tool",
                "data": {
                    "status": "running",
                    "name": name,
                    "label": label,
                    "args": args,
                },
            }

            try:
                result = await registry.execute(first)
            except Exception:
                logger.exception(
                    "tool execution unexpectedly failed",
                    extra={"conversation_id": conversation_id, "tool": name},
                )
                result = ToolExecutionResult(
                    ok=False,
                    tool=name,
                    error={"type": "execution", "message": "工具执行失败"},
                    attempts=1,
                    duration_ms=0,
                )

            yield {
                "event": "tool",
                "data": {
                    "status": "done",
                    "name": name,
                    "label": label,
                    "ok": result.ok,
                    "duration_ms": result.duration_ms,
                },
            }

            result_json = result.to_json()
            try:
                async with self.session_factory() as session:
                    repo = ConversationRepository(session)
                    await repo.append_message(
                        conversation_id,
                        "tool",
                        result_json,
                        tool_call_id=call_id,
                    )
                    await session.commit()
            except Exception:
                logger.exception(
                    "failed to persist tool result",
                    extra={"conversation_id": conversation_id},
                )
                yield {
                    "event": "error",
                    "data": {"code": "database_error", "message": "保存消息失败，请稍后重试"},
                }
                return

            final_messages = messages + [
                AIMessage(content=decision.content or "", tool_calls=[first]),
                ToolMessage(
                    content=result_json,
                    tool_call_id=call_id,
                    name=name,
                ),
            ]

            async for event in self._stream_final(conversation_id, final_messages):
                yield event

    async def _stream_final(
        self, conversation_id: int, messages: list[BaseMessage]
    ) -> AsyncIterator[dict[str, Any]]:
        parts: list[str] = []
        try:
            async for chunk in self.final_model.astream(messages):
                text = chunk_text(chunk)
                if not text:
                    continue
                parts.append(text)
                yield {"event": "token", "data": {"delta": text}}
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "final model stream failed",
                extra={"conversation_id": conversation_id},
            )
            yield {
                "event": "error",
                "data": {
                    "code": "upstream_error",
                    "message": "模型服务暂时不可用，请稍后重试",
                },
            }
            return

        reply = "".join(parts)
        if not reply:
            yield {
                "event": "error",
                "data": {"code": "empty_response", "message": "模型未返回内容，请稍后重试"},
            }
            return

        try:
            async with self.session_factory() as session:
                repo = ConversationRepository(session)
                await repo.append_message(conversation_id, "assistant", reply)
                await session.commit()
        except Exception:
            logger.exception(
                "failed to persist final assistant",
                extra={"conversation_id": conversation_id},
            )
            yield {
                "event": "error",
                "data": {"code": "database_error", "message": "保存消息失败，请稍后重试"},
            }
            return

        yield {
            "event": "done",
            "data": {"conversation_id": conversation_id, "finish_reason": "stop"},
        }
