import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.sse import EventSourceResponse
from langchain_core.messages import AIMessage, HumanMessage

from app.config import Settings, get_settings
from app.context import (
    ContextBudgetError,
    build_chat_messages,
    required_fixed_tokens,
)
from app.llm import get_chat_model
from app.prompts import render_system_prompt
from app.schemas import ChatRequest
from app.sessions import SessionStore

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["chat"])


def encode_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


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


def get_session_store(request: Request) -> SessionStore:
    return request.app.state.session_store


@router.post("/chat/stream")
async def chat_stream(
    payload: ChatRequest,
    settings: Settings = Depends(get_settings),
    model=Depends(get_chat_model),
    store: SessionStore = Depends(get_session_store),
):
    conversation_id = payload.conversation_id or uuid.uuid4().hex
    system_prompt = render_system_prompt(
        settings.brand_name,
        settings.service_channel,
    )
    input_budget = settings.llm_context_tokens - settings.llm_max_output_tokens

    if required_fixed_tokens(system_prompt, payload.message) > input_budget:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="消息超过上下文预算，请缩短后重试",
        )

    async def event_stream() -> AsyncIterator[str]:
        yield encode_sse("meta", {"conversation_id": conversation_id})

        lock = store.lock_for(conversation_id)
        async with lock:
            history = store.history(conversation_id)
            try:
                messages = build_chat_messages(
                    system_prompt=system_prompt,
                    history=history,
                    user_input=payload.message,
                    context_tokens=settings.llm_context_tokens,
                    max_output_tokens=settings.llm_max_output_tokens,
                )
            except ContextBudgetError:
                yield encode_sse(
                    "error",
                    {
                        "code": "context_budget",
                        "message": "消息超过上下文预算，请缩短后重试",
                    },
                )
                return

            parts: list[str] = []
            try:
                async for chunk in model.astream(messages):
                    text = chunk_text(chunk)
                    if not text:
                        continue
                    parts.append(text)
                    yield encode_sse("token", {"delta": text})
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "chat upstream failed",
                    extra={"conversation_id": conversation_id},
                )
                yield encode_sse(
                    "error",
                    {
                        "code": "upstream_error",
                        "message": "模型服务暂时不可用，请稍后重试",
                    },
                )
                return

            reply = "".join(parts)
            if not reply:
                yield encode_sse(
                    "error",
                    {
                        "code": "empty_response",
                        "message": "模型未返回内容，请稍后重试",
                    },
                )
                return

            store.commit_turn(
                conversation_id,
                HumanMessage(content=payload.message),
                AIMessage(content=reply),
            )
            yield encode_sse(
                "done",
                {
                    "conversation_id": conversation_id,
                    "finish_reason": "stop",
                },
            )

    return EventSourceResponse(
        event_stream(),
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
