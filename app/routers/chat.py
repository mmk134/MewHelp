import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.sse import EventSourceResponse

from app.config import Settings, get_settings
from app.context import required_fixed_tokens
from app.db.engine import get_sessionmaker_dependency
from app.llm import build_chat_model
from app.prompts import render_agent_system_prompt
from app.schemas import ChatRequest
from app.services.chat import (
    ChatService,
    ConversationLocks,
    ConversationNotFound,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["chat"])


def encode_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def get_conversation_locks(request: Request) -> ConversationLocks:
    return request.app.state.conversation_locks


def get_chat_service(
    request: Request,
    settings: Settings = Depends(get_settings),
    session_factory=Depends(get_sessionmaker_dependency),
    locks: ConversationLocks = Depends(get_conversation_locks),
) -> ChatService:
    return ChatService(
        session_factory=session_factory,
        decision_model=build_chat_model(settings, temperature=0),
        final_model=build_chat_model(settings),
        settings=settings,
        locks=locks,
    )


@router.post("/chat/stream")
async def chat_stream(
    payload: ChatRequest,
    settings: Settings = Depends(get_settings),
    service: ChatService = Depends(get_chat_service),
):
    system_prompt = render_agent_system_prompt(
        settings.brand_name,
        settings.service_channel,
    )
    input_budget = settings.llm_context_tokens - settings.llm_max_output_tokens
    if required_fixed_tokens(system_prompt, payload.message) > input_budget:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="消息超过上下文预算，请缩短后重试",
        )

    try:
        conversation_id = await service.open_conversation(payload.conversation_id)
    except ConversationNotFound:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="会话不存在，请开始新对话",
        )
    except Exception:
        logger.exception("failed to open conversation")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="数据库暂时不可用，请稍后重试",
        )

    async def event_stream() -> AsyncIterator[str]:
        yield encode_sse(
            "meta",
            {
                "conversation_id": conversation_id,
                "user_id": settings.demo_user_id,
            },
        )
        async for event in service.stream_turn(conversation_id, payload.message):
            yield encode_sse(event["event"], event["data"])

    return EventSourceResponse(
        event_stream(),
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
