import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.tools.business import build_business_tools
from app.tools.mock_data import query_logistics, query_order, query_product
from app.tools.schemas import (
    CreateTicketInput,
    QueryFAQInput,
    QueryLogisticsInput,
    QueryOrderInput,
    QueryProductInput,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RegisteredTool:
    name: str
    label: str
    tool: Any
    input_schema: type[BaseModel]
    timeout_seconds: float
    max_attempts: int


@dataclass
class ToolExecutionResult:
    ok: bool
    tool: str
    data: Any = None
    error: dict[str, str] | None = None
    attempts: int = 1
    duration_ms: int = 0

    def to_dict(self) -> dict:
        payload = {
            "ok": self.ok,
            "tool": self.tool,
            "attempts": self.attempts,
            "duration_ms": self.duration_ms,
        }
        if self.ok:
            payload["data"] = self.data
        else:
            payload["error"] = self.error
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, default=str)


class ToolRegistry:
    def __init__(self, specs: list[RegisteredTool]) -> None:
        self._specs = {spec.name: spec for spec in specs}

    @property
    def tools(self) -> list:
        return [spec.tool for spec in self._specs.values()]

    def label_for(self, name: str) -> str:
        spec = self._specs.get(name)
        return spec.label if spec else name

    def get_spec(self, name: str) -> RegisteredTool | None:
        return self._specs.get(name)

    async def execute(self, tool_call: dict) -> ToolExecutionResult:
        name = str(tool_call.get("name") or "")
        args = tool_call.get("args") or {}
        spec = self._specs.get(name)
        if spec is None:
            return ToolExecutionResult(
                ok=False,
                tool=name,
                error={"type": "unknown_tool", "message": "未知工具"},
            )

        try:
            validated = spec.input_schema.model_validate(args)
        except ValidationError:
            return ToolExecutionResult(
                ok=False,
                tool=name,
                error={"type": "validation", "message": "工具参数校验失败"},
            )

        started = time.perf_counter()
        last_error = ("execution", "工具执行失败")
        for attempt in range(1, spec.max_attempts + 1):
            try:
                data = await asyncio.wait_for(
                    spec.tool.ainvoke(validated.model_dump()),
                    timeout=spec.timeout_seconds,
                )
                duration_ms = int((time.perf_counter() - started) * 1000)
                return ToolExecutionResult(
                    ok=True,
                    tool=name,
                    data=data,
                    attempts=attempt,
                    duration_ms=duration_ms,
                )
            except asyncio.TimeoutError:
                logger.info(
                    "tool execution timed out",
                    extra={"tool": name, "attempt": attempt},
                )
                last_error = ("timeout", "工具执行超时")
            except Exception:
                logger.exception("tool execution failed", extra={"tool": name})
                last_error = ("execution", "工具执行失败")

            if attempt < spec.max_attempts:
                await asyncio.sleep(0.1)

        duration_ms = int((time.perf_counter() - started) * 1000)
        return ToolExecutionResult(
            ok=False,
            tool=name,
            error={"type": last_error[0], "message": last_error[1]},
            attempts=spec.max_attempts,
            duration_ms=duration_ms,
        )


def build_default_registry(
    session_factory,
    conversation_id: int,
    settings: Settings,
) -> ToolRegistry:
    faq_tool, ticket_tool = build_business_tools(session_factory, conversation_id)
    return ToolRegistry(
        [
            RegisteredTool(
                name="query_order",
                label="订单查询",
                tool=query_order,
                input_schema=QueryOrderInput,
                timeout_seconds=settings.tool_timeout_seconds,
                max_attempts=settings.tool_max_attempts,
            ),
            RegisteredTool(
                name="query_product",
                label="商品查询",
                tool=query_product,
                input_schema=QueryProductInput,
                timeout_seconds=settings.tool_timeout_seconds,
                max_attempts=settings.tool_max_attempts,
            ),
            RegisteredTool(
                name="query_logistics",
                label="物流查询",
                tool=query_logistics,
                input_schema=QueryLogisticsInput,
                timeout_seconds=settings.tool_timeout_seconds,
                max_attempts=settings.tool_max_attempts,
            ),
            RegisteredTool(
                name="query_faq",
                label="FAQ 查询",
                tool=faq_tool,
                input_schema=QueryFAQInput,
                timeout_seconds=settings.tool_timeout_seconds,
                max_attempts=settings.tool_max_attempts,
            ),
            RegisteredTool(
                name="create_ticket",
                label="创建工单",
                tool=ticket_tool,
                input_schema=CreateTicketInput,
                timeout_seconds=settings.tool_timeout_seconds,
                max_attempts=1,
            ),
        ]
    )
