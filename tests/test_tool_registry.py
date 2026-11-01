import asyncio
import json
import time

from langchain.tools import tool as langchain_tool
from pydantic import BaseModel, Field

from app.config import Settings
from app.tools.registry import (
    RegisteredTool,
    ToolExecutionResult,
    ToolRegistry,
    build_default_registry,
)
from app.tools.schemas import CreateTicketInput


class EchoInput(BaseModel):
    value: str = Field(min_length=1)


class EchoTool:
    def __init__(self, delay: float = 0.0, error: Exception | None = None):
        self.delay = delay
        self.error = error
        self.calls = 0

    async def ainvoke(self, args):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return {"echo": args["value"]}


def spec(tool, *, timeout=1.0, attempts=2) -> RegisteredTool:
    return RegisteredTool(
        name="echo",
        label="回显",
        tool=tool,
        input_schema=EchoInput,
        timeout_seconds=timeout,
        max_attempts=attempts,
    )


async def test_registry_success() -> None:
    tool = EchoTool()
    registry = ToolRegistry([spec(tool)])
    result = await registry.execute(
        {"name": "echo", "args": {"value": "x"}, "id": "call_1"}
    )
    assert result.ok is True
    assert result.data == {"echo": "x"}
    assert result.attempts == 1


async def test_registry_validation_error_is_not_retried() -> None:
    tool = EchoTool()
    registry = ToolRegistry([spec(tool, attempts=3)])
    result = await registry.execute(
        {"name": "echo", "args": {"value": ""}, "id": "call_1"}
    )
    assert result.ok is False
    assert result.error["type"] == "validation"
    assert result.attempts == 1
    assert tool.calls == 0


async def test_registry_timeout_retries() -> None:
    tool = EchoTool(delay=0.05)
    registry = ToolRegistry([spec(tool, timeout=0.01, attempts=2)])
    result = await registry.execute(
        {"name": "echo", "args": {"value": "x"}, "id": "call_1"}
    )
    assert result.ok is False
    assert result.error["type"] == "timeout"
    assert result.attempts == 2
    assert tool.calls == 2


async def test_registry_unknown_tool() -> None:
    registry = ToolRegistry([spec(EchoTool())])
    result = await registry.execute({"name": "missing", "args": {}, "id": "call_1"})
    assert result.ok is False
    assert result.error["type"] == "unknown_tool"


async def test_create_ticket_is_not_retried(test_sessionmaker) -> None:
    settings = Settings()
    registry = build_default_registry(test_sessionmaker, 1, settings)
    spec = registry.get_spec("create_ticket")
    assert spec is not None
    assert spec.max_attempts == 1
    assert {tool.name for tool in registry.tools} == {
        "query_order",
        "query_product",
        "query_logistics",
        "query_faq",
        "create_ticket",
    }


class SlowSyncInput(BaseModel):
    value: str = Field(min_length=1)


@langchain_tool(args_schema=SlowSyncInput)
def slow_sync_tool(value: str) -> dict:
    """同步阻塞 0.05 秒再回显，用于验证同步 @tool 超时。"""
    time.sleep(0.05)
    return {"echo": value}


class SlowAsyncInput(BaseModel):
    value: str = Field(min_length=1)


@langchain_tool(args_schema=SlowAsyncInput)
async def slow_async_tool(value: str) -> dict:
    """异步等待 0.05 秒再回显，用于验证异步 @tool 超时。"""
    await asyncio.sleep(0.05)
    return {"echo": value}


class RaisingTool:
    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, args) -> None:
        self.calls += 1
        raise RuntimeError("boom")


class TicketRaisingTool:
    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, args) -> None:
        self.calls += 1
        raise RuntimeError("ticket boom")


async def test_langchain_sync_tool_timeout() -> None:
    registry = ToolRegistry(
        [
            RegisteredTool(
                name="slow_sync",
                label="慢同步",
                tool=slow_sync_tool,
                input_schema=SlowSyncInput,
                timeout_seconds=0.01,
                max_attempts=2,
            )
        ]
    )
    result = await registry.execute(
        {"name": "slow_sync", "args": {"value": "x"}, "id": "call_1"}
    )
    assert result.ok is False
    assert result.error["type"] == "timeout"
    assert result.attempts == 2


async def test_langchain_async_tool_timeout() -> None:
    registry = ToolRegistry(
        [
            RegisteredTool(
                name="slow_async",
                label="慢异步",
                tool=slow_async_tool,
                input_schema=SlowAsyncInput,
                timeout_seconds=0.01,
                max_attempts=2,
            )
        ]
    )
    result = await registry.execute(
        {"name": "slow_async", "args": {"value": "x"}, "id": "call_1"}
    )
    assert result.ok is False
    assert result.error["type"] == "timeout"
    assert result.attempts == 2


async def test_registry_execution_error_retries() -> None:
    tool = RaisingTool()
    registry = ToolRegistry([spec(tool, attempts=2)])
    result = await registry.execute(
        {"name": "echo", "args": {"value": "x"}, "id": "call_1"}
    )
    assert result.ok is False
    assert result.error["type"] == "execution"
    assert result.attempts == 2
    assert tool.calls == 2


def test_execution_result_to_json_roundtrip() -> None:
    result = ToolExecutionResult(
        ok=True, tool="echo", data={"echo": "你好"}, attempts=1, duration_ms=5
    )
    payload = json.loads(result.to_json())
    assert payload["ok"] is True
    assert payload["data"] == {"echo": "你好"}


def test_execution_result_error_has_no_data_key() -> None:
    result = ToolExecutionResult(
        ok=False,
        tool="echo",
        error={"type": "timeout", "message": "工具执行超时"},
    )
    payload = result.to_dict()
    assert set(payload["error"]) == {"type", "message"}
    assert "data" not in payload


async def test_create_ticket_fake_is_not_retried() -> None:
    tool = TicketRaisingTool()
    registry = ToolRegistry(
        [
            RegisteredTool(
                name="create_ticket",
                label="创建工单",
                tool=tool,
                input_schema=CreateTicketInput,
                timeout_seconds=1.0,
                max_attempts=1,
            )
        ]
    )
    result = await registry.execute(
        {
            "name": "create_ticket",
            "args": {"description": "投诉物流", "ticket_type": "投诉"},
            "id": "call_1",
        }
    )
    assert result.ok is False
    assert result.error["type"] == "execution"
    assert result.attempts == 1
    assert tool.calls == 1
