import asyncio

from pydantic import BaseModel, Field

from app.config import Settings
from app.tools.registry import RegisteredTool, ToolRegistry, build_default_registry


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
