import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain.tools import tool
from langchain_core.messages import HumanMessage

from app.config import get_settings
from app.llm import build_chat_model


@tool
def echo_order(order_id: str) -> str:
    """Return a mock order status for an order id."""
    return f"订单 {order_id} 已发货"


async def main() -> None:
    model = build_chat_model(get_settings(), temperature=0).bind_tools([echo_order])
    response = await model.ainvoke(
        [HumanMessage(content="帮我查一下订单 1001 的物流状态")]
    )
    print(response.tool_calls)
    if not response.tool_calls:
        raise SystemExit("UPSTREAM_DID_NOT_RETURN_TOOL_CALLS")
    if response.tool_calls[0]["name"] != "echo_order":
        raise SystemExit(f"UNEXPECTED_TOOL: {response.tool_calls[0]['name']}")
    if response.tool_calls[0]["args"].get("order_id") != "1001":
        raise SystemExit(f"UNEXPECTED_ARGS: {response.tool_calls[0]['args']}")


if __name__ == "__main__":
    asyncio.run(main())
