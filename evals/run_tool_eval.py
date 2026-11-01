import asyncio
import json
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import get_settings
from app.db.engine import get_sessionmaker
from app.llm import build_chat_model
from app.prompts import render_agent_system_prompt
from app.tools.registry import build_default_registry

CASES_PATH = Path(__file__).with_name("tool_cases.jsonl")


def load_cases():
    return [
        json.loads(line)
        for line in CASES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


async def evaluate() -> int:
    settings = get_settings()
    registry = build_default_registry(get_sessionmaker(), 1, settings)
    model = build_chat_model(settings, temperature=0).bind_tools(registry.tools)
    system_prompt = render_agent_system_prompt(
        settings.brand_name,
        settings.service_channel,
    )
    cases = load_cases()
    correct = 0

    for case in cases:
        response = await model.ainvoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=case["message"]),
            ]
        )
        calls = list(getattr(response, "tool_calls", []) or [])
        selected = calls[0]["name"] if calls else None
        expected = case["expected_tool"]
        ok = selected == expected
        correct += int(ok)
        print(
            f"[{'OK' if ok else 'DIFF'}] {case['id']}: "
            f"selected={selected} expected={expected} "
            f"args={calls[0]['args'] if calls else None}"
        )

        if selected == "query_faq" and calls:
            result = await registry.execute(calls[0])
            print(f"  faq_result={result.to_dict()}")

    total = len(cases)
    print("\n=== tool-selection eval ===")
    print(f"total={total} correct={correct} accuracy={correct / total:.1%}")
    passed = correct / total >= 0.9
    print(f"gate={'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(evaluate()))
