import asyncio
import json
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import get_settings
from app.llm import build_chat_model
from app.prompts import render_system_prompt

CASES_PATH = Path(__file__).with_name("chat_cases.jsonl")


def load_cases() -> list[dict]:
    return [
        json.loads(line)
        for line in CASES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def message_text(response: object) -> str:
    text = getattr(response, "text", None)
    if isinstance(text, str) and text:
        return text
    content = getattr(response, "content", "")
    return content if isinstance(content, str) else str(content)


async def evaluate() -> int:
    settings = get_settings()
    model = build_chat_model(settings, temperature=settings.llm_temperature)
    system_prompt = render_system_prompt(
        settings.brand_name,
        settings.service_channel,
    )
    cases = load_cases()
    failures = 0

    for case in cases:
        try:
            response = await model.ainvoke(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=case["message"]),
                ]
            )
        except Exception as exc:
            failures += 1
            print(f"[ERROR] {case['id']}: {type(exc).__name__}: {exc}")
            continue
        reply = message_text(response)
        forbidden_hits = [
            phrase for phrase in case["forbidden_any"] if phrase in reply
        ]
        required_hits = [
            phrase for phrase in case["required_any"] if phrase in reply
        ]
        passed = not forbidden_hits and (
            not case["required_any"] or bool(required_hits)
        )
        failures += int(not passed)
        print(f"\n[{case['id']}] {'PASS' if passed else 'FAIL'}")
        print(f"user: {case['message']}")
        print(f"assistant: {reply}")
        print(f"required_hits={required_hits}")
        print(f"forbidden_hits={forbidden_hits}")

    print("\n=== chat eval summary ===")
    print(f"temperature={settings.llm_temperature}")
    print(f"total={len(cases)} failures={failures}")
    print(f"gate={'PASS' if failures == 0 else 'FAIL'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(evaluate()))
