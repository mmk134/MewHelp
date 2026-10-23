import asyncio
import json
from pathlib import Path

from app.config import get_settings
from app.llm import build_structured_model
from app.prompts import render_extraction_prompt
from app.schemas import AfterSalesInfo

CASES_PATH = Path(__file__).with_name("after_sales_cases.jsonl")


def load_cases() -> list[dict]:
    return [
        json.loads(line)
        for line in CASES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def normalize_order_id(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip()
    return normalized or None


async def evaluate() -> int:
    settings = get_settings()
    model = build_structured_model(settings)
    cases = load_cases()

    parse_ok = 0
    order_ok = 0
    issue_ok = 0
    resolution_ok = 0

    for case in cases:
        try:
            result = await model.ainvoke(
                render_extraction_prompt(case["text"])
            )
            if not isinstance(result, AfterSalesInfo):
                result = AfterSalesInfo.model_validate(result)
            parse_ok += 1
        except Exception as exc:
            print(f"[PARSE FAIL] {case['id']}: {type(exc).__name__}: {exc}")
            continue

        order_match = normalize_order_id(result.order_id) == normalize_order_id(
            case["expected_order_id"]
        )
        issue_match = result.issue_type.value == case["expected_issue_type"]
        keywords = case["expected_resolution_keywords"]
        if keywords:
            resolution_match = any(
                keyword in (result.expected_resolution or "")
                for keyword in keywords
            )
        else:
            resolution_match = result.expected_resolution is None

        order_ok += int(order_match)
        issue_ok += int(issue_match)
        resolution_ok += int(resolution_match)
        status = "OK" if order_match and issue_match and resolution_match else "DIFF"
        print(
            f"[{status}] {case['id']}: "
            f"order={result.order_id!r} "
            f"issue={result.issue_type.value} "
            f"resolution={result.expected_resolution!r}"
        )

    total = len(cases)
    print("\n=== after-sales eval summary ===")
    print(f"total={total}")
    print(f"parse_ok={parse_ok}/{total}")
    print(f"order_ok={order_ok}/{total}")
    print(f"issue_ok={issue_ok}/{total}")
    print(f"resolution_ok={resolution_ok}/{total}")

    passed = (
        total > 0
        and parse_ok == total
        and order_ok / total >= 0.9
        and issue_ok / total >= 0.9
        and resolution_ok / total >= 0.9
    )
    print(f"gate={'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(evaluate()))
