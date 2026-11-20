"""Annotation eval for the chat-mining prompt (spec §12.3).

The mining pipeline is a pure prompt task, so instead of unit-testing it the
annotated cases are scored with a real DeepSeek call.  Each case goes through the
*production* extraction path -- :func:`app.knowledge.prompts.render_mining_prompt`
is rendered by :func:`app.knowledge.mining.extract_pairs` with the shipped prompt
-- so this never drifts from what the CLI actually sends.

Three gates must hold for every case:

1. every ``must_extract`` question appears in the extracted questions
   (normalized substring match);
2. no ``must_not_extract`` question appears;
3. nothing is fabricated: every extracted answer must contain, after
   normalization, a contiguous fragment of at least ``FRAGMENT_LEN`` characters
   that also occurs in the transcript.

Exit code 0 when all cases pass, 1 otherwise.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from app.config import get_settings
from app.knowledge.mining import extract_pairs
from app.knowledge.repository import normalize_question
from app.llm import build_chat_model

CASES_PATH = Path(__file__).with_name("mining_cases.jsonl")

#: Minimum contiguous transcript fragment an extracted answer must quote.
FRAGMENT_LEN = 6


def load_cases() -> list[dict]:
    return [
        json.loads(line)
        for line in CASES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def render_transcript(messages: list[dict]) -> str:
    """Render one case's transcript with the prompt's 用户/客服 line format."""
    lines = []
    for message in messages:
        role = "用户" if message["role"] == "user" else "客服"
        lines.append(f"{role}: {message['content']}")
    return "\n".join(lines)


def contains_transcript_fragment(answer: str, transcript: str) -> bool:
    """True when ``answer`` has a normalized ``FRAGMENT_LEN``-char transcript run.

    Equivalently: some contiguous run of ``FRAGMENT_LEN`` normalized characters of
    the answer also occurs in the normalized transcript.  Any longer shared
    fragment implies such a run.
    """
    normalized_answer = normalize_question(answer)
    normalized_transcript = normalize_question(transcript)
    if len(normalized_answer) < FRAGMENT_LEN:
        return False
    return any(
        normalized_answer[start : start + FRAGMENT_LEN] in normalized_transcript
        for start in range(len(normalized_answer) - FRAGMENT_LEN + 1)
    )


async def evaluate() -> int:
    settings = get_settings()
    # temperature 0: extraction is judged as a deterministic annotation task.
    llm = build_chat_model(settings, temperature=0)
    cases = load_cases()
    failures = 0

    print(f"temperature=0 model={settings.llm_model}")
    for case in cases:
        transcript = render_transcript(case["transcript"])
        pairs = await extract_pairs(transcript, llm=llm)
        normalized_questions = [normalize_question(pair.question) for pair in pairs]

        missing = [
            expected
            for expected in case["must_extract"]
            if not any(
                normalize_question(expected) in question
                for question in normalized_questions
            )
        ]
        forbidden = [
            unexpected
            for unexpected in case["must_not_extract"]
            if any(
                normalize_question(unexpected) in question
                for question in normalized_questions
            )
        ]
        fabricated = [
            pair
            for pair in pairs
            if not contains_transcript_fragment(pair.answer, transcript)
        ]

        passed = not missing and not forbidden and not fabricated
        failures += int(not passed)
        print(f"\n[{case['id']}] {'PASS' if passed else 'FAIL'} extracted={len(pairs)}")
        for index, pair in enumerate(pairs, start=1):
            print(f"  {index}. Q: {pair.question}")
            print(f"     A: {pair.answer}")
        print(f"  must_extract_missing={missing}")
        print(f"  must_not_extract_hits={forbidden}")
        print(f"  fabricated_answers={[pair.question for pair in fabricated]}")

    print("\n=== mining eval summary ===")
    print(f"total={len(cases)} failures={failures}")
    print(f"gate={'PASS' if failures == 0 else 'FAIL'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(evaluate()))
