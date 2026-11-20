"""Recall eval for the vector knowledge base (spec §12.2).

Runs against the real SiliconFlow embedder and the real Milvus Lite store, using
the same :class:`~app.knowledge.retrieval.KnowledgeRetriever` the online
``query_faq`` tool uses.  For every case it prints the top-1 chunk, its cosine
score and the verdict, then the three-gate summary:

    Top-1 >= 0.75 and Top-3 >= 0.90 and every negative case found=false

Afterwards it sweeps ``KB_MIN_SCORE`` over ``[0.20, 0.25, 0.30, 0.35, 0.40,
0.45, 0.50, 0.55, 0.60]``.  Each case is embedded once and the same raw hits are
re-filtered for every threshold, so the nine rows cost no extra embedding calls.
Two candidates are printed: the spec §12.2 rule ("largest threshold where the
positives' Top-1 does not drop and every negative is still rejected") and the
margin-optimal value (the sweep point closest to the midpoint between the worst
negative's Top-1 and the weakest positive's Top-1, which balances the two
margins).  The gate itself is judged on the configured
``settings.kb_min_score``, i.e. exactly what production would use.

Exit code 0 when the gate passes, 1 otherwise.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from app.config import get_settings
from app.db.engine import dispose_engine
from app.knowledge.retrieval import KnowledgeRetriever, RetrievedChunk
from app.knowledge.service import KnowledgeService, build_knowledge_service

CASES_PATH = Path(__file__).with_name("kb_cases.jsonl")

THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
# The sweep needs a little headroom over ``kb_top_k`` so a threshold can be
# judged on the same ranked list the gate would have seen.
SWEEP_LIMIT = 5


def load_cases() -> list[dict]:
    return [
        json.loads(line)
        for line in CASES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def hit(chunk: RetrievedChunk, case: dict) -> bool:
    """The single hit predicate of spec §12.2."""
    section = (case.get("expect_section") or "").strip().lower()
    if section and section in chunk.section_path.lower():
        return True
    return any(keyword in chunk.answer for keyword in (case.get("expect_any") or []))


def _top1_fields(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "top1_section=None score=None"
    return f"top1_section={chunks[0].section_path!r} score={chunks[0].score:.4f}"


async def sweep(
    retriever: KnowledgeRetriever,
    cases: list[dict],
    positives: list[dict],
    negatives: list[dict],
    *,
    configured: float,
) -> float:
    """Print the threshold sweep and return the suggested ``KB_MIN_SCORE``."""
    # One embedding per case, then re-filter the same ranked list per threshold.
    sweep_retriever = KnowledgeRetriever(
        session_factory=retriever.session_factory,
        embedder=retriever.embedder,
        store=retriever.store,
        top_k=SWEEP_LIMIT,
        min_score=0.0,
    )
    raw: dict[str, list[RetrievedChunk]] = {}
    for case in cases:
        raw[case["id"]] = await sweep_retriever.search(case["query"])

    print("\n=== KB_MIN_SCORE sweep ===")
    rows: list[tuple[float, int, int, int]] = []
    for threshold in THRESHOLDS:
        top1 = top3 = rejected = 0
        for case in positives:
            filtered = [c for c in raw[case["id"]] if c.score >= threshold]
            if filtered and hit(filtered[0], case):
                top1 += 1
            if any(hit(c, case) for c in filtered[:3]):
                top3 += 1
        for case in negatives:
            if not [c for c in raw[case["id"]] if c.score >= threshold]:
                rejected += 1
        rows.append((threshold, top1, top3, rejected))
        print(
            f"threshold={threshold:.2f} "
            f"positives_top1={top1}/{len(positives)} "
            f"positives_top3={top3}/{len(positives)} "
            f"negatives_rejected={rejected}/{len(negatives)}"
        )

    best_top1 = rows[0][1]
    eligible = [t for t, top1, _top3, rejected in rows
                if top1 == best_top1 and rejected == len(negatives)]
    spec_max = max(eligible) if eligible else configured
    print(
        f"best_positives_top1={best_top1}/{len(positives)} "
        f"spec_max_eligible_KB_MIN_SCORE={spec_max:.2f}"
    )

    weakest_positive, weakest_positive_id = min(
        (raw[case["id"]][0].score, case["id"])
        for case in positives
        if raw[case["id"]]
    )
    worst_negative, worst_negative_id = max(
        (raw[case["id"]][0].score, case["id"])
        for case in negatives
        if raw[case["id"]]
    )
    midpoint = (worst_negative + weakest_positive) / 2
    margin_optimal = min(THRESHOLDS, key=lambda value: abs(value - midpoint))
    print(
        f"weakest_positive_top1={weakest_positive:.4f} "
        f"({weakest_positive_id}) "
        f"positive_margin_at_configured={weakest_positive - configured:+.4f}"
    )
    print(
        f"worst_negative_top1={worst_negative:.4f} ({worst_negative_id}) "
        f"negative_margin_at_configured={configured - worst_negative:+.4f}"
    )
    print(
        f"margin_midpoint={midpoint:.4f} "
        f"margin_optimal_KB_MIN_SCORE={margin_optimal:.2f} "
        f"configured_KB_MIN_SCORE={configured:.2f}"
    )
    if abs(margin_optimal - configured) > 1e-9:
        print(
            f"NOTE: the gate-balanced value is KB_MIN_SCORE={margin_optimal:.2f} "
            "(the configured value differs)."
        )
    return margin_optimal


async def evaluate(service: KnowledgeService) -> int:
    retriever = service.retriever
    cases = load_cases()
    positives = [case for case in cases if case["expect_found"]]
    negatives = [case for case in cases if not case["expect_found"]]

    top1_hits = 0
    top3_hits = 0
    negatives_ok = 0
    for case in cases:
        chunks = await retriever.search(case["query"])
        if case["expect_found"]:
            top1_hit = bool(chunks) and hit(chunks[0], case)
            top3_hit = any(hit(chunk, case) for chunk in chunks[:3])
            top1_hits += int(top1_hit)
            top3_hits += int(top3_hit)
            print(
                f"[POS] {case['id']} query={case['query']} "
                f"{_top1_fields(chunks)} "
                f"top1_hit={top1_hit} top3_hit={top3_hit} "
                f"verdict={'HIT' if top1_hit else 'MISS'}"
            )
        else:
            found = bool(chunks)
            negatives_ok += int(not found)
            print(
                f"[NEG] {case['id']} query={case['query']} found={found} "
                f"{_top1_fields(chunks)} "
                f"verdict={'PASS' if not found else 'FAIL'}"
            )

    top1_rate = top1_hits / len(positives)
    top3_rate = top3_hits / len(positives)
    all_negatives_rejected = negatives_ok == len(negatives)
    print("\n=== recall eval ===")
    print(
        f"positives={len(positives)} top1={top1_hits}/{len(positives)} "
        f"({top1_rate:.1%}) top3={top3_hits}/{len(positives)} "
        f"({top3_rate:.1%}) negatives_rejected={negatives_ok}/{len(negatives)}"
    )
    print(f"configured_KB_MIN_SCORE={get_settings().kb_min_score:.2f}")
    passed = (
        top1_rate >= 0.75 and top3_rate >= 0.90 and all_negatives_rejected
    )
    print(f"gate={'PASS' if passed else 'FAIL'}")

    await sweep(
        retriever,
        cases,
        positives,
        negatives,
        configured=get_settings().kb_min_score,
    )
    return 0 if passed else 1


async def main() -> int:
    settings = get_settings()
    service: KnowledgeService | None = None
    try:
        service = build_knowledge_service(settings)
        return await evaluate(service)
    finally:
        if service is not None:
            await service.aclose()
        await dispose_engine()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
