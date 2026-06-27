"""Aggregates per-example scores into a printable table and a JSON export."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class ExampleResult:
    id: str
    faithfulness: float
    relevance: float
    hallucination_risk: str


def print_table(results: list[ExampleResult], backend: str) -> None:
    print(f"\nEvaluating {len(results)} examples with backend: {backend}\n")
    # Size the ID column to the longest actual ID rather than a hardcoded width; the
    # original hardcoded width of 6 happened to fit "ex01"-style IDs but silently
    # overflowed and garbled the table for longer ones like "real-01", caught by
    # actually running this against real IDs, not just the original synthetic set.
    id_width = max(len("ID"), max((len(r.id) for r in results), default=0)) + 2
    print(f"{'ID':<{id_width}}{'Faithfulness':<14}{'Relevance':<12}{'Hallucination Risk':<20}")
    for r in results:
        print(f"{r.id:<{id_width}}{r.faithfulness:<14}{r.relevance:<12}{r.hallucination_risk:<20}")

    avg_faithfulness = round(sum(r.faithfulness for r in results) / len(results), 2)
    avg_relevance = round(sum(r.relevance for r in results) / len(results), 2)
    high_risk_count = sum(1 for r in results if r.hallucination_risk == "high")

    print(
        f"\nAggregate: faithfulness={avg_faithfulness}  relevance={avg_relevance}  "
        f"flagged_high_risk={high_risk_count}/{len(results)}"
    )


def export_json(results: list[ExampleResult], path: str) -> None:
    Path(path).write_text(
        json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8"
    )
