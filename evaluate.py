#!/usr/bin/env python
"""CLI entrypoint.

    python evaluate.py                 # heuristic backend, no credentials needed
    python evaluate.py --backend ragas  # real LLM-judged backend via Bedrock, falls back
                                         # to heuristic automatically if unavailable
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.metrics.hallucination import hallucination_risk
from src.metrics.heuristic_backend import score_heuristic
from src.report import ExampleResult, export_json, print_table

DATA_PATH = Path(__file__).resolve().parent / "data" / "eval_set.json"


def _load_dataset() -> list[dict]:
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def _run_heuristic(dataset: list[dict]) -> list[ExampleResult]:
    results = []
    for item in dataset:
        score = score_heuristic(item["question"], item["context"], item["answer"])
        results.append(
            ExampleResult(
                id=item["id"],
                faithfulness=score.faithfulness,
                relevance=score.relevance,
                hallucination_risk=hallucination_risk(score.faithfulness),
            )
        )
    return results


def _run_ragas(dataset: list[dict]) -> list[ExampleResult]:
    from src.metrics.ragas_backend import score_ragas

    results = []
    for item in dataset:
        score = score_ragas(item["question"], item["context"], item["answer"])
        results.append(
            ExampleResult(
                id=item["id"],
                faithfulness=score.faithfulness,
                relevance=score.relevance,
                hallucination_risk=hallucination_risk(score.faithfulness),
            )
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the llm-eval-harness.")
    parser.add_argument(
        "--backend",
        choices=["heuristic", "ragas"],
        default="heuristic",
        help="Scoring backend to use. 'ragas' falls back to heuristic if unavailable.",
    )
    parser.add_argument(
        "--export",
        default=None,
        help="Optional path to export results as JSON.",
    )
    args = parser.parse_args()

    dataset = _load_dataset()

    if args.backend == "ragas":
        from src.metrics.ragas_backend import ragas_backend_available

        if ragas_backend_available():
            try:
                results = _run_ragas(dataset)
                backend_label = "ragas (Bedrock LLM-judged)"
            except Exception as exc:  # noqa: BLE001, intentional broad catch for fallback
                print(f"[WARNING] RAGAS backend failed at runtime ({exc}); "
                      f"falling back to heuristic.")
                results = _run_heuristic(dataset)
                backend_label = "heuristic (no LLM credentials detected)"
        else:
            print("[WARNING] RAGAS backend unavailable (missing dependencies or AWS "
                  "credentials); falling back to heuristic.")
            results = _run_heuristic(dataset)
            backend_label = "heuristic (no LLM credentials detected)"
    else:
        results = _run_heuristic(dataset)
        backend_label = "heuristic (no LLM credentials detected)"

    print_table(results, backend_label)

    if "heuristic" in backend_label:
        print(
            "\n[HEURISTIC MODE] Scores above are a lexical-overlap approximation, not an "
            "LLM-judged RAGAS evaluation. See README 'Running with the RAGAS / Bedrock "
            "backend' for the real evaluation path."
        )

    if args.export:
        export_json(results, args.export)
        print(f"\nExported results to {args.export}")


if __name__ == "__main__":
    main()
