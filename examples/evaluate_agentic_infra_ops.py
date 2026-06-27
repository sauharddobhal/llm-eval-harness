"""Evaluates real agentic-infra-ops output, not the synthetic eval_set.json bundled
with this repo.

This is the actual integration the two repos' READMEs both gesture at:
agentic-infra-ops's README points here for evaluation, and this repo's README says it
can use agentic-infra-ops "as the system under test." Until this script existed, that
was true only in prose, two repos mentioning each other, not two repos actually working
together. This runs agentic-infra-ops's real LangGraph pipeline in demo mode (so no
credentials are needed on either side), extracts the same (question, context, answer)
shape the heuristic and RAGAS backends already expect, and scores it for real.

Requires agentic-infra-ops to be checked out as a sibling directory, the same
repo-pairing convention wp2aws already uses for its cross-repo tfvars validation test.
If it isn't present, this script (and its test) say so clearly and skip rather than
failing confusingly.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

LLM_EVAL_HARNESS_ROOT = Path(__file__).resolve().parent.parent
AGENTIC_INFRA_OPS_PATH = LLM_EVAL_HARNESS_ROOT.parent / "agentic-infra-ops"

# This script lives in examples/, a subdirectory, not at the repo root like
# evaluate.py. Unlike evaluate.py (where Python's implicit sys.path[0] insertion of
# the script's own directory happens to be the repo root), this script needs its own
# repo root added explicitly so "from src.metrics..." below resolves correctly
# regardless of the current working directory it's invoked from.
sys.path.insert(0, str(LLM_EVAL_HARNESS_ROOT))

SAMPLE_INCIDENTS = [
    "p99 latency on checkout-api jumped from 80ms to 4200ms, ECS tasks restarting",
    "RDS Multi-AZ failover detected, application reconnect errors for 90 seconds",
    "EKS nodes going NotReady, disk pressure events firing",
    "ALB health checks failing intermittently on wp-prod-asg",
]


class AgenticInfraOpsNotFoundError(Exception):
    pass


def _load_agentic_infra_ops_run_incident():
    """Imports agentic-infra-ops's run_incident() from the sibling repo. Deferred into
    a function (rather than a top-level import) so importing this module doesn't fail
    immediately for anyone who has llm-eval-harness checked out standalone; only
    calling this function requires the sibling repo to be present.

    Both repos have a top-level package literally named "src". A first attempt at this
    function used sys.path insertion plus temporary sys.modules eviction/restoration
    around the import, which works for the import itself but breaks LangGraph's *lazy*
    type-hint resolution: that resolution happens when run_incident is later called,
    by which point the temporary eviction had already restored this repo's own "src"
    package, leaving agentic-infra-ops's defining module gone from the cache exactly
    when its forward references needed to be resolved. Confirmed by actually hitting
    a `NameError: name 'List' is not defined` from inside langgraph's internals, not
    guessed at. Loading agentic-infra-ops's package under a permanently unique alias
    instead avoids the collision without depending on import-order timing at all: the
    aliased package stays in sys.modules for the rest of the process, so lazy
    resolution against it keeps working whenever it actually happens.
    """
    if not AGENTIC_INFRA_OPS_PATH.exists():
        raise AgenticInfraOpsNotFoundError(
            f"agentic-infra-ops not found at {AGENTIC_INFRA_OPS_PATH}. This script "
            f"expects both repos checked out as sibling directories, the same "
            f"convention wp2aws uses for its cross-repo tfvars test. Clone "
            f"https://github.com/sauharddobhal/agentic-infra-ops alongside this repo."
        )

    import os

    os.environ["FORCE_DEMO_MODE"] = "true"  # zero credentials needed on either side

    alias = "agentic_infra_ops_src"
    if alias in sys.modules:
        return sys.modules[f"{alias}.graph"].run_incident

    src_dir = AGENTIC_INFRA_OPS_PATH / "src"

    pkg_spec = importlib.util.spec_from_file_location(
        alias, src_dir / "__init__.py", submodule_search_locations=[str(src_dir)]
    )
    pkg_module = importlib.util.module_from_spec(pkg_spec)
    sys.modules[alias] = pkg_module
    pkg_spec.loader.exec_module(pkg_module)

    graph_spec = importlib.util.spec_from_file_location(f"{alias}.graph", src_dir / "graph.py")
    graph_module = importlib.util.module_from_spec(graph_spec)
    sys.modules[f"{alias}.graph"] = graph_module
    graph_spec.loader.exec_module(graph_module)

    return graph_module.run_incident


def extract_eval_example(incident_id: str, raw_signal: str, state: dict) -> dict:
    """Converts agentic-infra-ops's IncidentState into the (question, context, answer)
    shape the heuristic and RAGAS backends already score, the same shape used by
    data/eval_set.json.
    """
    context = "\n".join(doc["text"] for doc in state.get("retrieved", []))
    answer_parts = [state.get("recommended_action", "")]
    if state.get("risk_note"):
        answer_parts.append(state["risk_note"])
    answer = " ".join(p for p in answer_parts if p)

    return {
        "id": incident_id,
        "question": raw_signal,
        "context": context,
        "answer": answer,
    }


def build_real_eval_set(run_incident_fn, incidents: list[str] | None = None) -> list[dict]:
    incidents = incidents if incidents is not None else SAMPLE_INCIDENTS
    examples = []
    for i, raw_signal in enumerate(incidents, start=1):
        state = run_incident_fn(raw_signal)
        examples.append(extract_eval_example(f"real-{i:02d}", raw_signal, state))
    return examples


def main() -> None:
    from src.metrics.hallucination import hallucination_risk
    from src.metrics.heuristic_backend import score_heuristic
    from src.report import ExampleResult, print_table

    run_incident = _load_agentic_infra_ops_run_incident()

    print("Running agentic-infra-ops's real LangGraph pipeline (demo mode) on "
          f"{len(SAMPLE_INCIDENTS)} sample incidents, then scoring the actual output...\n")

    eval_set = build_real_eval_set(run_incident)

    results = []
    for example in eval_set:
        score = score_heuristic(example["question"], example["context"], example["answer"])
        results.append(
            ExampleResult(
                id=example["id"],
                faithfulness=score.faithfulness,
                relevance=score.relevance,
                hallucination_risk=hallucination_risk(score.faithfulness),
            )
        )

    print_table(results, "heuristic, scoring REAL agentic-infra-ops demo-mode output")
    print(
        "\nThese examples came from actually running agentic-infra-ops's graph just "
        "now, not from the synthetic data/eval_set.json bundled with this repo."
    )


if __name__ == "__main__":
    main()
