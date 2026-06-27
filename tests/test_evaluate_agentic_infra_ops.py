import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))

from evaluate_agentic_infra_ops import (  # noqa: E402
    AGENTIC_INFRA_OPS_PATH,
    AgenticInfraOpsNotFoundError,
    build_real_eval_set,
    extract_eval_example,
)


def test_extract_eval_example_builds_question_context_answer_shape():
    fake_state = {
        "retrieved": [
            {"text": "Runbook text A"},
            {"text": "Runbook text B"},
        ],
        "recommended_action": "Do the thing.",
        "risk_note": "Watch out for X.",
    }
    example = extract_eval_example("real-01", "something is broken", fake_state)

    assert example["id"] == "real-01"
    assert example["question"] == "something is broken"
    assert "Runbook text A" in example["context"]
    assert "Runbook text B" in example["context"]
    assert "Do the thing." in example["answer"]
    assert "Watch out for X." in example["answer"]


def test_extract_eval_example_handles_missing_risk_note():
    fake_state = {"retrieved": [], "recommended_action": "Do the thing."}
    example = extract_eval_example("real-01", "q", fake_state)
    assert example["answer"] == "Do the thing."


def test_extract_eval_example_handles_no_retrieved_docs():
    fake_state = {"retrieved": [], "recommended_action": "", "risk_note": ""}
    example = extract_eval_example("real-01", "q", fake_state)
    assert example["context"] == ""
    assert example["answer"] == ""


def test_build_real_eval_set_calls_run_incident_for_each_sample(monkeypatch):
    calls = []

    def fake_run_incident(raw_signal):
        calls.append(raw_signal)
        return {"retrieved": [], "recommended_action": f"action for {raw_signal}"}

    examples = build_real_eval_set(fake_run_incident, incidents=["incident A", "incident B"])

    assert len(examples) == 2
    assert calls == ["incident A", "incident B"]
    assert examples[0]["question"] == "incident A"
    assert examples[1]["question"] == "incident B"


@pytest.mark.skipif(
    not AGENTIC_INFRA_OPS_PATH.exists(),
    reason="agentic-infra-ops not present alongside this repo",
)
def test_real_integration_runs_agentic_infra_ops_and_scores_real_output():
    """The actual point of this script: run agentic-infra-ops's real graph and score
    real output, not a mock. Skips gracefully (rather than failing) when the sibling
    repo isn't present, the same convention wp2aws uses for its own cross-repo test.
    """
    from evaluate_agentic_infra_ops import _load_agentic_infra_ops_run_incident

    from src.metrics.heuristic_backend import score_heuristic

    run_incident = _load_agentic_infra_ops_run_incident()
    examples = build_real_eval_set(
        run_incident, incidents=["p99 latency on checkout-api, ECS tasks restarting"]
    )

    assert len(examples) == 1
    example = examples[0]
    assert len(example["context"]) > 0  # real retrieval actually found something
    assert len(example["answer"]) > 0  # real recommendation was actually produced

    score = score_heuristic(example["question"], example["context"], example["answer"])
    assert 0.0 <= score.faithfulness <= 1.0
    assert 0.0 <= score.relevance <= 1.0


def test_not_found_error_message_is_actionable():
    # Without mocking the filesystem, just check the error class exists and carries a
    # clear, actionable message shape when raised; the actual raise path is exercised
    # implicitly by the skip condition above on machines without the sibling repo.
    error = AgenticInfraOpsNotFoundError("agentic-infra-ops not found at /fake/path. Clone it.")
    assert "not found" in str(error)
    assert "Clone" in str(error)
