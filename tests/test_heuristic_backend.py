from src.metrics.hallucination import hallucination_risk
from src.metrics.heuristic_backend import score_heuristic


def test_faithful_answer_scores_higher_than_hallucinated_one():
    question = "Why did the ECS tasks restart?"
    context = "ECS task restart loop caused by health check timeout during RDS connection pool saturation."
    faithful_answer = "The tasks restarted due to a health check timeout during RDS connection pool saturation."
    hallucinated_answer = "The tasks restarted because of a memory leak fixed by rolling back the container image."

    faithful_score = score_heuristic(question, context, faithful_answer)
    hallucinated_score = score_heuristic(question, context, hallucinated_answer)

    assert faithful_score.faithfulness > hallucinated_score.faithfulness


def test_empty_answer_scores_zero():
    score = score_heuristic("question", "context", "")
    assert score.faithfulness == 0.0
    assert score.relevance == 0.0


def test_hallucination_risk_flags_low_faithfulness():
    assert hallucination_risk(0.2) == "high"
    assert hallucination_risk(0.9) == "low"
    assert hallucination_risk(0.5) == "low"
