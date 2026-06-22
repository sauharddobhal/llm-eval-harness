"""Derives a hallucination-risk flag from faithfulness and relevance scores.

Rather than a single opaque "hallucination score," this mirrors how teams actually triage
these results: a low-faithfulness answer is flagged regardless of how relevant it sounds,
because a confident, on-topic, unsupported claim is the dangerous case, not just an
off-topic one.
"""

from __future__ import annotations

FAITHFULNESS_HIGH_RISK_THRESHOLD = 0.5


def hallucination_risk(faithfulness: float) -> str:
    return "high" if faithfulness < FAITHFULNESS_HIGH_RISK_THRESHOLD else "low"
