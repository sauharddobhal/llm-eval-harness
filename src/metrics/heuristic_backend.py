"""Dependency-free heuristic approximation of faithfulness and answer-relevance scoring.

This is NOT a substitute for an LLM-judged evaluation. It exists so the harness runs
end to end with zero API keys, using lexical overlap as a rough proxy:

- Faithfulness: what fraction of the answer's content words are traceable to words that
  also appear in the retrieved context. A low score suggests the answer introduces claims
  the context doesn't support, a reasonable (if blunt) proxy for hallucination.
- Relevance: what fraction of the answer's content words overlap with the question's
  content words, as a rough proxy for "does this answer address what was asked."

Both scores are 0-1. See README for why this is explicitly labeled as an approximation,
not a faithfulness/relevance judgment equivalent to a real RAGAS LLM-judged run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of", "and",
    "or", "in", "on", "for", "with", "as", "that", "this", "it", "its", "by", "at",
    "from", "than", "not", "but", "so", "if", "then", "such", "do", "does", "did",
    "can", "could", "should", "would", "will", "shall", "may", "might", "while",
    "before", "after", "into", "via", "rather", "since", "because", "without",
}


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z0-9\-]+", text.lower())
    return {w for w in words if w not in _STOPWORDS and len(w) > 2}


@dataclass
class HeuristicScore:
    faithfulness: float
    relevance: float


def score_heuristic(question: str, context: str, answer: str) -> HeuristicScore:
    answer_words = _tokenize(answer)
    context_words = _tokenize(context)
    question_words = _tokenize(question)

    if not answer_words:
        return HeuristicScore(faithfulness=0.0, relevance=0.0)

    supported = answer_words & context_words
    faithfulness = round(len(supported) / len(answer_words), 2)

    addressed = answer_words & question_words
    relevance = round(len(addressed) / max(len(question_words), 1), 2)

    return HeuristicScore(faithfulness=faithfulness, relevance=relevance)
