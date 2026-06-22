"""RAGAS-backed faithfulness and answer-relevance scoring, judged by a real LLM.

Wired to Amazon Bedrock via RAGAS's LangChain LLM wrapper rather than RAGAS's OpenAI
default, to match the rest of this portfolio's AWS-first stack. This is a less common
RAGAS configuration than the documentation defaults to, so treat this as a working
starting point to adapt rather than a battle-tested integration; the heuristic backend
is the one guaranteed to run unmodified.

Raises ImportError or RuntimeError if RAGAS isn't installed or Bedrock credentials
aren't configured; the caller (evaluate.py) is responsible for catching that and falling
back to the heuristic backend.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class RagasScore:
    faithfulness: float
    relevance: float


def _build_ragas_llm():
    from langchain_aws import ChatBedrock
    from ragas.llms import LangchainLLMWrapper

    chat = ChatBedrock(
        model_id=os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20241022-v2:0"),
        region_name=os.getenv("AWS_REGION", "us-east-1"),
    )
    return LangchainLLMWrapper(chat)


def _build_ragas_embeddings():
    from langchain_aws import BedrockEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper

    embeddings = BedrockEmbeddings(region_name=os.getenv("AWS_REGION", "us-east-1"))
    return LangchainEmbeddingsWrapper(embeddings)


def score_ragas(question: str, context: str, answer: str) -> RagasScore:
    """Scores a single example with RAGAS's faithfulness and answer_relevancy metrics.

    Imports are deliberately deferred into this function rather than at module level, so
    that simply importing this module doesn't require ragas/langchain_aws to be
    installed; only calling this function does. That keeps the heuristic-only path light.
    """
    from datasets import Dataset
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import answer_relevancy, faithfulness

    llm = _build_ragas_llm()
    embeddings = _build_ragas_embeddings()

    dataset = Dataset.from_dict(
        {
            "question": [question],
            "contexts": [[context]],
            "answer": [answer],
        }
    )

    result = ragas_evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=llm,
        embeddings=embeddings,
    )
    row = result.to_pandas().iloc[0]
    return RagasScore(
        faithfulness=round(float(row["faithfulness"]), 2),
        relevance=round(float(row["answer_relevancy"]), 2),
    )


def ragas_backend_available() -> bool:
    """Checks whether the RAGAS backend can plausibly run, without fully invoking it.

    This is a cheap pre-check: real package imports plus a credentials check. It does NOT
    guarantee a Bedrock call will succeed (wrong region, no model access, etc. can still
    fail at call time), it just avoids attempting RAGAS when the basics aren't in place.
    """
    if not (os.getenv("AWS_ACCESS_KEY_ID") and os.getenv("AWS_SECRET_ACCESS_KEY")):
        return False
    try:
        import langchain_aws  # noqa: F401
        import ragas  # noqa: F401
    except ImportError:
        return False
    return True
