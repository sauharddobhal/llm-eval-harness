# llm-eval-harness

**An evaluation pipeline for RAG and agentic LLM systems, scoring outputs on faithfulness,
answer relevance, and hallucination risk, with a RAGAS-backed mode and a dependency-free
heuristic mode that runs with zero API keys.**

This project was built specifically to develop hands-on depth with RAGAS and DeepEval-style
evaluation frameworks. It is not a claim of multi-year production experience with these
specific tools; the faithfulness/relevance concepts and the need for output evaluation are
real and recurring in production GenAI work, but the named frameworks themselves are new
ground covered deliberately for this portfolio.

---

## Problem statement

A RAG or agentic system can produce an answer that reads fluently and is still wrong in a
way that matters: it cites a fact the retrieved context never said, it answers a slightly
different question than the one asked, or it states something with confidence that isn't
supported anywhere in the source material. None of that shows up by just reading the
answer. You need a way to score it against the context and the question systematically,
across many examples, not just spot-check a handful by eye.

This harness takes a set of `(question, retrieved_context, generated_answer)` triples, the
same shape a RAG or agent pipeline like [agentic-infra-ops](https://github.com/sauharddobhal/agentic-infra-ops)
produces, and scores each one on three axes:

1. **Faithfulness**: is the answer actually supported by the retrieved context?
2. **Answer relevance**: does the answer address the question that was asked?
3. **Hallucination risk**: a derived flag for answers that introduce claims not traceable to
   the context.

## Architecture

```mermaid
flowchart TD
    A[Eval dataset<br/>question, context, answer, ground_truth] --> B{Backend available?}
    B -->|Yes, RAGAS configured| C[RAGAS metrics<br/>faithfulness, answer_relevancy]
    B -->|No credentials| D[Heuristic metrics<br/>lexical overlap, claim coverage]
    C --> E[Score report<br/>per example + aggregate]
    D --> E
    E --> F[CLI table output + JSON export]
```

### Components

| Component | File | Role |
|---|---|---|
| Eval dataset | `data/eval_set.json` | Synthetic question/context/answer/ground-truth examples |
| RAGAS backend | `src/metrics/ragas_backend.py` | Real LLM-judged faithfulness and relevance via RAGAS |
| Heuristic backend | `src/metrics/heuristic_backend.py` | Dependency-free lexical-overlap approximation of the same metrics |
| Hallucination flag | `src/metrics/hallucination.py` | Derives a hallucination-risk flag from faithfulness score and unsupported-claim count |
| Report builder | `src/report.py` | Aggregates per-example scores into a table and JSON export |
| agentic-infra-ops integration | `examples/evaluate_agentic_infra_ops.py` | Runs agentic-infra-ops's real graph and scores genuine output instead of synthetic data |
| CLI | `evaluate.py` | Runs the full evaluation over the dataset and prints results |

## What's a realistic pattern vs. what's simplified for this portfolio

**Realistic / representative of real production patterns:**
- Evaluating against `(question, context, answer)` triples rather than just eyeballing
  answers is exactly how RAG/agent quality gates work in production.
- The backend-detection pattern (use a real LLM judge if configured, otherwise fall back to
  a documented heuristic) mirrors the same graceful-degradation design used in
  `agentic-infra-ops`.
- Treating hallucination risk as a derived signal from faithfulness plus claim coverage,
  not a single magic metric, reflects how teams actually triage these results.

**Simplified for portfolio purposes:**
- The evaluation set (`data/eval_set.json`) is synthetic, written specifically to exercise
  both well-grounded and intentionally flawed answers, so the metrics have something
  meaningful to disagree about. It is not data from any real system or employer.
- The heuristic backend (word and n-gram overlap) is a reasonable proxy for faithfulness
  and relevance but is not a substitute for an LLM-judged RAGAS run; it exists so the
  project runs end to end with zero API keys, and the README is explicit about that
  limitation rather than presenting heuristic scores as equivalent to LLM-judged ones.
- RAGAS in this project is wired through a Bedrock-backed LangChain LLM wrapper rather
  than RAGAS's OpenAI default, since that matches the rest of this portfolio's AWS-first
  stack; this is a less common RAGAS configuration than the docs default to, so treat the
  RAGAS code path as a working starting point to adapt, not a battle-tested integration.

## Tech stack

`Python 3.11` · `RAGAS` · `LangChain` · `Amazon Bedrock` (optional, for the LLM-judged
backend) · `pydantic`

## Setup

```bash
git clone https://github.com/sauharddobhal/llm-eval-harness.git
cd llm-eval-harness
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Running in heuristic mode (no credentials required)

```bash
python evaluate.py
```

This runs the bundled synthetic eval set through the heuristic backend and prints a
per-example and aggregate score table. No API keys or network calls required.

### Running with the RAGAS / Bedrock backend

```bash
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
export AWS_REGION=us-east-1
python evaluate.py --backend ragas
```

If RAGAS or its dependencies aren't installed, or credentials aren't found, `evaluate.py`
prints a warning and falls back to the heuristic backend automatically rather than failing.

### Evaluating real agentic-infra-ops output, not synthetic data

```bash
# requires agentic-infra-ops cloned as a sibling directory:
# git clone https://github.com/sauharddobhal/agentic-infra-ops ../agentic-infra-ops
python examples/evaluate_agentic_infra_ops.py
```

This is the actual integration both repos' READMEs gesture at: it runs
agentic-infra-ops's real LangGraph pipeline in demo mode (zero credentials needed on
either side) against a handful of sample incidents, then scores the genuine output, not
the synthetic `data/eval_set.json` bundled with this repo. Skips gracefully with a
clear message if agentic-infra-ops isn't checked out alongside this repo.

One genuine finding from running this for real: faithfulness against this particular
system under test comes out at a flat 1.0. That's not a bug, agentic-infra-ops's
runbook recommender deliberately quotes its source runbook text verbatim rather than
paraphrasing it (a documented safety choice in that repo), and the same runbook is part
of the retrieved context, so the answer is by construction a substring of its own
context. The heuristic is correctly measuring exactly that.

### Running tests

```bash
pytest tests/
```

## Example output (heuristic mode)

```
$ python evaluate.py

Evaluating 6 examples with backend: heuristic (no LLM credentials detected)

ID    Faithfulness  Relevance   Hallucination Risk
ex01  0.7           0.17        low
ex02  0.0           0.17        high
ex03  0.2           0.17        high
ex04  0.83          0.25        low
ex05  0.12          0.38        high
ex06  0.81          0.25        low

Aggregate: faithfulness=0.44  relevance=0.23  flagged_high_risk=3/6

[HEURISTIC MODE] Scores above are a lexical-overlap approximation, not an LLM-judged
RAGAS evaluation. See README "Running with the RAGAS / Bedrock backend" for the real
evaluation path.
```

`ex02` and `ex05` are deliberately hallucinated answers in the eval set (a fabricated root
cause, and advice that contradicts the source material); the heuristic backend's
faithfulness score correctly separates them from the well-grounded answers (`ex01`,
`ex04`, `ex06`) even without an LLM judge. `ex03` answers a completely different question
(Kafka, when asked about RDS failover), which is the other failure mode this is meant to
catch. The relevance numbers run low across the board since this is a strict, literal
word-overlap heuristic, not a semantic similarity model; that gap is exactly why the real
RAGAS backend exists for anything beyond a quick local sanity check.

## License

MIT, see `LICENSE`.
