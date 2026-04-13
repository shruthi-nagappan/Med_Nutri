"""
llm_judge.py — Lightweight LLM-as-judge evaluation (no RAGAS / OpenAI needed).

Metrics scored 0.0–1.0 by Claude Haiku:
  - answer_correctness : how well the answer matches ground truth
  - faithfulness       : fraction of answer claims supported by retrieved context
  - answer_relevancy   : how directly the answer addresses the question

Used as a fallback when RAGAS is unavailable, or to cross-validate RAGAS scores.
"""

import json
import logging
import statistics
from pathlib import Path

from llm_client import chat

logger = logging.getLogger(__name__)

JUDGE_SYSTEM = """You are an objective evaluation judge for a Question-Answering system.
Score each metric strictly from 0.0 to 1.0 (two decimal places).
Return ONLY a JSON object with the three scores — no explanation, no markdown."""

JUDGE_TEMPLATE = """## Evaluation Task

**Question:** {question}

**Ground Truth Answer:** {ground_truth}

**System Answer:** {answer}

**Retrieved Context (used to generate the answer):**
{context}

---

Score the following metrics from 0.0 to 1.0:

1. **answer_correctness** — How well does the System Answer match the Ground Truth?
   - 1.0 = fully correct and complete
   - 0.5 = partially correct (right direction but missing key facts or has minor errors)
   - 0.0 = wrong or contradicts the ground truth

2. **faithfulness** — Are all factual claims in the System Answer supported by the Retrieved Context?
   - 1.0 = every claim is grounded in the context
   - 0.5 = most claims grounded, some unsupported additions
   - 0.0 = answer fabricates facts not in the context

3. **answer_relevancy** — Does the System Answer directly address the Question asked?
   - 1.0 = fully on-topic, addresses all parts of the question
   - 0.5 = partially relevant, misses some aspects
   - 0.0 = off-topic or refuses to answer when data exists

Return ONLY this JSON (no other text):
{{"answer_correctness": X.XX, "faithfulness": X.XX, "answer_relevancy": X.XX}}"""


def judge_single(question: str, answer: str, ground_truth: str, context: str = "") -> dict:
    """
    Run LLM-as-judge on a single QA result.

    Returns:
        {"answer_correctness": float, "faithfulness": float, "answer_relevancy": float,
         "judge_error": str or None}
    """
    prompt = JUDGE_TEMPLATE.format(
        question=question,
        ground_truth=ground_truth,
        answer=answer[:2000],       # cap to avoid token overflow
        context=context[:1500],
    )
    try:
        raw = chat(JUDGE_SYSTEM, prompt, strong=False, max_tokens=150)
        # Extract JSON from response
        raw = raw.strip()
        # Strip markdown if present
        if "```" in raw:
            import re
            raw = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()
        scores = json.loads(raw)
        return {
            "answer_correctness": float(scores.get("answer_correctness", 0)),
            "faithfulness":       float(scores.get("faithfulness", 0)),
            "answer_relevancy":   float(scores.get("answer_relevancy", 0)),
            "judge_error": None,
        }
    except Exception as e:
        logger.warning("Judge failed: %s | raw=%s", e, raw[:200] if 'raw' in dir() else "")
        return {
            "answer_correctness": None,
            "faithfulness":       None,
            "answer_relevancy":   None,
            "judge_error": str(e),
        }


def judge_path_results(results: list[dict]) -> dict:
    """
    Run judge on all results for one path.

    Args:
        results: list of result dicts (each with question, answer, ground_truth, context)

    Returns:
        {"answer_correctness": float, "faithfulness": float, "answer_relevancy": float,
         "n_judged": int, "n_errors": int}
    """
    scores = {"answer_correctness": [], "faithfulness": [], "answer_relevancy": []}
    n_errors = 0

    for r in results:
        if r.get("error") or not r.get("answer"):
            n_errors += 1
            continue
        s = judge_single(
            question=r.get("question", ""),
            answer=r.get("answer", ""),
            ground_truth=r.get("ground_truth", ""),
            context=r.get("context", ""),
        )
        if s["judge_error"]:
            n_errors += 1
            continue
        for metric in scores:
            if s[metric] is not None:
                scores[metric].append(s[metric])

    agg = {}
    for metric, vals in scores.items():
        agg[metric] = round(statistics.mean(vals), 4) if vals else None

    agg["n_judged"] = sum(len(v) for v in scores.values()) // 3
    agg["n_errors"] = n_errors
    return agg


def run_judge_evaluation(raw_results: dict, save_dir: Path = None) -> dict:
    """
    Run LLM-as-judge across all paths in raw_results.

    Args:
        raw_results: {path -> [result_dict]}
        save_dir: optional path to save judge_scores.json

    Returns:
        {path -> {metric -> float}}
    """
    judge_scores = {}
    for path, results in raw_results.items():
        logger.info("Judging Path %s (%d results)…", path, len(results))
        print(f"  Judging Path {path} ({len(results)} questions)…", flush=True)
        judge_scores[path] = judge_path_results(results)
        ac  = judge_scores[path].get("answer_correctness")
        fth = judge_scores[path].get("faithfulness")
        rel = judge_scores[path].get("answer_relevancy")
        print(f"    Correctness={ac:.3f}  Faithfulness={fth:.3f}  Relevancy={rel:.3f}")

    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(save_dir) / "judge_scores.json", "w", encoding="utf-8") as f:
            json.dump(judge_scores, f, indent=2)
        print(f"\n  Judge scores saved to {save_dir}/judge_scores.json")

    return judge_scores
