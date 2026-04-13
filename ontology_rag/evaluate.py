"""
evaluate.py — Full evaluation of all RAG paths using RAGAS + custom KG metrics.

Metrics computed:
  RAGAS (automated, LLM-as-judge):
    - answer_correctness   : semantic similarity between answer and ground truth
    - faithfulness         : % of claims in answer grounded in retrieved context
    - answer_relevancy     : how well the answer addresses the question
    - context_precision    : fraction of retrieved context that is relevant

  Custom KG metrics:
    - sparql_exec_rate     : % of Path A queries that execute without SPARQL error
    - result_coverage      : % of queries returning non-empty results
    - latency_p50/p95      : median and 95th percentile latency (seconds)

Output:
  - eval_results.json      : per-question results for all paths
  - eval_summary.csv       : summary metrics table (paths × metrics)
  - poster_table.md        : formatted results table ready to paste into poster
"""

import json
import csv
import time
import logging
import statistics
from pathlib import Path

from rag_controller import OntologyRAG
from config import SPARQL_ENDPOINT

logger = logging.getLogger(__name__)

RESULTS_DIR   = Path(__file__).parent / "eval_results"
QUESTIONS_FILE = Path(__file__).parent / "test_questions.json"
PATHS         = ["A", "B", "C", "baseline"]
PATH_LABELS   = {
    "A": "Path A (SPARQL Gen)",
    "B": "Path B (Subgraph)",
    "C": "Path C (Ontology)",
    "baseline": "Baseline (Text RAG)",
}


# ── Run All Questions × All Paths ─────────────────────────────────────────────

def run_evaluation(
    paths: list[str] = None,
    question_ids: list[str] = None,
    verbose: bool = False,
    save_dir: Path = RESULTS_DIR,
) -> dict:
    """
    Run evaluation across specified paths and question IDs.

    Args:
        paths:        Subset of ["A", "B", "C", "baseline"]. Default: all.
        question_ids: Subset of question IDs (e.g. ["S01","M01"]). Default: all 30.
        verbose:      Print progress.
        save_dir:     Directory to save raw results JSON.

    Returns:
        raw_results dict: {path → [result_dict per question]}
    """
    paths = paths or PATHS
    save_dir.mkdir(parents=True, exist_ok=True)

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        qs_data = json.load(f)

    questions = qs_data["questions"]
    if question_ids:
        questions = [q for q in questions if q["id"] in question_ids]

    rag = OntologyRAG(verbose=False)
    raw_results = {p: [] for p in paths}

    total = len(paths) * len(questions)
    done  = 0

    for path in paths:
        logger.info("Evaluating Path %s (%d questions)…", path, len(questions))
        for q in questions:
            done += 1
            if verbose:
                print(f"[{done}/{total}] Path {path} | {q['id']}: {q['question'][:60]}…")
            try:
                result = rag.query(q["question"], path=path)
                result["q_id"]        = q["id"]
                result["category"]    = q["category"]
                result["ground_truth"] = q["ground_truth"]
                result["difficulty"]   = q["difficulty"]
                raw_results[path].append(result)
            except Exception as e:
                logger.error("Path %s | %s failed: %s", path, q["id"], e)
                raw_results[path].append({
                    "path": path,
                    "q_id": q["id"],
                    "question": q["question"],
                    "ground_truth": q["ground_truth"],
                    "category": q["category"],
                    "difficulty": q["difficulty"],
                    "answer": f"[ERROR: {e}]",
                    "context": "",
                    "latency_total": 0.0,
                    "error": str(e),
                })

    # Save raw results
    raw_path = save_dir / "raw_results.json"
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(raw_results, f, indent=2, ensure_ascii=False)
    logger.info("Raw results saved to %s", raw_path)

    return raw_results


# ── RAGAS Evaluation ──────────────────────────────────────────────────────────

def run_ragas(raw_results: dict, save_dir: Path = RESULTS_DIR) -> dict:
    """
    Run RAGAS metrics on the collected results.

    Returns:
        ragas_scores dict: {path → {metric → float}}
    """
    try:
        from datasets import Dataset
        from ragas import evaluate as ragas_evaluate
        from ragas.metrics import (
            faithfulness,
            answer_correctness,
            answer_relevancy,
            context_precision,
        )
    except ImportError as e:
        logger.error("RAGAS not available: %s. Install with: pip install ragas datasets", e)
        return {}

    ragas_scores = {}

    for path, results in raw_results.items():
        logger.info("Running RAGAS for Path %s…", path)

        # Build RAGAS dataset
        dataset_rows = []
        for r in results:
            if r.get("error"):
                continue
            dataset_rows.append({
                "question":   r["question"],
                "answer":     r.get("answer", ""),
                "contexts":   [r.get("context", "")],
                "ground_truth": r.get("ground_truth", ""),
            })

        if not dataset_rows:
            logger.warning("No valid results for Path %s — skipping RAGAS", path)
            continue

        try:
            dataset = Dataset.from_list(dataset_rows)
            result = ragas_evaluate(
                dataset,
                metrics=[
                    faithfulness,
                    answer_correctness,
                    answer_relevancy,
                    context_precision,
                ],
            )
            scores = result.to_pandas().mean().to_dict()
            ragas_scores[path] = {k: round(float(v), 4) for k, v in scores.items()}
            logger.info("Path %s RAGAS scores: %s", path, ragas_scores[path])
        except Exception as e:
            logger.error("RAGAS evaluation failed for Path %s: %s", path, e)
            ragas_scores[path] = {}

    # Save RAGAS scores
    ragas_path = save_dir / "ragas_scores.json"
    with open(ragas_path, "w") as f:
        json.dump(ragas_scores, f, indent=2)
    logger.info("RAGAS scores saved to %s", ragas_path)

    return ragas_scores


# ── Custom KG Metrics ─────────────────────────────────────────────────────────

def compute_custom_metrics(raw_results: dict) -> dict:
    """
    Compute KG-specific metrics not covered by RAGAS.

    Returns:
        {path → {metric → value}}
    """
    custom = {}

    for path, results in raw_results.items():
        latencies  = [r["latency_total"] for r in results if r.get("latency_total", 0) > 0]
        errors     = [r for r in results if r.get("error")]
        n          = len(results)

        metrics = {
            "n_questions":   n,
            "error_count":   len(errors),
            "error_rate":    round(len(errors) / n, 4) if n else 0,
            "latency_mean":  round(statistics.mean(latencies), 3) if latencies else 0,
            "latency_median": round(statistics.median(latencies), 3) if latencies else 0,
            "latency_p95":   round(sorted(latencies)[int(len(latencies)*0.95)] if len(latencies)>1 else (latencies[0] if latencies else 0), 3),
        }

        # Path A specific: SPARQL execution rate
        if path == "A":
            sparql_ok = [r for r in results if r.get("sparql_exec_success")]
            sparql_coverage = [r for r in sparql_ok if r.get("result_rows", 0) > 0]
            metrics["sparql_exec_rate"]     = round(len(sparql_ok) / n, 4) if n else 0
            metrics["sparql_coverage_rate"] = round(len(sparql_coverage) / n, 4) if n else 0

        # Path B specific: entity linking stats
        if path == "B":
            linked = [r for r in results if r.get("linked_entities")]
            metrics["entity_link_rate"] = round(len(linked) / n, 4) if n else 0
            all_subgraph = [r.get("subgraph_rows", 0) for r in results]
            metrics["avg_subgraph_rows"] = round(statistics.mean(all_subgraph), 1) if all_subgraph else 0

        # By category breakdown
        for cat in ["simple", "multi_condition", "category_reasoning"]:
            cat_results = [r for r in results if r.get("category") == cat]
            cat_latencies = [r["latency_total"] for r in cat_results if r.get("latency_total", 0) > 0]
            metrics[f"latency_{cat[:5]}"] = round(statistics.mean(cat_latencies), 3) if cat_latencies else 0

        custom[path] = metrics

    return custom


# ── Summary Table Generation ──────────────────────────────────────────────────

def build_summary_table(ragas_scores: dict, custom_metrics: dict, save_dir: Path = RESULTS_DIR):
    """Generate CSV and Markdown summary tables for the poster."""

    # ── CSV ──
    csv_path = save_dir / "eval_summary.csv"
    all_metrics = [
        "answer_correctness", "faithfulness", "answer_relevancy", "context_precision",
        "sparql_exec_rate", "sparql_coverage_rate", "error_rate",
        "latency_mean", "latency_p95",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Path"] + all_metrics)
        for path in PATHS:
            row = [PATH_LABELS.get(path, path)]
            ragas = ragas_scores.get(path, {})
            custom = custom_metrics.get(path, {})
            for m in all_metrics:
                val = ragas.get(m, custom.get(m, "—"))
                if isinstance(val, float):
                    val = f"{val:.4f}"
                row.append(val)
            writer.writerow(row)
    logger.info("CSV summary saved to %s", csv_path)

    # ── Markdown for poster ──
    md_path = save_dir / "poster_table.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# OntologyRAG Evaluation Results\n\n")
        f.write("## Core RAGAS Metrics\n\n")
        f.write("| Method | Answer Correctness ↑ | Faithfulness ↑ | Answer Relevancy ↑ | Context Precision ↑ |\n")
        f.write("|--------|---------------------|----------------|-------------------|--------------------|\n")
        for path in PATHS:
            ragas = ragas_scores.get(path, {})
            f.write(
                f"| **{PATH_LABELS.get(path, path)}** "
                f"| {ragas.get('answer_correctness', '—')} "
                f"| {ragas.get('faithfulness', '—')} "
                f"| {ragas.get('answer_relevancy', '—')} "
                f"| {ragas.get('context_precision', '—')} |\n"
            )

        f.write("\n## Custom KG Metrics\n\n")
        f.write("| Method | SPARQL Exec Rate | Coverage Rate | Error Rate | Avg Latency (s) | P95 Latency (s) |\n")
        f.write("|--------|-----------------|---------------|------------|-----------------|------------------|\n")
        for path in PATHS:
            cm = custom_metrics.get(path, {})
            f.write(
                f"| **{PATH_LABELS.get(path, path)}** "
                f"| {cm.get('sparql_exec_rate', '—')} "
                f"| {cm.get('sparql_coverage_rate', '—')} "
                f"| {cm.get('error_rate', '—')} "
                f"| {cm.get('latency_mean', '—')} "
                f"| {cm.get('latency_p95', '—')} |\n"
            )

        f.write("\n## Results by Question Category\n\n")
        f.write("| Method | Simple (S01-S10) | Multi-Condition (M01-M10) | Category Reasoning (C01-C10) |\n")
        f.write("|--------|-----------------|--------------------------|-------------------------------|\n")
        for path in PATHS:
            cm = custom_metrics.get(path, {})
            f.write(
                f"| **{PATH_LABELS.get(path, path)}** "
                f"| {cm.get('latency_simpl', '—')}s "
                f"| {cm.get('latency_multi', '—')}s "
                f"| {cm.get('latency_categ', '—')}s |\n"
            )

    logger.info("Markdown poster table saved to %s", md_path)
    print(f"\n{'='*60}")
    print("RESULTS SAVED:")
    print(f"  Raw results:   {save_dir}/raw_results.json")
    print(f"  RAGAS scores:  {save_dir}/ragas_scores.json")
    print(f"  CSV summary:   {csv_path}")
    print(f"  Poster table:  {md_path}")
    print(f"{'='*60}")


# ── Main Entry Point ──────────────────────────────────────────────────────────

def main():
    import argparse
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    parser = argparse.ArgumentParser(description="OntologyRAG Evaluation")
    parser.add_argument("--paths", nargs="+", default=PATHS,
                        choices=PATHS,
                        help="Which paths to evaluate (default: all)")
    parser.add_argument("--questions", nargs="*", default=None,
                        help="Question IDs to run (default: all 30). E.g. S01 S02 M01")
    parser.add_argument("--skip-ragas", action="store_true", default=True,
                        help="Skip RAGAS (use LLM-as-judge instead)")
    parser.add_argument("--skip-judge", action="store_true",
                        help="Skip LLM-as-judge scoring entirely")
    parser.add_argument("--load-existing", action="store_true",
                        help="Load existing raw_results.json instead of re-running queries")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    save_dir = RESULTS_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Run evaluation (or load existing)
    raw_path = save_dir / "raw_results.json"
    if args.load_existing and raw_path.exists():
        logger.info("Loading existing results from %s", raw_path)
        with open(raw_path, "r", encoding="utf-8") as f:
            raw_results = json.load(f)
    else:
        n_q = 30 if not args.questions else len(args.questions)
        logger.info("Running evaluation across %d paths x %d questions…",
                    len(args.paths), n_q)
        raw_results = run_evaluation(
            paths=args.paths,
            question_ids=args.questions,
            verbose=args.verbose,
        )

    # Step 2: Custom KG metrics (latency, error rate, SPARQL exec rate)
    logger.info("Computing custom KG metrics…")
    custom_metrics = compute_custom_metrics(raw_results)
    with open(save_dir / "custom_metrics.json", "w", encoding="utf-8") as f:
        json.dump(custom_metrics, f, indent=2)

    # Step 3: LLM-as-judge scoring (primary) — no OpenAI key required
    judge_scores = {}
    if not args.skip_judge:
        logger.info("Running LLM-as-judge evaluation (Claude Haiku)…")
        print("\nRunning LLM-as-judge evaluation…")
        from llm_judge import run_judge_evaluation
        judge_scores = run_judge_evaluation(raw_results, save_dir=save_dir)

    # Step 4: Optional RAGAS (if installed and --skip-ragas not set)
    ragas_scores = {}
    if not args.skip_ragas:
        logger.info("Running RAGAS evaluation…")
        ragas_scores = run_ragas(raw_results, save_dir=save_dir)

    # Merge judge scores into the summary table
    combined_scores = {}
    for path in args.paths:
        combined_scores[path] = {**ragas_scores.get(path, {}), **judge_scores.get(path, {})}

    # Step 5: Summary table
    build_summary_table(combined_scores, custom_metrics, save_dir=save_dir)

    # Step 6: Print quick summary
    print("\n" + "="*60)
    print("EVALUATION RESULTS SUMMARY")
    print("="*60)
    for path in args.paths:
        scores = combined_scores.get(path, {})
        cm     = custom_metrics.get(path, {})
        print(f"\n  {PATH_LABELS.get(path, path)}:")
        if scores.get("answer_correctness") is not None:
            print(f"    Answer Correctness : {scores['answer_correctness']:.3f}")
            print(f"    Faithfulness       : {scores['faithfulness']:.3f}")
            print(f"    Answer Relevancy   : {scores['answer_relevancy']:.3f}")
        print(f"    Error Rate         : {cm.get('error_rate', '—')}")
        print(f"    Avg Latency        : {cm.get('latency_mean', '—')}s")
        if path == "A":
            print(f"    SPARQL Exec Rate   : {cm.get('sparql_exec_rate', '—')}")
            print(f"    SPARQL Coverage    : {cm.get('sparql_coverage_rate', '—')}")


if __name__ == "__main__":
    main()
