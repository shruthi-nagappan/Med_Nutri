"""
run_eval_incremental.py — Robust evaluation runner with incremental saves.

Saves results after EVERY question. Resumes from where it left off.
Writes progress to eval_results/progress.log in real time.

Usage:
    python run_eval_incremental.py --path A        # run only Path A (30 questions, ~8 min)
    python run_eval_incremental.py --path C        # run only Path C (30 questions, ~10 min)
    python run_eval_incremental.py --path baseline # run only Baseline (30 questions, ~3 min)
    python run_eval_incremental.py --path judge    # score existing results with LLM judge
    python run_eval_incremental.py                 # run all paths sequentially
"""
import sys, os, json, time, logging, argparse, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["FORCE_RDFLIB"] = "1"
logging.disable(logging.CRITICAL)

from pathlib import Path

SAVE_DIR = Path(__file__).parent / "eval_results"
SAVE_DIR.mkdir(parents=True, exist_ok=True)
QUESTIONS_FILE = Path(__file__).parent / "test_questions.json"
RAW_PATH = SAVE_DIR / "raw_results.json"

PATH_LABELS = {
    "A":        "Path A (SPARQL Gen)",
    "C":        "Path C (Ontology Context)",
    "baseline": "Baseline (Text RAG)",
}

# --- Logging to both stdout and file ---
_logfile = open(SAVE_DIR / "progress.log", "a", encoding="utf-8", buffering=1)

def log(msg=""):
    line = str(msg)
    try:
        print(line, flush=True)
    except Exception:
        pass
    print(line, file=_logfile, flush=True)


def load_raw():
    if RAW_PATH.exists():
        with open(RAW_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_raw(raw):
    with open(RAW_PATH, "w", encoding="utf-8") as f:
        json.dump(raw, f, indent=2, ensure_ascii=False)


def run_path(path: str):
    from rag_controller import OntologyRAG

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        questions = json.load(f)["questions"]

    raw = load_raw()
    if path not in raw:
        raw[path] = []

    done = {r.get("q_id") for r in raw[path]}
    todo = [q for q in questions if q["id"] not in done]

    log(f"[PATH {path}] {len(todo)} questions to run ({len(done)} already done)")
    if not todo:
        log(f"[PATH {path}] All done — skipping.")
        return

    rag = OntologyRAG(verbose=False)

    for i, q in enumerate(todo, 1):
        qid = q["id"]
        log(f"  [{i}/{len(todo)}] {qid}: {q['question'][:60]}...")
        t0 = time.time()
        try:
            result = rag.query(q["question"], path=path)
            result["q_id"]         = qid
            result["category"]     = q["category"]
            result["ground_truth"] = q["ground_truth"]
            result["difficulty"]   = q["difficulty"]
            elapsed = round(time.time() - t0, 2)
            rows = result.get("result_rows", result.get("subgraph_rows", "?"))
            log(f"     OK {elapsed}s | rows={rows}")
        except Exception as e:
            result = {
                "path": path, "q_id": qid, "question": q["question"],
                "ground_truth": q["ground_truth"], "category": q["category"],
                "difficulty": q["difficulty"], "answer": f"[ERROR: {e}]",
                "context": "", "latency_total": round(time.time() - t0, 2),
                "error": str(e),
            }
            log(f"     ERROR: {e}")

        raw[path].append(result)
        save_raw(raw)

    log(f"[PATH {path}] DONE — {len(todo)} questions completed.")


def run_judge():
    from llm_judge import judge_path_results

    raw = load_raw()
    if not raw:
        log("[JUDGE] No raw_results.json found — run paths first.")
        return

    judge_scores = {}
    # Load existing judge scores if any
    judge_path = SAVE_DIR / "judge_scores.json"
    if judge_path.exists():
        with open(judge_path, "r", encoding="utf-8") as f:
            judge_scores = json.load(f)

    for path, results in raw.items():
        if path in judge_scores:
            log(f"[JUDGE] Path {path} already scored — skipping.")
            continue
        log(f"[JUDGE] Scoring Path {path} ({len(results)} results)...")
        scores = judge_path_results(results)
        judge_scores[path] = scores
        ac  = scores.get("answer_correctness") or 0
        fth = scores.get("faithfulness") or 0
        rel = scores.get("answer_relevancy") or 0
        log(f"   Correctness={ac:.3f}  Faithfulness={fth:.3f}  Relevancy={rel:.3f}")
        with open(judge_path, "w", encoding="utf-8") as f:
            json.dump(judge_scores, f, indent=2)

    log("[JUDGE] All paths scored.")
    build_poster_table(raw, judge_scores)


def build_poster_table(raw, judge_scores):
    paths = list(raw.keys())

    # Custom KG metrics
    custom = {}
    for path, results in raw.items():
        latencies = [r["latency_total"] for r in results if r.get("latency_total", 0) > 0]
        errors    = [r for r in results if r.get("error")]
        n = len(results)
        m = {
            "n_questions":    n,
            "error_rate":     round(len(errors)/n, 4) if n else 0,
            "latency_mean":   round(statistics.mean(latencies), 3) if latencies else 0,
            "latency_p95":    round(sorted(latencies)[int(len(latencies)*0.95)], 3) if len(latencies) > 1 else (latencies[0] if latencies else 0),
        }
        if path == "A":
            sparql_ok  = [r for r in results if r.get("sparql_exec_success")]
            sparql_cov = [r for r in sparql_ok if r.get("result_rows", 0) > 0]
            m["sparql_exec_rate"]     = round(len(sparql_ok)/n, 4) if n else 0
            m["sparql_coverage_rate"] = round(len(sparql_cov)/n, 4) if n else 0
        for cat in ["simple", "multi_condition", "category_reasoning"]:
            cat_lats = [r["latency_total"] for r in results
                        if r.get("category") == cat and r.get("latency_total", 0) > 0]
            m[f"latency_{cat[:5]}"] = round(statistics.mean(cat_lats), 3) if cat_lats else 0
        custom[path] = m

    with open(SAVE_DIR / "custom_metrics.json", "w", encoding="utf-8") as f:
        json.dump(custom, f, indent=2)

    poster_path = SAVE_DIR / "poster_table.md"
    with open(poster_path, "w", encoding="utf-8") as f:
        f.write("# OntologyRAG Evaluation Results\n\n")
        f.write("## LLM-as-Judge Scores (Claude Haiku, 30 questions each)\n\n")
        f.write("| Method | Answer Correctness | Faithfulness | Answer Relevancy |\n")
        f.write("|--------|:-----------------:|:------------:|:----------------:|\n")
        for path in paths:
            s   = judge_scores.get(path, {})
            lbl = PATH_LABELS.get(path, path)
            ac  = f"{s['answer_correctness']:.3f}" if s.get("answer_correctness") is not None else "—"
            fth = f"{s['faithfulness']:.3f}"       if s.get("faithfulness") is not None else "—"
            rel = f"{s['answer_relevancy']:.3f}"   if s.get("answer_relevancy") is not None else "—"
            f.write(f"| **{lbl}** | {ac} | {fth} | {rel} |\n")

        f.write("\n## System Metrics\n\n")
        f.write("| Method | Avg Latency | P95 Latency | Error Rate | SPARQL Exec Rate |\n")
        f.write("|--------|:-----------:|:-----------:|:----------:|:----------------:|\n")
        for path in paths:
            cm  = custom.get(path, {})
            lbl = PATH_LABELS.get(path, path)
            sparql = f"{cm.get('sparql_exec_rate','—')}" if path == "A" else "—"
            f.write(f"| **{lbl}** | {cm.get('latency_mean','—')}s "
                    f"| {cm.get('latency_p95','—')}s "
                    f"| {cm.get('error_rate','—')} | {sparql} |\n")

        f.write("\n## Latency by Question Category\n\n")
        f.write("| Method | Simple (S01-S10) | Multi-Condition (M01-M10) | Category Reasoning (C01-C10) |\n")
        f.write("|--------|:---------------:|:------------------------:|:----------------------------:|\n")
        for path in paths:
            cm  = custom.get(path, {})
            lbl = PATH_LABELS.get(path, path)
            f.write(f"| **{lbl}** | {cm.get('latency_simpl','—')}s "
                    f"| {cm.get('latency_multi','—')}s "
                    f"| {cm.get('latency_categ','—')}s |\n")

    log(f"\n{'='*60}")
    log("POSTER TABLE WRITTEN")
    log(f"  {poster_path}")
    log(f"{'='*60}")

    log("\n## FINAL RESULTS SUMMARY\n")
    for path in paths:
        s  = judge_scores.get(path, {})
        cm = custom.get(path, {})
        lbl = PATH_LABELS.get(path, path)
        log(f"  {lbl}:")
        if s.get("answer_correctness") is not None:
            log(f"    Answer Correctness : {s['answer_correctness']:.3f}")
            log(f"    Faithfulness       : {s['faithfulness']:.3f}")
            log(f"    Answer Relevancy   : {s['answer_relevancy']:.3f}")
        log(f"    Avg Latency        : {cm.get('latency_mean','—')}s")
        log(f"    Error Rate         : {cm.get('error_rate','—')}")
        if path == "A":
            log(f"    SPARQL Exec Rate   : {cm.get('sparql_exec_rate','—')}")
        log()


# --- Main ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default=None,
                        help="Which path to run: A, C, baseline, judge, or omit for all")
    args = parser.parse_args()

    target = args.path

    if target == "judge":
        run_judge()
    elif target in ("A", "C", "baseline"):
        run_path(target)
        log(f"\n[INFO] Run '--path judge' next to score results.")
    else:
        # Run all paths then judge
        for p in ["A", "C", "baseline"]:
            run_path(p)
        run_judge()
