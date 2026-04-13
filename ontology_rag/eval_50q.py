"""
eval_50q.py — Run 50 questions × 3 paths (A, C, baseline) + LLM judge scoring.
Produces eval_results/poster_table_50q.md with real metrics.
Saves incrementally — safe to resume if interrupted.
"""
import sys, os, json, time, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["FORCE_RDFLIB"] = "1"
import logging; logging.disable(logging.CRITICAL)

from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

SAVE_DIR = Path(__file__).parent / "eval_results"
SAVE_DIR.mkdir(exist_ok=True)
_log = open(SAVE_DIR / "eval_50q.log", "w", encoding="utf-8", buffering=1)

def log(msg=""):
    s = str(msg)
    try: print(s, flush=True)
    except: pass
    print(s, file=_log, flush=True)

# Load questions
Q_PATH = Path(__file__).parent / "eval_50q.json"
with open(Q_PATH, "r", encoding="utf-8") as f:
    QUESTIONS = json.load(f)

PATHS = ["A", "C", "baseline"]
PATH_LABELS = {
    "A":        "Path A — LLM-Generated SPARQL",
    "C":        "Path C — Ontology Context (DL Reasoning)",
    "baseline": "Baseline — Text RAG (ChromaDB)",
}

RAW_PATH = SAVE_DIR / "raw_results_50q.json"
raw = {}
if RAW_PATH.exists():
    with open(RAW_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    loaded = sum(len(v) for v in raw.values())
    log(f"[RESUME] Loaded {loaded} existing results")

done_set = {(p, r["q_id"]) for p, results in raw.items() for r in results}
total = len(PATHS) * len(QUESTIONS)
log(f"[START] {total} tasks | {len(done_set)} done | {total-len(done_set)} to run")
log(f"[INFO] {len(QUESTIONS)} questions x {len(PATHS)} paths")

from rag_controller import OntologyRAG
rag = OntologyRAG(verbose=False)

for path in PATHS:
    if path not in raw:
        raw[path] = []
    path_done = sum(1 for p, qid in done_set if p == path)
    log(f"\n{'='*60}")
    log(f"[PATH {path}] {len(QUESTIONS) - path_done} questions to run ({path_done} already done)")
    for i, q in enumerate(QUESTIONS):
        if (path, q["id"]) in done_set:
            log(f"  [SKIP] {path}/{q['id']}")
            continue
        log(f"  [{i+1}/{len(QUESTIONS)}] {q['id']}: {q['question'][:60]}...")
        t0 = time.time()
        try:
            r = rag.query(q["question"], path=path)
            r["q_id"] = q["id"]
            r["category"] = q["category"]
            r["ground_truth"] = q["ground_truth"]
            elapsed = round(time.time() - t0, 2)
            rows = r.get("result_rows", r.get("subgraph_rows", "?"))
            log(f"     OK {elapsed}s | rows={rows}")
            log(f"     Answer: {r['answer'][:120]}...")
        except Exception as e:
            r = {
                "path": path, "q_id": q["id"], "question": q["question"],
                "ground_truth": q["ground_truth"], "category": q["category"],
                "answer": f"[ERROR: {e}]", "context": "",
                "latency_total": round(time.time() - t0, 2), "error": str(e)
            }
            log(f"     ERROR: {e}")
        raw[path].append(r)
        done_set.add((path, q["id"]))
        with open(RAW_PATH, "w", encoding="utf-8") as f:
            json.dump(raw, f, indent=2, ensure_ascii=False)

log(f"\n{'='*60}")
log("[DONE] All queries complete. Running LLM judge...")

# --- Judge scoring ---
from llm_judge import judge_single
judge = {}
for path, results in raw.items():
    scores = {"ac": [], "fth": [], "rel": []}
    log(f"\n[JUDGE] Path {path} ({len(results)} results)...")
    for r in results:
        if r.get("error"):
            continue
        s = judge_single(r["question"], r["answer"], r["ground_truth"], r.get("context", ""))
        if s["judge_error"]:
            log(f"  Judge error on {r['q_id']}: {s['judge_error'][:80]}")
            continue
        scores["ac"].append(s["answer_correctness"])
        scores["fth"].append(s["faithfulness"])
        scores["rel"].append(s["answer_relevancy"])
        log(f"  {r['q_id']}: C={s['answer_correctness']:.2f} F={s['faithfulness']:.2f} R={s['answer_relevancy']:.2f}")
    avg = lambda k: round(statistics.mean(scores[k]), 3) if scores[k] else None
    judge[path] = {
        "answer_correctness": avg("ac"),
        "faithfulness": avg("fth"),
        "answer_relevancy": avg("rel"),
        "n": len(scores["ac"])
    }
    log(f"  AVG: C={judge[path]['answer_correctness']} F={judge[path]['faithfulness']} R={judge[path]['answer_relevancy']} (n={judge[path]['n']})")

with open(SAVE_DIR / "judge_scores_50q.json", "w", encoding="utf-8") as f:
    json.dump(judge, f, indent=2)

# --- Custom metrics ---
custom = {}
for path, results in raw.items():
    lats = [r["latency_total"] for r in results if r.get("latency_total", 0) > 0]
    errs = [r for r in results if r.get("error")]
    n = len(results)
    m = {
        "n": n,
        "error_rate": round(len(errs) / n, 4) if n else 0,
        "latency_mean": round(statistics.mean(lats), 2) if lats else 0,
        "latency_p95": round(sorted(lats)[int(len(lats) * 0.95)], 2) if len(lats) > 1 else (lats[0] if lats else 0)
    }
    if path == "A":
        ok = [r for r in results if r.get("sparql_exec_success")]
        cov = [r for r in ok if r.get("result_rows", 0) > 0]
        m["sparql_exec_rate"] = round(len(ok) / n, 4) if n else 0
        m["sparql_coverage_rate"] = round(len(cov) / n, 4) if n else 0
    custom[path] = m

# --- Per-category breakdown ---
categories = ["simple", "multi_condition", "category_reasoning"]

# --- Poster table ---
poster = SAVE_DIR / "poster_table_50q.md"
with open(poster, "w", encoding="utf-8") as f:
    f.write("# OntologyRAG Evaluation Results — 50 Questions\n")
    f.write("*50 questions × 3 methods | LLM-as-Judge: Claude Haiku*\n\n")

    f.write("## Answer Quality (LLM-as-Judge, 0–1 scale)\n\n")
    f.write("| Method | Answer Correctness ↑ | Faithfulness ↑ | Answer Relevancy ↑ | n |\n")
    f.write("|--------|:-------------------:|:--------------:|:------------------:|:--:|\n")
    for p in PATHS:
        s = judge.get(p, {})
        lbl = PATH_LABELS[p]
        ac  = f"{s['answer_correctness']:.3f}" if s.get("answer_correctness") is not None else "—"
        fth = f"{s['faithfulness']:.3f}"       if s.get("faithfulness") is not None       else "—"
        rel = f"{s['answer_relevancy']:.3f}"   if s.get("answer_relevancy") is not None   else "—"
        n   = s.get("n", "—")
        f.write(f"| {lbl} | {ac} | {fth} | {rel} | {n} |\n")

    f.write("\n## System Performance\n\n")
    f.write("| Method | Avg Latency | p95 Latency | Error Rate | SPARQL Exec Rate | SPARQL Coverage |\n")
    f.write("|--------|:-----------:|:-----------:|:----------:|:----------------:|:---------------:|\n")
    for p in PATHS:
        cm = custom.get(p, {})
        lbl = PATH_LABELS[p]
        sparql_exec = f"{cm.get('sparql_exec_rate', '—')}" if p == "A" else "—"
        sparql_cov  = f"{cm.get('sparql_coverage_rate', '—')}" if p == "A" else "—"
        f.write(f"| {lbl} | {cm.get('latency_mean','—')}s | {cm.get('latency_p95','—')}s | {cm.get('error_rate','—')} | {sparql_exec} | {sparql_cov} |\n")

    f.write("\n## Per-Category Breakdown\n\n")
    f.write("| Category | Questions | Path A Correctness | Path C Correctness | Baseline Correctness |\n")
    f.write("|----------|:---------:|:-----------------:|:-----------------:|:-------------------:|\n")
    for cat in categories:
        cat_qs = [q["id"] for q in QUESTIONS if q["category"] == cat]
        row = f"| {cat} | {len(cat_qs)} |"
        for p in PATHS:
            cat_results = [r for r in raw.get(p, []) if r.get("q_id") in cat_qs and not r.get("error")]
            row += f" {len(cat_results)} results |"
        f.write(row + "\n")

    f.write("\n## Per-Question Latency\n\n")
    f.write("| Q | Category | Path A | Path C | Baseline |\n")
    f.write("|---|----------|--------|--------|----------|\n")
    for q in QUESTIONS:
        row = f"| {q['id']} | {q['category']} |"
        for p in PATHS:
            res = next((r for r in raw.get(p, []) if r.get("q_id") == q["id"]), {})
            lat = res.get("latency_total", "?")
            err = "ERR" if res.get("error") else f"{lat}s"
            row += f" {err} |"
        f.write(row + "\n")

log(f"\n{'='*60}")
log("EVALUATION COMPLETE")
log(f"  Raw results:  {RAW_PATH}")
log(f"  Judge scores: {SAVE_DIR}/judge_scores_50q.json")
log(f"  Poster table: {poster}")
log(f"{'='*60}")

log("\n## FINAL SUMMARY\n")
for p in PATHS:
    s = judge.get(p, {})
    cm = custom.get(p, {})
    log(f"  {PATH_LABELS[p]}:")
    if s.get("answer_correctness") is not None:
        log(f"    Correctness : {s['answer_correctness']:.3f}")
        log(f"    Faithfulness: {s['faithfulness']:.3f}")
        log(f"    Relevancy   : {s['answer_relevancy']:.3f}")
    log(f"    Avg Latency : {cm.get('latency_mean', '?')}s")
    log(f"    p95 Latency : {cm.get('latency_p95', '?')}s")
    log(f"    Error Rate  : {cm.get('error_rate', '?')}")
    log()
