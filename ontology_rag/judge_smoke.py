"""Score the existing smoke_test_results.json with LLM-as-judge. Fast (~1 min)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["FORCE_RDFLIB"] = "1"
import logging; logging.disable(logging.CRITICAL)

from pathlib import Path
from llm_judge import judge_single

SMOKE = Path(__file__).parent / "smoke_test_results.json"
OUT   = Path(__file__).parent / "eval_results"
OUT.mkdir(exist_ok=True)

with open(SMOKE, "r", encoding="utf-8") as f:
    data = json.load(f)

GROUND_TRUTHS = {
    "How much protein is in chicken breast?":
        "Chicken breast contains roughly 11-23g protein per serving depending on the product. Grilled/plain versions have ~20-23g; breaded versions have ~12-16g.",
    "Which foods have more than 20g protein and less than 5g fat?":
        "High protein, low fat foods include grilled chicken breast, turkey, white fish, dried seafood, and some protein supplements.",
    "Summarize the nutritional profile of dairy products as a category.":
        "Dairy products are high in protein (8-25g), calcium (150-300mg), fat (variable 0-35g), and provide vitamins B12, D, and riboflavin. Primary carbohydrate is lactose.",
}

PATH_LABELS = {
    "A": "Path A (SPARQL Gen)",
    "B": "Path B (Subgraph)",
    "C": "Path C (Ontology Context)",
    "baseline": "Baseline (Text RAG)",
}

results = {}
total = sum(len(v) for v in data.values())
done = 0

for question, path_answers in data.items():
    gt = GROUND_TRUTHS.get(question, "")
    results[question] = {}
    for path, r in path_answers.items():
        done += 1
        print(f"[{done}/{total}] Judging Path {path} | {question[:50]}...", flush=True)
        score = judge_single(
            question=question,
            answer=r.get("answer", ""),
            ground_truth=gt,
            context="",
        )
        results[question][path] = {
            **r,
            "ground_truth": gt,
            "judge_correctness":  score["answer_correctness"],
            "judge_faithfulness": score["faithfulness"],
            "judge_relevancy":    score["answer_relevancy"],
        }
        ac  = score["answer_correctness"]
        fth = score["faithfulness"]
        rel = score["answer_relevancy"]
        fmt = lambda v: f"{v:.2f}" if v is not None else "err"
        print(f"   Correctness={fmt(ac)}  Faith={fmt(fth)}  Rel={fmt(rel)}", flush=True)
        if score.get("judge_error"):
            print(f"   Judge error: {score['judge_error'][:120]}", flush=True)

# Aggregate per path
agg = {}
for path in ["A", "B", "C", "baseline"]:
    scores = [results[q][path] for q in results if path in results[q]]
    def avg(key):
        vals = [s[key] for s in scores if s.get(key) is not None]
        return round(sum(vals)/len(vals), 3) if vals else None
    agg[path] = {
        "answer_correctness": avg("judge_correctness"),
        "faithfulness":       avg("judge_faithfulness"),
        "answer_relevancy":   avg("judge_relevancy"),
        "avg_latency":        round(sum(s.get("latency",0) for s in scores)/len(scores), 2) if scores else 0,
        "n": len(scores),
    }

# Save
with open(OUT / "smoke_judge_scores.json", "w", encoding="utf-8") as f:
    json.dump(agg, f, indent=2)

# Print table
print("\n" + "="*65)
print("SMOKE TEST EVALUATION RESULTS (3 questions x 4 paths)")
print("="*65)
print(f"{'Method':<28} {'Correctness':>12} {'Faithfulness':>13} {'Relevancy':>10} {'Latency':>9}")
print("-"*65)
for path in ["A", "B", "C", "baseline"]:
    if path not in agg: continue
    s = agg[path]
    lbl = PATH_LABELS[path]
    ac  = f"{s['answer_correctness']:.3f}" if s['answer_correctness'] is not None else "—"
    fth = f"{s['faithfulness']:.3f}"       if s['faithfulness'] is not None else "—"
    rel = f"{s['answer_relevancy']:.3f}"   if s['answer_relevancy'] is not None else "—"
    lat = f"{s['avg_latency']}s"
    print(f"{lbl:<28} {ac:>12} {fth:>13} {rel:>10} {lat:>9}")
print("="*65)
print(f"\nSaved to: {OUT}/smoke_judge_scores.json")
