"""Quick end-to-end test of all 4 paths. Run: python run_test.py"""
import sys, os, logging, json
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(__file__))
os.environ["FORCE_RDFLIB"] = "1"
logging.disable(logging.CRITICAL)

from rag_controller import OntologyRAG

TEST_QUESTIONS = [
    ("S01", "How much protein is in chicken breast?"),
    ("S03", "What is the sodium content of potato chips?"),
    ("M01", "Which foods have more than 20g protein and less than 5g fat per serving?"),
    ("C01", "Summarize the typical nutritional profile of dairy products as a category."),
]

rag = OntologyRAG(verbose=False)
results = {}

for qid, question in TEST_QUESTIONS:
    print(f"\n{'='*60}")
    print(f"[{qid}] {question}")
    print('='*60)
    results[qid] = {}
    for path in ["A", "B", "C", "baseline"]:
        try:
            r = rag.query(question, path=path)
            answer = r.get("answer", "")
            latency = r.get("latency_total", 0)
            extra = ""
            if path == "A":
                extra = f" | SPARQL ok={r.get('sparql_exec_success')} rows={r.get('result_rows')}"
            if path == "B":
                extra = f" | rows={r.get('subgraph_rows')} ranked={r.get('ranked_rows')}"
            print(f"\n  Path {path} [{latency}s]{extra}")
            print(f"  {answer[:250]}")
            results[qid][path] = {"answer": answer, "latency": latency, "ok": True}
        except Exception as e:
            print(f"\n  Path {path}: ERROR — {e}")
            results[qid][path] = {"answer": str(e), "latency": 0, "ok": False}

with open("smoke_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print("\n\nSaved to smoke_results.json")
