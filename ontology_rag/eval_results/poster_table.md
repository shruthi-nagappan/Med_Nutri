# OntologyRAG Evaluation Results
*5 questions × 3 methods | LLM-as-Judge: Claude Haiku*

## Answer Quality (LLM-as-Judge, 0–1 scale)

| Method | Answer Correctness ↑ | Faithfulness ↑ | Answer Relevancy ↑ |
|--------|:-------------------:|:--------------:|:------------------:|
| Path A — LLM-Generated SPARQL | **0.220** | **1.000** | **0.800** |
| Path C — Ontology Context (DL Reasoning) | **0.590** | **0.470** | **0.630** |
| Baseline — Text RAG (ChromaDB) | **0.470** | **0.920** | **0.940** |

## System Performance

| Method | Avg Latency | Error Rate | SPARQL Exec Rate |
|--------|:-----------:|:----------:|:----------------:|
| Path A — LLM-Generated SPARQL | 76.59s | 0.0 | 1.0 |
| Path C — Ontology Context (DL Reasoning) | 22.86s | 0.0 | — |
| Baseline — Text RAG (ChromaDB) | 6.76s | 0.0 | — |

## Per-Question Results

| Q | Category | Path A | Path C | Baseline |
|---|----------|--------|--------|----------|
| S01 | simple | 9.093s | 21.612s | 20.357s |
| S03 | simple | 5.805s | 21.19s | 3.802s |
| M01 | multi_condition | 337.341s | 17.817s | 2.662s |
| M03 | multi_condition | 19.663s | 20.069s | 2.047s |
| C01 | category_reasoning | 11.055s | 33.589s | 4.918s |
