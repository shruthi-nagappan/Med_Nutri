# OntologyRAG Evaluation Results — 50 Questions
*50 questions × 3 methods | LLM-as-Judge: Claude Haiku*

## Answer Quality (LLM-as-Judge, 0–1 scale)

| Method | Answer Correctness ↑ | Faithfulness ↑ | Answer Relevancy ↑ | n |
|--------|:-------------------:|:--------------:|:------------------:|:--:|
| Path A — LLM-Generated SPARQL | 0.089 | 0.996 | 0.481 | 37 |
| Path C — Ontology Context (DL Reasoning) | 0.467 | 0.481 | 0.508 | 43 |
| Baseline — Text RAG (ChromaDB) | 0.331 | 0.892 | 0.868 | 38 |

## System Performance

| Method | Avg Latency | p95 Latency | Error Rate | SPARQL Exec Rate | SPARQL Coverage |
|--------|:-----------:|:-----------:|:----------:|:----------------:|:---------------:|
| Path A — LLM-Generated SPARQL | 908.98s | 450.77s | 0.0 | 1.0 | 0.36 |
| Path C — Ontology Context (DL Reasoning) | 45.66s | 90.1s | 0.08 | — | — |
| Baseline — Text RAG (ChromaDB) | 17.32s | 27.83s | 0.24 | — | — |

## Per-Category Breakdown

| Category | Questions | Path A Correctness | Path C Correctness | Baseline Correctness |
|----------|:---------:|:-----------------:|:-----------------:|:-------------------:|
| simple | 20 | 20 results | 17 results | 16 results |
| multi_condition | 15 | 15 results | 14 results | 10 results |
| category_reasoning | 15 | 15 results | 15 results | 12 results |

## Per-Question Latency

| Q | Category | Path A | Path C | Baseline |
|---|----------|--------|--------|----------|
| S01 | simple | 16.911s | 21.543s | 36.806s |
| S02 | simple | 33.767s | 105.017s | ERR |
| S03 | simple | 6.268s | 71.283s | 15.408s |
| S04 | simple | 14.435s | 73.589s | 22.757s |
| S05 | simple | 4.608s | 20.192s | 24.414s |
| S06 | simple | 26.523s | ERR | ERR |
| S07 | simple | 22.731s | 54.069s | 12.647s |
| S08 | simple | 22.528s | ERR | 11.824s |
| S09 | simple | 23.858s | 54.031s | 11.705s |
| S10 | simple | 25.499s | 105.402s | ERR |
| S11 | simple | 23.241s | 70.125s | 14.192s |
| S12 | simple | 23.144s | 36.698s | 11.702s |
| S13 | simple | 25.085s | 19.644s | 12.874s |
| S14 | simple | 23.365s | 49.985s | 11.32s |
| S15 | simple | 24.556s | 67.695s | ERR |
| S16 | simple | 24.576s | ERR | 14.698s |
| S17 | simple | 22.852s | 56.581s | 11.304s |
| S18 | simple | 23.533s | 18.917s | 12.077s |
| S19 | simple | 25.502s | 51.365s | 12.852s |
| S20 | simple | 24.822s | 70.43s | 12.45s |
| M01 | multi_condition | 276.414s | 31.689s | ERR |
| M02 | multi_condition | 281.922s | ERR | 26.445s |
| M03 | multi_condition | 14.341s | 56.215s | 23.449s |
| M04 | multi_condition | 325.318s | 18.204s | 13.411s |
| M05 | multi_condition | 307.509s | 49.672s | ERR |
| M06 | multi_condition | 299.32s | 33.125s | 15.139s |
| M07 | multi_condition | 17.166s | 39.901s | 10.491s |
| M08 | multi_condition | 450.766s | 32.088s | ERR |
| M09 | multi_condition | 317.85s | 37.374s | 25.131s |
| M10 | multi_condition | 335.792s | 36.403s | 12.989s |
| M11 | multi_condition | 300.568s | 18.935s | 11.819s |
| M12 | multi_condition | 13.791s | 48.436s | 24.653s |
| M13 | multi_condition | 334.018s | 51.995s | ERR |
| M14 | multi_condition | 911.934s | 19.817s | 14.719s |
| M15 | multi_condition | 72.171s | 35.661s | ERR |
| C01 | category_reasoning | 27.925s | 36.296s | 28.012s |
| C02 | category_reasoning | 72.636s | 35.811s | 11.385s |
| C03 | category_reasoning | 60.815s | 32.701s | ERR |
| C04 | category_reasoning | 58.469s | 37.92s | ERR |
| C05 | category_reasoning | 92.116s | 36.021s | 27.827s |
| C06 | category_reasoning | 72.644s | 34.777s | 12.38s |
| C07 | category_reasoning | 59.314s | 35.866s | 11.356s |
| C08 | category_reasoning | 56.788s | 34.051s | 12.841s |
| C09 | category_reasoning | 86.01s | 37.321s | 11.179s |
| C10 | category_reasoning | 34.717s | 28.984s | 12.215s |
| C11 | category_reasoning | 56.614s | 40.483s | 10.924s |
| C12 | category_reasoning | 183.806s | 33.033s | ERR |
| C13 | category_reasoning | 69.116s | 40.164s | 14.025s |
| C14 | category_reasoning | 74.54s | 19.424s | 13.016s |
| C15 | category_reasoning | 39746.597s | 47.693s | 11.975s |
