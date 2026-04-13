"""
run_eval.py — One-shot evaluation runner.

Runs all 30 questions x [A, B, C, baseline] paths, scores with LLM-as-judge,
and writes poster_table.md + eval_summary.csv.

Usage:
    python run_eval.py                          # all 30 questions, all 4 paths
    python run_eval.py --questions S01 S03 M01  # subset
    python run_eval.py --paths A C baseline     # skip Path B
    python run_eval.py --load-existing          # score already-collected answers
"""
import sys, os
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(__file__))
os.environ["FORCE_RDFLIB"] = "1"

import logging
logging.disable(logging.CRITICAL)

if __name__ == "__main__":
    from evaluate import main
    main()
