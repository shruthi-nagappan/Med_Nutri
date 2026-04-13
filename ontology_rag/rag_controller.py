"""
rag_controller.py — Unified OntologyRAG interface.

Usage:
    from rag_controller import OntologyRAG
    rag = OntologyRAG()
    result = rag.query("How much protein is in chicken breast?", path="A")
    print(result["answer"])

Paths:
    "A"        — LLM-generated SPARQL → Virtuoso → verbalized answer
    "B"        — Hybrid entity linking → subgraph BFS → semantic rank
    "C"        — Full ontology context (TBox + ABox) → DL reasoning
    "baseline" — ChromaDB text RAG (control group)
    "all"      — Run all 4 paths and return combined results
"""

import logging
import time
from typing import Literal

import path_a_sparql_gen as path_a
import path_b_subgraph   as path_b
import path_c_ontology   as path_c
import baseline_rag      as baseline
from sparql_client import is_using_virtuoso

logger = logging.getLogger(__name__)

PathType = Literal["A", "B", "C", "baseline", "all"]


class OntologyRAG:
    """
    Unified interface for all four RAG retrieval paths.

    Automatically handles Virtuoso vs rdflib fallback.
    """

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self._backend_checked = False

    def _log_backend(self):
        if not self._backend_checked:
            backend = "Virtuoso" if is_using_virtuoso() else "rdflib (sample TTL)"
            logger.info("OntologyRAG backend: %s", backend)
            if self.verbose:
                print(f"[OntologyRAG] Backend: {backend}")
            self._backend_checked = True

    def query(self, question: str, path: PathType = "A") -> dict | list[dict]:
        """
        Run a question through the specified RAG path(s).

        Args:
            question: Natural language question about food/nutrition.
            path:     "A", "B", "C", "baseline", or "all".

        Returns:
            For a single path: result dict with keys:
              path, question, context, answer, latency_total, ...path-specific keys...
            For "all": list of 4 result dicts.
        """
        self._log_backend()

        if path == "all":
            return self._run_all(question)
        elif path == "A":
            return path_a.run(question, verbose=self.verbose)
        elif path == "B":
            return path_b.run(question, verbose=self.verbose)
        elif path == "C":
            return path_c.run(question, verbose=self.verbose)
        elif path == "baseline":
            return baseline.run(question, verbose=self.verbose)
        else:
            raise ValueError(f"Unknown path: {path!r}. Choose from A, B, C, baseline, all.")

    def _run_all(self, question: str) -> list[dict]:
        """Run all 4 paths sequentially and return all results."""
        results = []
        for p in ["A", "B", "C", "baseline"]:
            if self.verbose:
                print(f"\n{'='*50}\nRunning Path {p} …\n{'='*50}")
            try:
                r = self.query(question, path=p)
                results.append(r)
            except Exception as e:
                logger.error("Path %s failed: %s", p, e)
                results.append({
                    "path": p,
                    "question": question,
                    "error": str(e),
                    "answer": f"[ERROR: {e}]",
                    "context": "",
                    "latency_total": 0.0,
                })
        return results

    def batch_query(self, questions: list[str], path: PathType = "A") -> list[dict]:
        """Run multiple questions through a path. Returns list of result dicts."""
        results = []
        for i, q in enumerate(questions, 1):
            if self.verbose:
                print(f"[{i}/{len(questions)}] {q[:60]}…")
            results.append(self.query(q, path=path))
        return results


# ── CLI entry point ───────────────────────────────────────────────────────────

def main():
    import argparse
    import json

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    parser = argparse.ArgumentParser(description="OntologyRAG — Food Knowledge Graph RAG")
    parser.add_argument("question", nargs="?",
                        default="How much protein is in chicken breast?",
                        help="Natural language question")
    parser.add_argument("--path", "-p", default="A",
                        choices=["A", "B", "C", "baseline", "all"],
                        help="RAG path to use (default: A)")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    rag = OntologyRAG(verbose=args.verbose)
    result = rag.query(args.question, path=args.path)

    if isinstance(result, list):
        # "all" mode
        for r in result:
            print(f"\n{'='*60}")
            print(f"Path {r['path']} | Latency: {r.get('latency_total', '?')}s")
            print(f"Answer: {r.get('answer', r.get('error', ''))}")
    else:
        print(f"\nPath {result['path']} | Latency: {result.get('latency_total')}s")
        print(f"\nAnswer:\n{result['answer']}")
        if args.verbose and result.get("context"):
            print(f"\nContext:\n{result['context'][:1000]}…")


if __name__ == "__main__":
    # Fix Windows terminal UTF-8 encoding
    import sys, io
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    main()
