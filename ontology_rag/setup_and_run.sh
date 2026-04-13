#!/usr/bin/env bash
# setup_and_run.sh — One-shot setup and evaluation script
# Run from inside the ontology_rag/ directory

set -e
cd "$(dirname "$0")"

echo "=================================================="
echo " OntologyRAG Setup & Evaluation"
echo "=================================================="

# ── 1. Install dependencies ───────────────────────────────────────────────────
echo ""
echo "[1/5] Installing Python dependencies..."
pip install -q -r requirements.txt
echo "     Done."

# ── 2. Copy .env if not present ───────────────────────────────────────────────
if [ ! -f ".env" ]; then
    cp .env.template .env
    echo ""
    echo "[!] Created .env from template."
    echo "    IMPORTANT: Edit .env and add your OPENAI_API_KEY before continuing."
    echo "    Then re-run this script."
    exit 1
fi

# ── 3. Check Virtuoso ─────────────────────────────────────────────────────────
echo ""
echo "[2/5] Checking Virtuoso SPARQL endpoint..."
if curl -s --max-time 3 "http://localhost:8890/sparql?query=SELECT+*+WHERE{?s+?p+?o}+LIMIT+1&format=json" > /dev/null 2>&1; then
    echo "     Virtuoso is running at http://localhost:8890/sparql"
else
    echo "     Virtuoso not reachable. Using rdflib fallback (sample_branded_food_kg_5000.ttl)"
    export FORCE_RDFLIB=1
fi

# ── 4. Build Baseline ChromaDB Index ─────────────────────────────────────────
echo ""
echo "[3/5] Building baseline ChromaDB index (sample TTL, ~5000 foods)..."
python -c "
import baseline_rag, config
baseline_rag.build_index(ttl_path=config.SAMPLE_TTL, force_rebuild=False)
print('     Baseline index ready.')
"

# ── 5. Smoke test all paths ───────────────────────────────────────────────────
echo ""
echo "[4/5] Smoke testing all paths with a single question..."
python -c "
from rag_controller import OntologyRAG
rag = OntologyRAG(verbose=True)
q = 'How much protein is in chicken breast?'
for path in ['A', 'B', 'C', 'baseline']:
    try:
        r = rag.query(q, path=path)
        print(f'Path {path}: OK | {r[\"answer\"][:100]}...')
    except Exception as e:
        print(f'Path {path}: ERROR — {e}')
"

# ── 6. Run Full Evaluation ────────────────────────────────────────────────────
echo ""
echo "[5/5] Running full evaluation (30 questions × 4 paths)..."
echo "      This will take ~20-40 minutes depending on API latency."
echo "      Results will be saved to eval_results/"
echo ""
python evaluate.py --verbose

echo ""
echo "=================================================="
echo " Evaluation Complete!"
echo " Results: ontology_rag/eval_results/"
echo "=================================================="
