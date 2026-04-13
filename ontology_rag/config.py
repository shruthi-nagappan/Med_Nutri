"""
config.py — Central configuration for OntologyRAG system.
Set API keys via environment variables or a .env file.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent.resolve()
FULL_TTL       = BASE_DIR / "final_branded_food_kg.ttl"
SAMPLE_TTL     = BASE_DIR / "sample_branded_food_kg_5000.ttl"
SAMPLE_TTL_100 = BASE_DIR / "sample_kg_100.ttl"
NUTRIENT_MAP   = BASE_DIR / "nutrient_map.json"
CHROMA_DIR     = Path(__file__).parent / "chroma_db"
FAISS_DIR      = Path(__file__).parent / "faiss_index"

# ── Virtuoso SPARQL Endpoint ───────────────────────────────────────────────────
SPARQL_ENDPOINT  = os.getenv("SPARQL_ENDPOINT", "http://localhost:8890/sparql")
SPARQL_GRAPH_URI = os.getenv("SPARQL_GRAPH_URI", "http://example.org/foodkg")

# ── Ontology Namespaces ────────────────────────────────────────────────────────
NS_FOODKG = "https://example.org/foodkg#"
NS_NUTRIENT = "https://example.org/nutrient/"
NS_RDFS    = "http://www.w3.org/2000/01/rdf-schema#"
NS_OWL     = "http://www.w3.org/2002/07/owl#"
NS_XSD     = "http://www.w3.org/2001/XMLSchema#"

PREFIXES = f"""
PREFIX :     <{NS_FOODKG}>
PREFIX nut:  <{NS_NUTRIENT}>
PREFIX rdfs: <{NS_RDFS}>
PREFIX owl:  <{NS_OWL}>
PREFIX xsd:  <{NS_XSD}>
""".strip()

# ── LLM Configuration ─────────────────────────────────────────────────────────
# Supports OpenAI (default) or Anthropic. Set LLM_PROVIDER=anthropic to switch.
LLM_PROVIDER   = os.getenv("LLM_PROVIDER", "openai")   # "openai" | "anthropic"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

OPENAI_MODEL_FAST    = os.getenv("OPENAI_MODEL_FAST", "gpt-4o-mini")   # SPARQL gen, baseline
OPENAI_MODEL_STRONG  = os.getenv("OPENAI_MODEL_STRONG", "gpt-4o")      # complex reasoning
ANTHROPIC_MODEL_FAST = os.getenv("ANTHROPIC_MODEL_FAST", "claude-haiku-4-5-20251001")
ANTHROPIC_MODEL_STRONG = os.getenv("ANTHROPIC_MODEL_STRONG", "claude-sonnet-4-6")

LLM_TEMPERATURE = 0.0   # Deterministic for SPARQL generation
LLM_MAX_TOKENS  = 1024

# ── Retrieval Parameters ───────────────────────────────────────────────────────
# Path A
SPARQL_GEN_FEW_SHOT_COUNT = 10   # number of few-shot SPARQL examples injected
SPARQL_MAX_RETRIES        = 3    # PGMR retry limit for invalid SPARQL
SPARQL_RESULT_LIMIT       = 100  # max rows returned from Virtuoso

# Path B
ENTITY_LINK_TOP_K    = 15   # candidates from BM25 and from FAISS each
SUBGRAPH_HOP_LIMIT   = 200  # max triples from 2-hop BFS
SUBGRAPH_TOP_K       = 80   # triples kept after semantic ranking
EMBED_MODEL          = "BAAI/bge-small-en-v1.5"   # fast, 384-dim

# Baseline
CHROMA_TOP_K = 10   # top-k docs retrieved from ChromaDB

# ── Dev / Fallback mode ───────────────────────────────────────────────────────
# When Virtuoso is unavailable, code auto-falls back to rdflib + SAMPLE_TTL.
# Set FORCE_RDFLIB=1 to always use rdflib (e.g., during development).
FORCE_RDFLIB = os.getenv("FORCE_RDFLIB", "0") == "1"
