"""
path_b_subgraph.py — Path B: Semantic subgraph extraction → verbalized answer.

Pipeline:
  1. Hybrid entity linking: BM25 + FAISS embedding search over food names
  2. 2-hop BFS SPARQL to expand subgraph around linked entities
  3. Semantic filter: rank triples by cosine similarity to query, keep top-K
  4. Verbalize subgraph as SPO sentences
  5. LLM generates final answer

Based on:
  - FoodOntoRAG (arXiv:2603.09758): hybrid entity linking (BM25 + embeddings)
  - LEGO-GraphRAG (VLDB 2025): semantic subgraph selection
  - arXiv:2511.05991: textual annotations critical (labels > URI-only)
"""

import time
import logging
import pickle
from pathlib import Path

from sparql_client import execute_sparql, build_entity_index
from llm_client import chat
from config import (
    ENTITY_LINK_TOP_K, SUBGRAPH_HOP_LIMIT, SUBGRAPH_TOP_K,
    EMBED_MODEL, FAISS_DIR
)

logger = logging.getLogger(__name__)

# Paths for persisted FAISS index
FAISS_INDEX_PATH = FAISS_DIR / "food_names.index"
FAISS_META_PATH  = FAISS_DIR / "food_names_meta.pkl"


# ── FAISS Index for Entity Linking ─────────────────────────────────────────────

def build_faiss_index(force_rebuild: bool = False):
    """
    Build a FAISS index of food name embeddings.
    Returns (index, list_of_(label, uri) pairs).
    """
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    FAISS_DIR.mkdir(parents=True, exist_ok=True)

    if FAISS_INDEX_PATH.exists() and FAISS_META_PATH.exists() and not force_rebuild:
        logger.info("Loading existing FAISS index from %s", FAISS_DIR)
        index = faiss.read_index(str(FAISS_INDEX_PATH))
        with open(FAISS_META_PATH, "rb") as f:
            meta = pickle.load(f)
        return index, meta

    logger.info("Building FAISS entity index …")
    entity_index = build_entity_index()   # {label_lower: uri}
    labels = list(entity_index.keys())
    uris   = [entity_index[l] for l in labels]

    model = SentenceTransformer(EMBED_MODEL)
    BATCH = 1024
    all_embs = []
    for i in range(0, len(labels), BATCH):
        batch_embs = model.encode(labels[i:i+BATCH], normalize_embeddings=True,
                                  show_progress_bar=False)
        all_embs.append(batch_embs)
        if i % (BATCH * 10) == 0:
            logger.info("  encoded %d / %d food names", min(i+BATCH, len(labels)), len(labels))

    import numpy as np
    embs = np.vstack(all_embs).astype("float32")

    index = faiss.IndexFlatIP(embs.shape[1])  # Inner product (for normalized = cosine)
    index.add(embs)

    faiss.write_index(index, str(FAISS_INDEX_PATH))
    meta = list(zip(labels, uris))
    with open(FAISS_META_PATH, "wb") as f:
        pickle.dump(meta, f)

    logger.info("FAISS index built: %d food entities", len(labels))
    return index, meta


# ── BM25 Entity Linking ────────────────────────────────────────────────────────

def _bm25_link(query: str, entity_index: dict, top_k: int) -> list[tuple[str, str, float]]:
    """BM25 search over food labels. Returns [(label, uri, score)]."""
    from rank_bm25 import BM25Okapi

    labels = list(entity_index.keys())
    if not labels:
        return []

    tokenized = [l.lower().split() for l in labels]
    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores(query.lower().split())

    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [(labels[i], entity_index[labels[i]], float(scores[i])) for i in top_indices if scores[i] > 0]


def _faiss_link(query: str, top_k: int) -> list[tuple[str, str, float]]:
    """Embedding-based entity linking via FAISS. Returns [(label, uri, score)]."""
    try:
        import faiss
        import numpy as np
        from sentence_transformers import SentenceTransformer
        index, meta = build_faiss_index()
        model = SentenceTransformer(EMBED_MODEL)
        q_emb = model.encode([query], normalize_embeddings=True).astype("float32")
        scores, indices = index.search(q_emb, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(meta):
                label, uri = meta[idx]
                results.append((label, uri, float(score)))
        return results
    except Exception as e:
        logger.warning("FAISS entity linking failed: %s", e)
        return []


def hybrid_entity_link(query: str, top_k: int = ENTITY_LINK_TOP_K) -> list[str]:
    """
    Hybrid BM25 + FAISS entity linking.
    Returns list of food URIs for the top matched entities.
    """
    entity_index = build_entity_index()

    bm25_results  = _bm25_link(query, entity_index, top_k)
    faiss_results = _faiss_link(query, top_k)

    # Merge by URI, keeping highest score
    uri_scores = {}
    for label, uri, score in bm25_results + faiss_results:
        if uri not in uri_scores or score > uri_scores[uri][1]:
            uri_scores[uri] = (label, score)

    # Sort by score, return top-k URIs
    ranked = sorted(uri_scores.items(), key=lambda x: x[1][1], reverse=True)[:top_k]
    return [uri for uri, _ in ranked]


# ── 2-Hop BFS SPARQL Expansion ────────────────────────────────────────────────

def _bfs_sparql(entity_uris: list[str], limit: int = SUBGRAPH_HOP_LIMIT) -> list[dict]:
    """
    Execute a 2-hop BFS expansion via SPARQL.
    Returns all (food, nutrient, amount, unit) triples for the linked entities.
    """
    if not entity_uris:
        return []

    # Build VALUES clause
    values = " ".join(f"<{uri}>" for uri in entity_uris[:10])  # cap at 10 anchors

    query = f"""
    SELECT ?food ?label ?brand ?category ?nname ?amount ?unit WHERE {{
        VALUES ?food {{ {values} }}
        ?food a :FoodItem ;
              rdfs:label ?label .
        OPTIONAL {{ ?food :brandOwner ?brand }}
        OPTIONAL {{ ?food :brandedFoodCategory ?category }}
        ?food :hasNutrientAmount ?na .
        ?na :hasNutrient ?nutrient ;
            :amountValue ?amount .
        OPTIONAL {{ ?na :amountUnit ?unit }}
        ?nutrient rdfs:label ?nname .
    }} LIMIT {limit}
    """
    return execute_sparql(query)


_NUTRIENT_KEYWORDS = {
    "protein", "fat", "carb", "carbohydrate", "calorie", "calories", "energy",
    "sodium", "calcium", "fiber", "sugar", "sugars", "iron", "potassium",
    "vitamin", "cholesterol", "saturated", "magnesium", "zinc", "phosphorus",
    "omega", "fatty", "acid", "glucose", "fructose", "lactose", "starch",
    "folate", "niacin", "riboflavin", "thiamin", "selenium", "copper", "iodine",
}


def _split_terms(query_terms: list[str]) -> tuple[list[str], list[str]]:
    """Split query terms into food-name terms and nutrient terms."""
    food_terms    = [t for t in query_terms if t.lower() not in _NUTRIENT_KEYWORDS]
    nutrient_terms = [t for t in query_terms if t.lower() in _NUTRIENT_KEYWORDS]
    return food_terms, nutrient_terms


def _fallback_sparql(query_terms: list[str], limit: int = 100) -> list[dict]:
    """
    Keyword-based CONTAINS SPARQL fallback.
    Correctly separates food-name terms (filter on ?label) from
    nutrient terms (filter on ?nname).
    Uses AND logic first, falls back to OR if no results.
    """
    if not query_terms:
        return []

    food_terms, nutrient_terms = _split_terms(query_terms)

    # Must have at least one food term to filter on label
    if not food_terms:
        food_terms = query_terms[:2]

    def _make_query(food_filter, nutrient_filter=""):
        nut_clause = f"FILTER({nutrient_filter})" if nutrient_filter else ""
        return f"""
        SELECT ?food ?label ?brand ?category ?nname ?amount ?unit WHERE {{
            ?food a :FoodItem ;
                  rdfs:label ?label .
            OPTIONAL {{ ?food :brandOwner ?brand }}
            OPTIONAL {{ ?food :brandedFoodCategory ?category }}
            ?food :hasNutrientAmount ?na .
            ?na :hasNutrient ?nutrient ;
                :amountValue ?amount .
            OPTIONAL {{ ?na :amountUnit ?unit }}
            ?nutrient rdfs:label ?nname .
            FILTER({food_filter})
            {nut_clause}
        }} LIMIT {limit}
        """

    nutrient_filter = ""
    if nutrient_terms:
        nutrient_filter = " || ".join(
            f'CONTAINS(LCASE(?nname), LCASE("{t}"))' for t in nutrient_terms[:2]
        )

    # Try AND on food terms first
    if len(food_terms) > 1:
        and_filter = " && ".join(
            f'CONTAINS(LCASE(?label), LCASE("{t}"))' for t in food_terms[:3]
        )
        rows = execute_sparql(_make_query(and_filter, nutrient_filter))
        if rows:
            return rows

    # Fall back to OR on food terms
    or_filter = " || ".join(
        f'CONTAINS(LCASE(?label), LCASE("{t}"))' for t in food_terms[:3]
    )
    return execute_sparql(_make_query(or_filter, nutrient_filter))


# ── Semantic Triple Ranking ───────────────────────────────────────────────────

def _verbalize_row(row: dict) -> str:
    """Convert a SPARQL result row to a single SPO sentence."""
    food = row.get("label", row.get("food", "Unknown food"))
    nname = row.get("nname", "nutrient")
    amount = row.get("amount", "")
    unit = row.get("unit", "")
    return f"{food} containsNutrient {nname}: {amount} {unit}".strip()


def _semantic_rank(rows: list[dict], query: str, top_k: int = SUBGRAPH_TOP_K) -> list[dict]:
    """
    Rank verbalized rows by cosine similarity to the query.
    Returns top_k most relevant rows.
    """
    if len(rows) <= top_k:
        return rows
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np

        model = SentenceTransformer(EMBED_MODEL)
        verbalized = [_verbalize_row(r) for r in rows]
        row_embs   = model.encode(verbalized, normalize_embeddings=True)
        q_emb      = model.encode([query],    normalize_embeddings=True)[0]
        scores     = row_embs @ q_emb
        top_indices = scores.argsort()[::-1][:top_k]
        return [rows[i] for i in top_indices]
    except Exception as e:
        logger.warning("Semantic ranking failed: %s — returning first %d rows", e, top_k)
        return rows[:top_k]


def _verbalize_subgraph(rows: list[dict]) -> str:
    """
    Convert subgraph rows to grouped SPO context string.
    Groups by food item for readability.
    """
    if not rows:
        return "No matching food items found in the knowledge graph."

    by_food = {}
    for row in rows:
        food_key = row.get("label", row.get("food", "Unknown"))
        if food_key not in by_food:
            brand = row.get("brand", "")
            cat   = row.get("category", "")
            by_food[food_key] = {"brand": brand, "category": cat, "nutrients": []}
        nname  = row.get("nname", "")
        amount = row.get("amount", "")
        unit   = row.get("unit", "")
        if nname:
            by_food[food_key]["nutrients"].append(f"{nname}: {amount} {unit}".strip())

    lines = [f"Subgraph context ({len(by_food)} food items, {len(rows)} nutrient triples):"]
    for food_name, info in list(by_food.items())[:20]:
        header = f"\nFood: {food_name}"
        if info["brand"]:
            header += f" | Brand: {info['brand']}"
        if info["category"]:
            header += f" | Category: {info['category']}"
        lines.append(header)
        for nut in info["nutrients"][:20]:
            lines.append(f"  - {nut}")

    return "\n".join(lines)


def run(user_question: str, verbose: bool = False) -> dict:
    """
    Execute Path B: Hybrid entity link → BFS SPARQL → semantic rank → LLM answer.

    Returns:
        {
          "path": "B",
          "question": str,
          "linked_entities": list[str],
          "subgraph_rows": int,
          "context": str,
          "answer": str,
          "latency_total": float,
        }
    """
    t_start = time.time()

    # ── Step 1: Entity Linking ─────────────────────────────────────────────────
    linked_uris = hybrid_entity_link(user_question, top_k=ENTITY_LINK_TOP_K)

    if verbose:
        print(f"[Path B] Linked {len(linked_uris)} entity URIs")

    # ── Step 2: Dual retrieval — CONTAINS search + BFS expansion ─────────────
    import re
    STOPWORDS = {"what", "which", "does", "have", "many", "much", "list", "find",
                 "show", "give", "tell", "that", "with", "from", "more", "less",
                 "than", "high", "low", "food", "foods", "content", "amount",
                 "level", "each", "every", "some", "your", "their", "using",
                 "based", "versus", "compare"}
    query_terms = [w for w in re.findall(r'\b[a-z]{3,}\b', user_question.lower())
                   if w not in STOPWORDS]

    # Strategy: always run CONTAINS-based search (reliable, query-grounded)
    # Supplement with BFS (if entity linking found good matches)
    contains_rows = _fallback_sparql(query_terms[:5], limit=150)

    bfs_rows = []
    if linked_uris:
        bfs_rows = _bfs_sparql(linked_uris, limit=80)

    # Merge: CONTAINS rows first (highest relevance), then BFS rows
    # De-duplicate by (label, nname) pair
    seen = set()
    rows = []
    for r in contains_rows + bfs_rows:
        key = (r.get("label", ""), r.get("nname", ""))
        if key not in seen:
            seen.add(key)
            rows.append(r)

    if verbose:
        print(f"[Path B] SPARQL returned {len(rows)} rows "
              f"(CONTAINS={len(contains_rows)}, BFS={len(bfs_rows)})")

    # ── Step 3: Semantic Ranking ───────────────────────────────────────────────
    ranked_rows = _semantic_rank(rows, user_question, top_k=SUBGRAPH_TOP_K)

    # ── Step 4: Verbalize Subgraph ─────────────────────────────────────────────
    context = _verbalize_subgraph(ranked_rows)

    # ── Step 5: Final LLM Answer ───────────────────────────────────────────────
    answer_system = (
        "You are a nutrition expert. Answer the user's question strictly based on the "
        "subgraph data retrieved from the food knowledge graph. "
        "Do not add information not present in the retrieved data. "
        "If the data is insufficient, say so."
    )
    answer_prompt = f"""User question: {user_question}

Extracted knowledge graph subgraph:
{context}

Provide a clear, accurate answer based only on this subgraph data."""

    answer = chat(answer_system, answer_prompt)
    latency = time.time() - t_start

    return {
        "path": "B",
        "question": user_question,
        "linked_entities": linked_uris,
        "subgraph_rows": len(rows),
        "ranked_rows": len(ranked_rows),
        "context": context,
        "answer": answer,
        "latency_total": round(latency, 3),
    }
