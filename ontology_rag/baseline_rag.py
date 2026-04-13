"""
baseline_rag.py — Baseline text RAG using ChromaDB + bge-small-en-v1.5.

Pipeline:
  1. Ingest: parse TTL → one text doc per food (name + brand + top nutrients)
  2. Index:  embed with bge-small-en-v1.5 → store in ChromaDB
  3. Query:  embed question → cosine top-K → join as context → LLM answer

This is the control baseline. OntologyRAG paths should outperform it,
especially on multi-hop and category-level queries.
"""

import time
import logging
from pathlib import Path

from config import (
    SAMPLE_TTL, FULL_TTL, CHROMA_DIR, EMBED_MODEL,
    CHROMA_TOP_K, NUTRIENT_MAP
)
from llm_client import chat

logger = logging.getLogger(__name__)

# ── ChromaDB collection name ───────────────────────────────────────────────────
COLLECTION_NAME = "usda_food_baseline"


def _get_chroma_collection(force_rebuild: bool = False):
    """Return (or create) the ChromaDB collection."""
    import chromadb
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    ef = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    if force_rebuild:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def _ttl_to_food_docs(ttl_path: Path, max_foods: int = 0) -> list[dict]:
    """
    Parse a TTL file and return food documents as text.

    Each document:
        "{food_name} (Brand: {brand}, Category: {cat}): protein=Xg, fat=Xg, ..."

    Args:
        ttl_path:  Path to the TTL file.
        max_foods: If > 0, stop after this many foods (for dev/testing).

    Returns:
        List of {"id": str, "text": str, "metadata": dict}
    """
    from rdflib import Graph, Namespace, RDF, RDFS

    EX = Namespace("https://example.org/foodkg#")

    logger.info("Parsing TTL for baseline ingest: %s", ttl_path)
    g = Graph()
    g.parse(str(ttl_path), format="turtle")
    logger.info("TTL loaded: %d triples", len(g))

    # Build nutrient label index: local_name → short_label
    import json
    with open(NUTRIENT_MAP, "r", encoding="utf-8") as f:
        raw_map = json.load(f)
    nut_label = {v["local_name"]: v["short_label"] for v in raw_map.values()}

    docs = []
    food_type = EX.FoodItem

    for food_uri in g.subjects(RDF.type, food_type):
        label    = str(g.value(food_uri, RDFS.label) or "")
        brand    = str(g.value(food_uri, EX.brandOwner) or "")
        category = str(g.value(food_uri, EX.brandedFoodCategory) or "")
        fdc_id   = str(g.value(food_uri, EX.fdcId) or "")
        serving  = str(g.value(food_uri, EX.servingSize) or "")
        serv_unit = str(g.value(food_uri, EX.servingSizeUnit) or "")
        ingredients = str(g.value(food_uri, EX.ingredients) or "")

        # Collect all nutrient amounts
        nutrient_parts = []
        for na in g.objects(food_uri, EX.hasNutrientAmount):
            nut_uri  = g.value(na, EX.hasNutrient)
            amount   = g.value(na, EX.amountValue)
            unit_val = g.value(na, EX.amountUnit)
            nut_lbl  = g.value(na, EX.hasNutrientLabel)

            if nut_uri and amount:
                # Get human-readable name
                local = str(nut_uri).split("#")[-1]
                friendly = nut_label.get(local) or str(nut_lbl or local)
                u = str(unit_val) if unit_val else ""
                nutrient_parts.append(f"{friendly}={amount}{u}")

        nut_str = ", ".join(nutrient_parts[:20])  # cap at 20 nutrients per food

        # Build text document
        parts = [label]
        if brand:
            parts.append(f"Brand: {brand}")
        if category:
            parts.append(f"Category: {category}")
        if serving and serv_unit:
            parts.append(f"Serving: {serving}{serv_unit}")
        if nut_str:
            parts.append(nut_str)
        if ingredients:
            # Truncate long ingredient lists
            parts.append(f"Ingredients: {ingredients[:300]}")

        text = ". ".join(parts)
        doc_id = fdc_id if fdc_id else str(food_uri).split("#")[-1]

        docs.append({
            "id": str(doc_id),
            "text": text,
            "metadata": {
                "label": label,
                "brand": brand,
                "category": category,
                "fdc_id": fdc_id,
            }
        })

        if max_foods > 0 and len(docs) >= max_foods:
            break

    logger.info("Parsed %d food documents for baseline index", len(docs))
    return docs


def build_index(ttl_path: Path = None, max_foods: int = 0, force_rebuild: bool = False):
    """
    Build (or load) the ChromaDB text index.

    Args:
        ttl_path:     TTL file to ingest. Defaults to sample TTL.
        max_foods:    Limit for dev testing (0 = all).
        force_rebuild: Delete and recreate index even if it exists.

    Returns:
        ChromaDB collection.
    """
    collection = _get_chroma_collection(force_rebuild=force_rebuild)

    if collection.count() > 0 and not force_rebuild:
        logger.info("Baseline index already exists: %d docs", collection.count())
        return collection

    # Decide which TTL to use.
    # When FORCE_RDFLIB=1 (dev/eval mode), always use sample TTL to avoid
    # spending hours ingesting the full 454K-food branded KG.
    if ttl_path is None:
        from config import FORCE_RDFLIB
        if FORCE_RDFLIB or not FULL_TTL.exists():
            ttl_path = SAMPLE_TTL
        else:
            ttl_path = FULL_TTL

    docs = _ttl_to_food_docs(ttl_path, max_foods=max_foods)
    if not docs:
        logger.error("No food documents found — check TTL path: %s", ttl_path)
        return collection

    # Batch ingest into ChromaDB (max 5000 per call to avoid OOM)
    BATCH = 2000
    for i in range(0, len(docs), BATCH):
        batch = docs[i : i + BATCH]
        collection.add(
            ids=[d["id"] for d in batch],
            documents=[d["text"] for d in batch],
            metadatas=[d["metadata"] for d in batch],
        )
        logger.info("Ingested batch %d/%d (%d docs)", i // BATCH + 1,
                    (len(docs) + BATCH - 1) // BATCH, len(batch))

    logger.info("Baseline index built: %d documents", collection.count())
    return collection


def run(user_question: str, verbose: bool = False) -> dict:
    """
    Execute Baseline RAG: ChromaDB similarity → LLM answer.

    Returns:
        {
          "path": "baseline",
          "question": str,
          "context": str,
          "answer": str,
          "result_count": int,
          "latency_total": float,
        }
    """
    t_start = time.time()

    # Load or build the index
    collection = build_index()

    # Query
    results = collection.query(
        query_texts=[user_question],
        n_results=min(CHROMA_TOP_K, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    docs      = results["documents"][0] if results["documents"] else []
    distances = results["distances"][0]  if results["distances"]  else []

    # Verbalize retrieved documents as context
    if docs:
        context_lines = [f"Retrieved food information ({len(docs)} items):"]
        for i, (doc, dist) in enumerate(zip(docs, distances), 1):
            similarity = round(1 - dist, 4)
            context_lines.append(f"\n[{i}] (similarity={similarity})\n{doc}")
        context = "\n".join(context_lines)
    else:
        context = "No relevant food information found."

    if verbose:
        print(f"[Baseline] Retrieved {len(docs)} docs.")

    # Final LLM answer
    answer_system = (
        "You are a nutrition expert. Answer the user's question based on the food "
        "information provided. Do not invent facts not present in the data."
    )
    answer_prompt = f"""User question: {user_question}

Retrieved food data:
{context}

Provide a clear, accurate answer based only on this data."""

    answer = chat(answer_system, answer_prompt)
    latency = time.time() - t_start

    return {
        "path": "baseline",
        "question": user_question,
        "context": context,
        "answer": answer,
        "result_count": len(docs),
        "latency_total": round(latency, 3),
    }
