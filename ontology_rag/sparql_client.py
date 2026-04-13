"""
sparql_client.py — Unified SPARQL client with Virtuoso + rdflib fallback.

Priority:
  1. Virtuoso endpoint (http://localhost:8890/sparql) — full 42M-triple KG
  2. rdflib in-memory graph — sample_branded_food_kg_5000.ttl (dev fallback)
"""

import json
import time
import logging
from pathlib import Path
from typing import Optional

from config import (
    SPARQL_ENDPOINT, SPARQL_GRAPH_URI, PREFIXES,
    SAMPLE_TTL, NUTRIENT_MAP, FORCE_RDFLIB
)

logger = logging.getLogger(__name__)

# ── Lazy imports so we don't crash if a dep is missing ────────────────────────
_sparql_wrapper = None
_rdflib_graph   = None
_using_virtuoso = False


def _try_init_virtuoso() -> bool:
    """Return True if Virtuoso SPARQL endpoint is reachable."""
    global _sparql_wrapper, _using_virtuoso
    if FORCE_RDFLIB:
        return False
    try:
        from SPARQLWrapper import SPARQLWrapper, JSON
        sw = SPARQLWrapper(SPARQL_ENDPOINT)
        sw.setReturnFormat(JSON)
        sw.setTimeout(5)
        sw.setQuery("SELECT ?s WHERE { ?s ?p ?o } LIMIT 1")
        sw.query()
        _sparql_wrapper = sw
        _using_virtuoso = True
        logger.info("Connected to Virtuoso at %s", SPARQL_ENDPOINT)
        return True
    except Exception as e:
        logger.warning("Virtuoso not available (%s). Falling back to rdflib.", e)
        return False


def _init_rdflib():
    """Load sample TTL into an rdflib graph."""
    global _rdflib_graph
    if _rdflib_graph is not None:
        return
    from rdflib import Graph
    ttl_path = SAMPLE_TTL
    if not ttl_path.exists():
        # try 100-sample as last resort
        from config import SAMPLE_TTL_100
        ttl_path = SAMPLE_TTL_100
    logger.info("Loading rdflib graph from %s …", ttl_path)
    g = Graph()
    g.parse(str(ttl_path), format="turtle")
    _rdflib_graph = g
    logger.info("rdflib graph loaded: %d triples", len(g))


def _ensure_client():
    """Initialize whichever backend is available."""
    global _using_virtuoso
    if _using_virtuoso or _rdflib_graph is not None:
        return
    if not _try_init_virtuoso():
        _init_rdflib()


def execute_sparql(query: str, timeout: int = 30) -> list[dict]:
    """
    Execute a SPARQL SELECT query and return rows as a list of dicts.
    Handles both Virtuoso (remote) and rdflib (local) backends transparently.

    Args:
        query:   Full SPARQL query string (with or without prefixes).
        timeout: Seconds to wait for Virtuoso response.

    Returns:
        List of result rows, each as {varname: value_string}.
    """
    _ensure_client()

    # Always prepend common prefixes so query authors don't have to repeat them.
    if not query.strip().lower().startswith("prefix") and PREFIXES not in query:
        full_query = PREFIXES + "\n" + query
    else:
        full_query = query

    if _using_virtuoso:
        return _exec_virtuoso(full_query, timeout)
    else:
        return _exec_rdflib(full_query, timeout)


def _exec_virtuoso(query: str, timeout: int) -> list[dict]:
    from SPARQLWrapper import SPARQLWrapper, JSON
    sw = SPARQLWrapper(SPARQL_ENDPOINT)
    sw.setReturnFormat(JSON)
    sw.setTimeout(timeout)
    # Inject named graph if not present
    if SPARQL_GRAPH_URI and "FROM" not in query.upper():
        query = _inject_named_graph(query, SPARQL_GRAPH_URI)
    sw.setQuery(query)
    t0 = time.time()
    results = sw.query().convert()
    latency = time.time() - t0
    logger.debug("Virtuoso query took %.2fs", latency)
    rows = []
    for binding in results.get("results", {}).get("bindings", []):
        row = {k: v["value"] for k, v in binding.items()}
        rows.append(row)
    return rows


def _exec_rdflib(query: str, timeout: int = 30) -> list[dict]:
    """Execute SPARQL against the rdflib in-memory graph with a timeout."""
    import concurrent.futures

    def _run():
        results = _rdflib_graph.query(query)
        rows = []
        for row in results:
            d = {}
            for var in results.vars:
                val = row[var]
                d[str(var)] = str(val) if val is not None else ""
            rows.append(d)
        return rows

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_run)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            logger.warning("rdflib query timed out after %ds — returning empty result", timeout)
            return []


def _inject_named_graph(query: str, graph_uri: str) -> str:
    """Insert FROM <graph_uri> after SELECT … WHERE { into a SPARQL query."""
    upper = query.upper()
    where_idx = upper.find("WHERE")
    if where_idx == -1:
        return query
    return query[:where_idx] + f"FROM <{graph_uri}> " + query[where_idx:]


def is_using_virtuoso() -> bool:
    _ensure_client()
    return _using_virtuoso


# ── Entity Index ───────────────────────────────────────────────────────────────

_entity_index: Optional[dict] = None   # food_label_lower → URI string


def build_entity_index(force_rebuild: bool = False) -> dict:
    """
    Build a mapping: lowercase food label → URI string.
    Uses SPARQL to enumerate all FoodItem rdfs:label values.
    Cached in memory after first call.
    """
    global _entity_index
    if _entity_index is not None and not force_rebuild:
        return _entity_index

    logger.info("Building entity index (food name → URI) …")
    query = """
    SELECT ?food ?label WHERE {
        ?food a :FoodItem ;
              rdfs:label ?label .
    }
    """
    rows = execute_sparql(query)
    index = {}
    for row in rows:
        label = row.get("label", "").strip()
        uri   = row.get("food", "").strip()
        if label and uri:
            index[label.lower()] = uri
    _entity_index = index
    logger.info("Entity index built: %d food items", len(index))
    return index


def get_nutrient_map() -> dict:
    """Load nutrient_map.json and return as {local_name: metadata_dict}."""
    with open(NUTRIENT_MAP, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {v["local_name"]: v for v in raw.values()}


def get_nutrient_map_by_label() -> dict:
    """Return {short_label_lower: metadata_dict} for quick lookup."""
    with open(NUTRIENT_MAP, "r", encoding="utf-8") as f:
        raw = json.load(f)
    result = {}
    for v in raw.values():
        if v.get("short_label"):
            result[v["short_label"].lower()] = v
        if v.get("full_label"):
            result[v["full_label"].lower()] = v
    return result
