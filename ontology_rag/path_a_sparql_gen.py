"""
path_a_sparql_gen.py — Path A: LLM generates SPARQL → Virtuoso → verbalized answer.

Pipeline:
  1. 4-layer prompt (schema + few-shot + CoT instructions + user query)
  2. LLM generates SPARQL with <<placeholder>> entity names
  3. PGMR: resolve placeholders against entity index
  4. Execute SPARQL on Virtuoso (or rdflib fallback)
  5. Verbalize results → feed back to LLM for final answer

Based on:
  - PGMR (arXiv:2502.13369): placeholder-based URI resolution
  - SPARQL-LLM (arXiv:2512.14277): schema injection + semantic few-shot
"""

import re
import time
import logging
from difflib import get_close_matches

from sparql_client import execute_sparql, build_entity_index
from llm_client import chat
from config import SPARQL_GEN_FEW_SHOT_COUNT, SPARQL_MAX_RETRIES, SPARQL_RESULT_LIMIT

logger = logging.getLogger(__name__)

# ── ShEx-style Schema (Layer 1) ────────────────────────────────────────────────
ONTOLOGY_SCHEMA = """
## USDA Food Knowledge Graph — Ontology Schema

PREFIX :    <https://example.org/foodkg#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

### Classes
- :FoodItem       — A branded food product from USDA FoodData Central
- :Nutrient       — A nutritional component (protein, fat, vitamins, minerals, etc.)
- :NutrientAmount — Links a FoodItem to a Nutrient with a quantity

### Key Properties on :FoodItem
  :fdcId              xsd:integer       (USDA FoodData Central ID)
  rdfs:label          xsd:string        (food description/name)
  :brandOwner         xsd:string        (manufacturer brand)
  :brandedFoodCategory xsd:string       (food category, e.g. "Snacks")
  :ingredients        xsd:string        (full ingredient list text)
  :servingSize        xsd:decimal       (numeric serving size)
  :servingSizeUnit    xsd:string        (unit: GRM, ML, etc.)
  :marketCountry      xsd:string        (e.g. "United States")
  :hasNutrientAmount  :NutrientAmount   (links to nutrient amounts — 0-to-many)

### Key Properties on :NutrientAmount
  :hasNutrient        :Nutrient         (which nutrient)
  :amountValue        xsd:decimal       (numeric amount per serving)
  :amountUnit         xsd:string        (g, mg, kcal, µg, IU, etc.)
  :hasNutrientLabel   xsd:string        (human-readable nutrient name)

### Key Properties on :Nutrient
  rdfs:label          xsd:string        (nutrient name, e.g. "Protein")
  :fda_id             xsd:integer       (FDA nutrient ID)

### Important Notes
- Always filter food names with CONTAINS(LCASE(?label), LCASE("..."))
- Use OPTIONAL for amountUnit as it may be absent
- Always add LIMIT to avoid timeouts
- For foods by category use: FILTER(CONTAINS(LCASE(?cat), LCASE("dairy")))
- Nutrient amounts are per-serving (not per 100g) unless stated otherwise
"""

# ── Few-Shot SPARQL Examples (Layer 2) ────────────────────────────────────────
FEW_SHOT_EXAMPLES = [
    {
        "question": "How much protein is in chicken breast?",
        "sparql": """SELECT ?label ?amount ?unit WHERE {
  ?food a :FoodItem ;
        rdfs:label ?label ;
        :hasNutrientAmount ?na .
  ?na :hasNutrient ?nutrient ;
      :amountValue ?amount .
  OPTIONAL { ?na :amountUnit ?unit }
  ?nutrient rdfs:label ?nname .
  FILTER(CONTAINS(LCASE(?label), LCASE("chicken breast")))
  FILTER(CONTAINS(LCASE(?nname), LCASE("protein")))
} LIMIT 10"""
    },
    {
        "question": "What is the calorie content of whole milk?",
        "sparql": """SELECT ?label ?amount ?unit WHERE {
  ?food a :FoodItem ;
        rdfs:label ?label ;
        :hasNutrientAmount ?na .
  ?na :hasNutrient ?nutrient ;
      :amountValue ?amount .
  OPTIONAL { ?na :amountUnit ?unit }
  ?nutrient rdfs:label ?nname .
  FILTER(CONTAINS(LCASE(?label), LCASE("whole milk")))
  FILTER(CONTAINS(LCASE(?nname), LCASE("energy")))
} LIMIT 10"""
    },
    {
        "question": "Which foods have more than 20g of protein per serving?",
        "sparql": """SELECT ?label ?amount WHERE {
  ?food a :FoodItem ;
        rdfs:label ?label ;
        :hasNutrientAmount ?na .
  ?na :hasNutrient ?nutrient ;
      :amountValue ?amount .
  ?nutrient rdfs:label ?nname .
  FILTER(CONTAINS(LCASE(?nname), LCASE("protein")))
  FILTER(?amount > 20)
} ORDER BY DESC(?amount) LIMIT 20"""
    },
    {
        "question": "What is the sodium content of potato chips?",
        "sparql": """SELECT ?label ?amount ?unit WHERE {
  ?food a :FoodItem ;
        rdfs:label ?label ;
        :hasNutrientAmount ?na .
  ?na :hasNutrient ?nutrient ;
      :amountValue ?amount .
  OPTIONAL { ?na :amountUnit ?unit }
  ?nutrient rdfs:label ?nname .
  FILTER(CONTAINS(LCASE(?label), LCASE("potato chip")))
  FILTER(CONTAINS(LCASE(?nname), LCASE("sodium")))
} LIMIT 10"""
    },
    {
        "question": "Find foods with high fiber (more than 5g) and low fat (less than 3g).",
        "sparql": """SELECT ?label ?fiber ?fat WHERE {
  ?food a :FoodItem ;
        rdfs:label ?label ;
        :hasNutrientAmount ?na1 ;
        :hasNutrientAmount ?na2 .
  ?na1 :hasNutrient ?n1 ; :amountValue ?fiber .
  ?na2 :hasNutrient ?n2 ; :amountValue ?fat .
  ?n1 rdfs:label ?nname1 . FILTER(CONTAINS(LCASE(?nname1), LCASE("fiber")))
  ?n2 rdfs:label ?nname2 . FILTER(CONTAINS(LCASE(?nname2), LCASE("fat")))
  FILTER(?fiber > 5 && ?fat < 3)
} LIMIT 20"""
    },
    {
        "question": "What brand makes the most types of bread?",
        "sparql": """SELECT ?brand (COUNT(?food) AS ?count) WHERE {
  ?food a :FoodItem ;
        rdfs:label ?label ;
        :brandOwner ?brand .
  FILTER(CONTAINS(LCASE(?label), LCASE("bread")))
} GROUP BY ?brand ORDER BY DESC(?count) LIMIT 10"""
    },
    {
        "question": "List all dairy products with their protein content.",
        "sparql": """SELECT ?label ?amount WHERE {
  ?food a :FoodItem ;
        rdfs:label ?label ;
        :brandedFoodCategory ?cat ;
        :hasNutrientAmount ?na .
  ?na :hasNutrient ?nutrient ;
      :amountValue ?amount .
  ?nutrient rdfs:label ?nname .
  FILTER(CONTAINS(LCASE(?cat), LCASE("dairy")))
  FILTER(CONTAINS(LCASE(?nname), LCASE("protein")))
} ORDER BY DESC(?amount) LIMIT 20"""
    },
    {
        "question": "What is the sugar content of Greek yogurt?",
        "sparql": """SELECT ?label ?amount ?unit WHERE {
  ?food a :FoodItem ;
        rdfs:label ?label ;
        :hasNutrientAmount ?na .
  ?na :hasNutrient ?nutrient ;
      :amountValue ?amount .
  OPTIONAL { ?na :amountUnit ?unit }
  ?nutrient rdfs:label ?nname .
  FILTER(CONTAINS(LCASE(?label), LCASE("greek yogurt")))
  FILTER(CONTAINS(LCASE(?nname), LCASE("sugar")))
} LIMIT 10"""
    },
    {
        "question": "Compare protein and fat content of salmon and tuna.",
        "sparql": """SELECT ?label ?nname ?amount ?unit WHERE {
  ?food a :FoodItem ;
        rdfs:label ?label ;
        :hasNutrientAmount ?na .
  ?na :hasNutrient ?nutrient ;
      :amountValue ?amount .
  OPTIONAL { ?na :amountUnit ?unit }
  ?nutrient rdfs:label ?nname .
  FILTER(CONTAINS(LCASE(?label), LCASE("salmon")) || CONTAINS(LCASE(?label), LCASE("tuna")))
  FILTER(CONTAINS(LCASE(?nname), LCASE("protein")) || CONTAINS(LCASE(?nname), LCASE("fat")))
} ORDER BY ?label LIMIT 40"""
    },
    {
        "question": "Which snack foods have the least sodium?",
        "sparql": """SELECT ?label ?amount WHERE {
  ?food a :FoodItem ;
        rdfs:label ?label ;
        :brandedFoodCategory ?cat ;
        :hasNutrientAmount ?na .
  ?na :hasNutrient ?nutrient ;
      :amountValue ?amount .
  ?nutrient rdfs:label ?nname .
  FILTER(CONTAINS(LCASE(?cat), LCASE("snack")))
  FILTER(CONTAINS(LCASE(?nname), LCASE("sodium")))
} ORDER BY ASC(?amount) LIMIT 15"""
    },
]

# ── System Prompt (Layer 3 Instructions) ──────────────────────────────────────
SPARQL_GEN_SYSTEM = """You are a SPARQL expert for a food knowledge graph.

Your task is to generate a valid SPARQL SELECT query based on a user question.

## Rules
1. Think step-by-step: first identify food/nutrient entities, then the graph pattern needed.
2. Use CONTAINS(LCASE(?var), LCASE("...")) for all string matching — never exact URI matching.
3. Use <<entity name>> as a placeholder ONLY if you need to reference a specific food by name
   that would need URI resolution. For name-based searches, use CONTAINS instead.
4. Always add LIMIT (max 50 unless user asks for more).
5. Only use predicates defined in the schema. Do not invent new properties.
6. Output ONLY the SPARQL query — no explanation, no markdown code fences.
"""


def _build_sparql_prompt(user_question: str, few_shot_count: int = SPARQL_GEN_FEW_SHOT_COUNT) -> str:
    """Build the 4-layer prompt for SPARQL generation."""
    examples_block = ""
    for i, ex in enumerate(FEW_SHOT_EXAMPLES[:few_shot_count], 1):
        examples_block += f"\n## Example {i}\nQuestion: {ex['question']}\nSPARQL:\n{ex['sparql']}\n"

    return f"""## Ontology Schema
{ONTOLOGY_SCHEMA}

## Example SPARQL Queries (few-shot)
{examples_block}

## User Question
{user_question}

Generate the SPARQL query now. Output ONLY the SPARQL — no markdown fences, no explanation."""


def _extract_sparql(llm_output: str) -> str:
    """Strip markdown fences and extra text from LLM output."""
    # Remove ```sparql ... ``` or ``` ... ```
    code = re.sub(r"```(?:sparql)?\s*", "", llm_output)
    code = re.sub(r"```", "", code)
    # Extract from SELECT/ASK/CONSTRUCT/DESCRIBE to end
    m = re.search(r"(SELECT|ASK|CONSTRUCT|DESCRIBE)\b", code, re.IGNORECASE)
    if m:
        code = code[m.start():]
    return code.strip()


def _resolve_placeholders(sparql: str, entity_index: dict) -> str:
    """
    PGMR: Replace <<entity name>> placeholders with real URIs from entity_index.
    Falls back to a CONTAINS filter if no match found.
    """
    placeholders = re.findall(r"<<([^>]+)>>", sparql)
    for ph in placeholders:
        ph_lower = ph.lower()
        # Exact match
        if ph_lower in entity_index:
            uri = entity_index[ph_lower]
            sparql = sparql.replace(f"<<{ph}>>", f"<{uri}>")
        else:
            # Fuzzy match
            candidates = get_close_matches(ph_lower, entity_index.keys(), n=1, cutoff=0.6)
            if candidates:
                uri = entity_index[candidates[0]]
                sparql = sparql.replace(f"<<{ph}>>", f"<{uri}>")
                logger.debug("PGMR resolved '%s' → '%s' (fuzzy)", ph, candidates[0])
            else:
                # Can't resolve — replace with FILTER pattern
                sparql = sparql.replace(
                    f"<<{ph}>>",
                    f'?_resolved_node  # UNRESOLVED: {ph} — add FILTER(CONTAINS(LCASE(?label), LCASE("{ph}")))'
                )
                logger.warning("PGMR could not resolve placeholder: %s", ph)
    return sparql


def _verbalize_results(rows: list[dict], user_question: str) -> str:
    """Convert SPARQL result rows into a human-readable context string."""
    if not rows:
        return "No matching food items were found in the knowledge graph."

    lines = [f"Knowledge Graph Results ({len(rows)} rows):"]
    # Group by food label if present
    by_food = {}
    for row in rows:
        food_key = row.get("label", row.get("food", "Unknown"))
        if food_key not in by_food:
            by_food[food_key] = []
        by_food[food_key].append(row)

    for food_name, food_rows in list(by_food.items())[:20]:
        lines.append(f"\nFood: {food_name}")
        for row in food_rows[:15]:
            parts = []
            for k, v in row.items():
                if k not in ("food", "label") and v:
                    parts.append(f"{k}={v}")
            if parts:
                lines.append("  " + ", ".join(parts))

    return "\n".join(lines)


def run(user_question: str, verbose: bool = False) -> dict:
    """
    Execute Path A: LLM→SPARQL→Virtuoso→LLM answer.

    Returns:
        {
          "path": "A",
          "question": str,
          "generated_sparql": str,
          "sparql_exec_success": bool,
          "result_rows": int,
          "context": str,          # verbalized triples
          "answer": str,           # final LLM answer
          "latency_total": float,
        }
    """
    t_start = time.time()
    entity_index = build_entity_index()

    # ── Step 1: Generate SPARQL ────────────────────────────────────────────────
    prompt = _build_sparql_prompt(user_question)
    raw_sparql = chat(SPARQL_GEN_SYSTEM, prompt)
    sparql_query = _extract_sparql(raw_sparql)

    # ── Step 2: PGMR placeholder resolution ───────────────────────────────────
    sparql_query = _resolve_placeholders(sparql_query, entity_index)

    if verbose:
        print(f"[Path A] Generated SPARQL:\n{sparql_query}\n")

    # ── Step 3: Execute with retry loop ───────────────────────────────────────
    exec_success = False
    rows = []
    last_error = ""
    sparql_to_run = sparql_query

    for attempt in range(1, SPARQL_MAX_RETRIES + 1):
        try:
            rows = execute_sparql(sparql_to_run)
            exec_success = True
            break
        except Exception as e:
            last_error = str(e)
            logger.warning("SPARQL exec attempt %d failed: %s", attempt, e)
            if attempt < SPARQL_MAX_RETRIES:
                # Ask LLM to fix the error
                fix_prompt = f"""The SPARQL query below raised an error. Fix it.

Error: {last_error}

SPARQL:
{sparql_to_run}

Output ONLY the corrected SPARQL query."""
                raw_fixed = chat(SPARQL_GEN_SYSTEM, fix_prompt)
                sparql_to_run = _extract_sparql(raw_fixed)

    # ── Step 4: Verbalize results ──────────────────────────────────────────────
    context = _verbalize_results(rows, user_question)

    # ── Step 5: Final LLM answer ───────────────────────────────────────────────
    answer_system = (
        "You are a nutrition expert. Answer the user's question strictly based on the "
        "knowledge graph data provided. Do not add information not present in the data. "
        "If the data is empty, say so clearly."
    )
    answer_prompt = f"""User question: {user_question}

Retrieved knowledge graph data:
{context}

Provide a clear, accurate answer based only on this data."""

    answer = chat(answer_system, answer_prompt)
    latency = time.time() - t_start

    return {
        "path": "A",
        "question": user_question,
        "generated_sparql": sparql_query,
        "sparql_exec_success": exec_success,
        "result_rows": len(rows),
        "context": context,
        "answer": answer,
        "latency_total": round(latency, 3),
        "error": last_error if not exec_success else "",
    }
