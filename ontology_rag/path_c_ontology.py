"""
path_c_ontology.py — Path C: Full ontology context → LLM answer.

Strategy:
  - Feed a compact but complete TBox (class/property schema) + statistics
  - Include 20 representative food ABox examples from the sample TTL
  - Include the full nutrient taxonomy (all 109 nutrients)
  - LLM reasons directly over the ontology structure (DL reasoning)

This path demonstrates hypernym/category-level reasoning that text-only RAG
cannot do — e.g., "summarize the nutritional profile of all dairy products."

Based on:
  - Abstract claim: "LLMs consume the entire Food ontology as context"
  - arXiv:2511.05991: OWL TBox + representative ABox beats pure vector RAG
"""

import json
import time
import logging

from config import NUTRIENT_MAP, SAMPLE_TTL_100, SAMPLE_TTL
from llm_client import chat

logger = logging.getLogger(__name__)

# ── Static TBox Description (class hierarchy + properties) ────────────────────
TBOX_DESCRIPTION = """
# USDA Food Knowledge Graph — Ontology (OWL/DL)

## Namespace
PREFIX : <https://example.org/foodkg#>

## Class Hierarchy (TBox)

owl:Thing
 └─ :FoodItem          (≈454,000 instances — all USDA FoodData Central branded foods)
 └─ :Nutrient          (109 instances — nutritional components)
 └─ :NutrientAmount    (≈42M instances — links food to nutrient with quantity)

## OWL Object Properties
| Property               | Domain          | Range           | Cardinality |
|------------------------|-----------------|-----------------|-------------|
| :hasNutrientAmount     | :FoodItem       | :NutrientAmount | 0..*        |
| :hasNutrient           | :NutrientAmount | :Nutrient       | exactly 1   |

## OWL Data Properties on :FoodItem
| Property               | Range          | Example Value                          |
|------------------------|----------------|----------------------------------------|
| rdfs:label             | xsd:string     | "Cheerios Cereal"                      |
| :fdcId                 | xsd:integer    | 171477                                 |
| :brandOwner            | xsd:string     | "General Mills"                        |
| :brandedFoodCategory   | xsd:string     | "Breakfast Cereals"                    |
| :ingredients           | xsd:string     | "Whole Grain Oats, Modified Starch..." |
| :servingSize           | xsd:decimal    | 28.0                                   |
| :servingSizeUnit       | xsd:string     | "GRM"                                  |
| :marketCountry         | xsd:string     | "United States"                        |
| :gtinUpc               | xsd:string     | "016000275287"                         |

## OWL Data Properties on :NutrientAmount
| Property               | Range          | Example Value |
|------------------------|----------------|---------------|
| :amountValue           | xsd:decimal    | 31.02         |
| :amountUnit            | xsd:string     | "g"           |
| :hasNutrientLabel      | xsd:string     | "Protein"     |

## OWL Data Properties on :Nutrient
| Property               | Range          | Example Value |
|------------------------|----------------|---------------|
| rdfs:label             | xsd:string     | "Protein"     |
| skos:prefLabel         | xsd:string     | "Protein"     |
| :fda_id                | xsd:integer    | 1003          |
| vaem:acronym           | xsd:string     | "Ca"          |

## Description Logic Axioms
- :FoodItem ⊑ ∃:hasNutrientAmount.:NutrientAmount
- :NutrientAmount ⊑ =1 :hasNutrient.:Nutrient
- :Nutrient ⊑ ∃:fda_id.xsd:integer

## Knowledge Graph Statistics
- Total RDF triples: ≈42,820,835
- FoodItem instances: ≈454,000
- Nutrient instances: 109
- NutrientAmount (blank) nodes: ≈42M
- Data source: USDA FoodData Central Branded Foods (2025)
- SPARQL endpoint: http://localhost:8890/sparql (Virtuoso 7)
"""


def _load_nutrient_taxonomy() -> str:
    """Load all 109 nutrients from nutrient_map.json as a formatted taxonomy."""
    with open(NUTRIENT_MAP, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # Group by category (inferred from nutrient names)
    macros, vitamins, minerals, fatty_acids, other = [], [], [], [], []
    for v in sorted(raw.values(), key=lambda x: int(x.get("fda_id", 9999))):
        label  = v.get("short_label", "")
        unit   = v.get("unit", "")
        fda_id = v.get("fda_id", "")
        acronym = v.get("acronym", "")
        entry   = f"  {label} ({unit})" + (f" [{acronym}]" if acronym else "")

        lbl_lower = label.lower()
        if any(w in lbl_lower for w in ["vitamin", "thiamin", "riboflavin", "niacin",
                                          "folate", "choline", "biotin", "pantothenic"]):
            vitamins.append(entry)
        elif any(w in lbl_lower for w in ["calcium", "iron", "magnesium", "phosphor",
                                            "potassium", "sodium", "zinc", "copper",
                                            "manganese", "selenium", "fluoride", "iodine",
                                            "chromium", "molybdenum"]):
            minerals.append(entry)
        elif any(w in lbl_lower for w in ["fatty", "saturated", "monounsaturated",
                                            "polyunsaturated", "omega", "linoleic",
                                            "linolenic", "eicosa", "docosa", "arachidic"]):
            fatty_acids.append(entry)
        elif any(w in lbl_lower for w in ["protein", "fat", "carbohydrate", "energy",
                                            "sugar", "fiber", "water", "ash", "alcohol",
                                            "caffeine", "cholesterol", "starch"]):
            macros.append(entry)
        else:
            other.append(entry)

    lines = ["## Complete Nutrient Taxonomy (109 nutrients)\n"]
    for title, group in [
        ("Macronutrients & Energy", macros),
        ("Vitamins", vitamins),
        ("Minerals", minerals),
        ("Fatty Acids", fatty_acids),
        ("Other Compounds", other),
    ]:
        if group:
            lines.append(f"### {title}")
            lines.extend(group)
            lines.append("")
    return "\n".join(lines)


def _load_abox_examples(n: int = 20) -> str:
    """Load n representative food examples from the sample TTL as ABox triples."""
    try:
        from rdflib import Graph, Namespace, RDF, RDFS

        EX = Namespace("https://example.org/foodkg#")
        ttl_path = SAMPLE_TTL_100
        if not ttl_path.exists():
            ttl_path = SAMPLE_TTL

        g = Graph()
        g.parse(str(ttl_path), format="turtle")

        lines = [f"## Representative ABox Examples ({n} food items)\n"]
        count = 0
        for food_uri in g.subjects(RDF.type, EX.FoodItem):
            if count >= n:
                break
            label    = str(g.value(food_uri, RDFS.label) or "")
            brand    = str(g.value(food_uri, EX.brandOwner) or "")
            category = str(g.value(food_uri, EX.brandedFoodCategory) or "")

            nutrients = []
            for na in g.objects(food_uri, EX.hasNutrientAmount):
                nut_uri = g.value(na, EX.hasNutrient)
                amount  = g.value(na, EX.amountValue)
                unit    = g.value(na, EX.amountUnit)
                nname   = g.value(na, EX.hasNutrientLabel)
                if amount and nname:
                    u = str(unit) if unit else ""
                    nutrients.append(f"{nname}={amount}{u}")

            entry = f":{food_uri.split('#')[-1]} a :FoodItem"
            entry += f' ; rdfs:label "{label}"'
            if brand:
                entry += f' ; :brandOwner "{brand}"'
            if category:
                entry += f' ; :brandedFoodCategory "{category}"'
            if nutrients:
                nut_sample = " ; ".join(f":hasNutrient [{n}]" for n in nutrients[:8])
                entry += f" ; {nut_sample}"
            entry += " ."
            lines.append(entry)
            count += 1

        return "\n".join(lines)
    except Exception as e:
        logger.warning("Could not load ABox examples: %s", e)
        return "## ABox Examples\n(Sample TTL not available — see full KG at Virtuoso endpoint)"


# ── Assemble Full Ontology Context ────────────────────────────────────────────

def build_ontology_context() -> str:
    """
    Assemble the full ontology context: TBox + nutrient taxonomy + ABox examples.
    Total: ~3,000–5,000 tokens.
    """
    nutrient_tax = _load_nutrient_taxonomy()
    abox_examples = _load_abox_examples(n=20)
    context = "\n\n".join([TBOX_DESCRIPTION, nutrient_tax, abox_examples])
    return context


# ── Path C Runner ─────────────────────────────────────────────────────────────

def run(user_question: str, verbose: bool = False) -> dict:
    """
    Execute Path C: Full ontology context → LLM reasoning → answer.

    Returns:
        {
          "path": "C",
          "question": str,
          "context": str,
          "answer": str,
          "context_tokens_approx": int,
          "latency_total": float,
        }
    """
    t_start = time.time()

    context = build_ontology_context()
    ctx_tokens_approx = len(context) // 4  # rough token estimate

    if verbose:
        print(f"[Path C] Ontology context: ~{ctx_tokens_approx} tokens")

    answer_system = """You are a Description Logic reasoning expert for food and nutrition.

You have access to the complete USDA Food Knowledge Graph ontology including:
- The full OWL class hierarchy and property definitions
- All 109 nutrient types with their units and categories
- Representative food item examples

Use ontology-level reasoning (hypernyms, class membership, property constraints) to answer
the question. You can make inferences about food categories, nutrient relationships, and
hierarchical generalizations that go beyond individual food items.

When the question asks about a category (e.g., "dairy products", "breakfast cereals"),
reason at the class level — not just individual instances.
"""

    answer_prompt = f"""## Food Knowledge Graph Ontology
{context}

## User Question
{user_question}

Provide a comprehensive answer using ontology-level reasoning. Where relevant, explain
your reasoning using the class hierarchy and property relationships above."""

    answer = chat(answer_system, answer_prompt, strong=True)  # use stronger model for DL reasoning
    latency = time.time() - t_start

    return {
        "path": "C",
        "question": user_question,
        "context": context,
        "answer": answer,
        "context_tokens_approx": ctx_tokens_approx,
        "latency_total": round(latency, 3),
    }
