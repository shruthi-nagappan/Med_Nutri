#!/usr/bin/env python3
"""
kg_from_map.py  (previously build_ttl_from_map.py)

Create a Turtle KG from:
 - a nutrient mapping JSON (fda_id -> metadata with 'local_name')
 - a large food JSON (streamed)

Usage:
  # sample run (first 100 foods)
  python kg_from_map.py \
    --mapping sample_map_100.json \
    --input /path/your_large_foods.json \
    --out sample_kg_100.ttl \
    --n 100 \
    --verbose

  # full run (omit --n or use --n 0 to process all)
  python kg_from_map.py --mapping sample_map.json --input big.json --out all_foods.ttl

Dependencies:
  pip install ijson
  pip install rdflib   # optional (rdflib writer)
"""

import argparse
import json
import re
from pathlib import Path
from decimal import Decimal, InvalidOperation

# -------------------------
# Helpers
# -------------------------

def detect_prefix(path):
    try:
        with open(path, 'rb') as fh:
            start = fh.read(8192).decode('utf-8', errors='ignore')
    except Exception:
        return 'BrandedFoods.item'
    if '"BrandedFoods"' in start or "'BrandedFoods'" in start:
        return 'BrandedFoods.item'
    if '"foods"' in start or "'foods'" in start:
        return 'foods.item'
    if start.lstrip().startswith('['):
        return 'item'
    return 'BrandedFoods.item'

def safe_literal(txt):
    """Return a TTL-safe quoted string (simple escaping). Keeps strings as-is if None returns None."""
    if txt is None:
        return None
    s = str(txt)
    s = s.replace('\\', '\\\\').replace('"', '\\"')
    return f'"{s}"'

def load_mapping(map_path):
    """Load nutrient mapping JSON and normalize keys to ints where possible."""
    with open(map_path, 'r', encoding='utf-8') as fh:
        data = json.load(fh)
    mapping = {}
    for k, v in data.items():
        try:
            kid = int(k)
        except Exception:
            kid = k
        local = v.get('local_name') or v.get('local') or None
        if not local:
            lab = v.get('full_label') or v.get('short_label') or f"Nutrient_{kid}"
            local = re.sub(r'[^0-9A-Za-z]+', '_', lab).strip('_')
            if not re.match(r'^[A-Za-z]', local):
                local = f"N_{local}"
        mapping[kid] = {
            "fda_id": v.get('fda_id', kid),
            "number": v.get('number'),
            "unit": v.get('unit'),
            "short_label": v.get('short_label'),
            "full_label": v.get('full_label'),
            "local_name": local,
            "acronym": v.get('acronym')
        }
    return mapping

def stream_foods(input_path, prefix_hint, n, verbose=False):
    """Generator that streams food items using ijson.items with progress prints."""
    import ijson
    prefix = prefix_hint or detect_prefix(input_path)
    if verbose:
        print(f"[i] ijson prefix: {prefix}")
    count = 0
    with open(input_path, 'rb') as fh:
        for food in ijson.items(fh, prefix):
            if not isinstance(food, dict):
                continue
            yield food
            count += 1
            if verbose and count % 10000 == 0:
                print(f"[i] streamed {count} foods...")
            # stop if a positive integer limit provided
            if n is not None and isinstance(n, int) and n > 0 and count >= n:
                break

# -------------------------
# Numeric formatting helper (no scientific notation)
# -------------------------

def format_amount_value(amount_val):
    """
    Return a string representation for numeric literals without scientific notation.
    - int -> '42'
    - float 71.0 -> '71.0' (preserve .0)
    - float 3.86 -> '3.86'
    - Decimal or numeric strings handled to decimal fixed form
    - None -> '0'
    """
    if amount_val is None:
        return '0'
    # ints
    if isinstance(amount_val, int):
        return str(amount_val)
    # floats
    if isinstance(amount_val, float):
        if amount_val.is_integer():
            # preserve .0 if source was float-like
            return f"{int(amount_val)}.0"
        try:
            d = Decimal(str(amount_val))
            return format(d.normalize(), 'f')
        except (InvalidOperation, ValueError):
            return repr(amount_val)
    # Decimal
    if isinstance(amount_val, Decimal):
        return format(amount_val.normalize(), 'f')
    # string or other
    if isinstance(amount_val, str):
        s = amount_val.strip()
        try:
            d = Decimal(s)
            return format(d.normalize(), 'f')
        except Exception:
            return s
    # fallback coerce to Decimal
    try:
        d = Decimal(str(amount_val))
        return format(d.normalize(), 'f')
    except Exception:
        return str(amount_val)

# -------------------------
# Plain TTL writer (streaming)
# -------------------------

def write_ttl_plain(output_path, mapping, foods_iterable, verbose=False, progress_interval=10000):
    """Write TTL using streaming plain-text approach (safe for very large outputs)."""
    outp = Path(output_path)
    outp.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as fh:
        # prefixes
        fh.write('@prefix : <https://example.org/foodkg#> .\n')
        fh.write('@prefix nut: <https://example.org/nutrient/> .\n')
        fh.write('@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n')
        fh.write('@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n')
        fh.write('@prefix vaem: <http://www.linkedmodel.org/schema/vaem#> .\n')
        fh.write('@prefix skos: <http://www.w3.org/2004/02/skos/core#> .\n')
        fh.write('@prefix owl: <http://www.w3.org/2002/07/owl#> .\n\n')

        # classes
        fh.write(':FoodItem a owl:Class ;\n    rdfs:label "Food Item"@en .\n\n')
        fh.write(':Nutrient a owl:Class ;\n    rdfs:label "Nutrient"@en .\n\n')

        # nutrients section (sorted stable)
        written_locals = set()
        for fid, meta in sorted(mapping.items(), key=lambda kv: str(kv[1].get('local_name') or kv[0])):
            local = meta.get('local_name')
            if not local or local in written_locals:
                continue
            written_locals.add(local)
            fh.write(f":{local} a :Nutrient ;\n")
            short = meta.get('short_label')
            full = meta.get('full_label')
            if short:
                fh.write(f'    rdfs:label {safe_literal(short)}@en ;\n')
                fh.write(f'    skos:prefLabel {safe_literal(short)} ;\n')
            if full and full != short:
                fh.write(f'    rdfs:label {safe_literal(full)}@en ;\n')
            if meta.get('acronym'):
                fh.write(f'    vaem:acronym {safe_literal(meta.get("acronym"))} ;\n')
            fh.write(f'    :fda_id {meta.get("fda_id")} .\n\n')

        # foods section (streamed)
        count = 0
        for food in foods_iterable:
            count += 1
            if verbose and count % progress_interval == 0:
                print(f"[i] written {count} food nodes...")

            fdc_raw = food.get('fdcId') or food.get('fdcID') or food.get('fdc_id') or food.get('fdc')
            if fdc_raw is None:
                fdc_key = food.get('gtinUpc') or (food.get('description') or '')[:50]
                fdc_key = re.sub(r'[^0-9A-Za-z_]', '_', str(fdc_key))
                fnode = f":{fdc_key}"
                # do not write numeric fdcId property for non-numeric key
            else:
                fnode = f":{fdc_raw}"

            props = []
            desc = food.get('description') or food.get('descriptionLong') or food.get('brandOwner') or None
            if desc:
                props.append(f"rdfs:label {safe_literal(desc)}")
            if food.get('brandOwner'):
                props.append(f':brandOwner {safe_literal(food.get("brandOwner"))}')
            if food.get('brandedFoodCategory'):
                props.append(f':brandedFoodCategory {safe_literal(food.get("brandedFoodCategory"))}')
            if food.get('dataSource'):
                props.append(f':dataSource {safe_literal(food.get("dataSource"))}')
            # numeric fdcId
            if fdc_raw is not None:
                try:
                    int(fdc_raw)
                    props.append(f':fdcId {fdc_raw}')
                except Exception:
                    # skip numeric property if not integer
                    pass
            if food.get('gtinUpc'):
                props.append(f':gtinUpc {safe_literal(food.get("gtinUpc"))}')

            # nutrient amounts assembly
            nutrient_list = food.get('foodNutrients') or food.get('nutrients') or []
            if isinstance(nutrient_list, dict):
                nutrient_list = [nutrient_list]
            amounts_fragments = []
            for fn in nutrient_list:
                n_block = None
                if isinstance(fn, dict):
                    n_block = fn.get('nutrient') or fn
                else:
                    n_block = fn if isinstance(fn, dict) else None
                if not isinstance(n_block, dict):
                    continue
                nid = n_block.get('id') or n_block.get('nutrientId') or n_block.get('nutrient_id')
                try:
                    nid_key = int(nid)
                except Exception:
                    nid_key = nid
                amount_val = fn.get('amount') if isinstance(fn, dict) else None
                unit = n_block.get('unitName') or n_block.get('unit') or None
                # target nutrient node
                if isinstance(nid_key, int) and nid_key in mapping:
                    target = f":{mapping[nid_key]['local_name']}"
                else:
                    target = f"nut:{nid_key}"
                amt_unit = safe_literal(unit) if unit else None
                amt_value_str = format_amount_value(amount_val)
                parts = [f'a :NutrientAmount ;']
                if amt_unit:
                    parts.append(f'    :amountUnit {amt_unit} ;')
                parts.append(f'    :amountValue {amt_value_str} ;')
                parts.append(f'    :hasNutrient {target} ;')
                label = n_block.get('name') or n_block.get('nutrientName') or None
                if label:
                    parts.append(f'    :hasNutrientLabel {safe_literal(label)} ;')
                fragment = '[ ' + '\n        '.join([p for p in parts if p]) + ' ]'
                amounts_fragments.append(fragment)
            if amounts_fragments:
                amounts_text = ',\n        '.join(amounts_fragments)
                props.append(f':hasNutrientAmount {amounts_text}')

            # other properties
            if food.get('ingredients'):
                props.append(f':ingredients {safe_literal(food.get("ingredients"))}')
            if food.get('marketCountry'):
                props.append(f':marketCountry {safe_literal(food.get("marketCountry"))}')
            if food.get('publicationDate'):
                props.append(f':publicationDate {safe_literal(food.get("publicationDate"))}')
            if food.get('servingSize') is not None:
                props.append(f':servingSize {food.get("servingSize")}')
            if food.get('servingSizeUnit'):
                props.append(f':servingSizeUnit {safe_literal(food.get("servingSizeUnit"))}')

            # write node
            if props:
                fh.write(f"{fnode} a :FoodItem ;\n")
                for p in props[:-1]:
                    fh.write(f"    {p} ;\n")
                # last property ends with dot
                fh.write(f"    {props[-1]} .\n\n")
            else:
                fh.write(f"{fnode} a :FoodItem .\n\n")

    return output_path

# -------------------------
# rdflib writer (in-memory) - fixed blank node creation + XSD.decimal usage
# -------------------------

def write_ttl_rdflib(output_path, mapping, foods_iterable, verbose=False, progress_interval=10000):
    """
    Build TTL using rdflib (in-memory). Use for small samples only.
    While materializing the foods_iterable into a list, prints progress every progress_interval items.
    """
    from rdflib import Graph, Namespace, Literal, RDF, RDFS, URIRef, BNode
    from rdflib.namespace import SKOS, XSD

    EX = Namespace('https://example.org/foodkg#')
    NUT = Namespace('https://example.org/nutrient/')
    VAEM = Namespace('http://www.linkedmodel.org/schema/vaem#')

    g = Graph()
    g.bind('', EX)
    g.bind('nut', NUT)
    g.bind('rdfs', RDFS)
    g.bind('skos', SKOS)
    g.bind('vaem', VAEM)
    g.bind('owl', URIRef('http://www.w3.org/2002/07/owl#'))

    # classes
    g.add((EX.FoodItem, RDF.type, URIRef('http://www.w3.org/2002/07/owl#Class')))
    g.add((EX.FoodItem, RDFS.label, Literal('Food Item', lang='en')))
    g.add((EX.Nutrient, RDF.type, URIRef('http://www.w3.org/2002/07/owl#Class')))
    g.add((EX.Nutrient, RDFS.label, Literal('Nutrient', lang='en')))

    # nutrients
    for fid, meta in mapping.items():
        local = meta.get('local_name')
        node = EX[local] if local else NUT[str(fid)]
        g.add((node, RDF.type, EX.Nutrient))
        short = meta.get('short_label')
        full = meta.get('full_label')
        if short:
            g.add((node, RDFS.label, Literal(short, lang='en')))
            g.add((node, SKOS.prefLabel, Literal(short)))
        if full and full != short:
            g.add((node, RDFS.label, Literal(full, lang='en')))
        if meta.get('acronym'):
            g.add((node, VAEM.acronym, Literal(meta.get('acronym'))))
        try:
            g.add((node, EX.fda_id, Literal(int(meta.get('fda_id')))))
        except Exception:
            g.add((node, EX.fda_id, Literal(str(meta.get('fda_id')))))

    # materialize foods_iterable while printing progress
    foods_list = []
    count = 0
    for food in foods_iterable:
        foods_list.append(food)
        count += 1
        if verbose and count % progress_interval == 0:
            print(f"[i] collected {count} foods into memory (rdflib mode)...")

    if verbose:
        print(f"[i] total foods collected for rdflib writer: {len(foods_list)} (building graph in memory)")

    # foods -> graph
    for food in foods_list:
        fdc = food.get('fdcId') or food.get('fdcID') or food.get('fdc_id') or food.get('fdc')
        if fdc is None:
            fdc_key = food.get('gtinUpc') or (food.get('description') or '')[:50]
            fdc_key = re.sub(r'[^0-9A-Za-z_]', '_', str(fdc_key))
            fnode = EX[fdc_key]
        else:
            fnode = EX[str(fdc)]

        g.add((fnode, RDF.type, EX.FoodItem))
        desc = food.get('description') or food.get('descriptionLong') or None
        if desc:
            g.add((fnode, RDFS.label, Literal(desc)))
        if food.get('brandOwner'):
            g.add((fnode, EX.brandOwner, Literal(food.get('brandOwner'))))
        if food.get('brandedFoodCategory'):
            g.add((fnode, EX.brandedFoodCategory, Literal(food.get('brandedFoodCategory'))))
        if food.get('dataSource'):
            g.add((fnode, EX.dataSource, Literal(food.get('dataSource'))))
        try:
            if fdc is not None:
                g.add((fnode, EX.fdcId, Literal(int(fdc))))
        except Exception:
            g.add((fnode, EX.fdcId, Literal(str(fdc))))
        if food.get('gtinUpc'):
            g.add((fnode, EX.gtinUpc, Literal(food.get('gtinUpc'))))

        nutrient_list = food.get('foodNutrients') or food.get('nutrients') or []
        if isinstance(nutrient_list, dict):
            nutrient_list = [nutrient_list]

        for fn in nutrient_list:
            if isinstance(fn, dict):
                n_block = fn.get('nutrient') or fn
            else:
                n_block = fn if isinstance(fn, dict) else None
            if not isinstance(n_block, dict):
                continue

            nid = n_block.get('id') or n_block.get('nutrientId') or n_block.get('nutrient_id')
            try:
                fidn = int(nid)
            except Exception:
                fidn = str(nid)

            amount_val = fn.get('amount') if isinstance(fn, dict) else None
            unit = n_block.get('unitName') or n_block.get('unit') or None

            bn = BNode()
            g.add((bn, RDF.type, EX.NutrientAmount))
            if unit:
                g.add((bn, EX.amountUnit, Literal(unit)))
            if amount_val is not None:
                amt_lex = format_amount_value(amount_val)
                try:
                    g.add((bn, EX.amountValue, Literal(amt_lex, datatype=XSD.decimal)))
                except Exception:
                    g.add((bn, EX.amountValue, Literal(amt_lex)))

            if isinstance(fidn, int) and fidn in mapping:
                target = EX[mapping[fidn]['local_name']]
            else:
                target = NUT[str(fidn)]
            g.add((bn, EX.hasNutrient, target))

            label = n_block.get('name') or n_block.get('nutrientName') or None
            if label:
                g.add((bn, EX.hasNutrientLabel, Literal(label)))

            g.add((fnode, EX.hasNutrientAmount, bn))

        if food.get('ingredients'):
            g.add((fnode, EX.ingredients, Literal(food.get('ingredients'))))
        if food.get('marketCountry'):
            g.add((fnode, EX.marketCountry, Literal(food.get('marketCountry'))))
        if food.get('publicationDate'):
            g.add((fnode, EX.publicationDate, Literal(food.get('publicationDate'))))
        if food.get('servingSize') is not None:
            try:
                g.add((fnode, EX.servingSize, Literal(float(food.get('servingSize')))))
            except Exception:
                g.add((fnode, EX.servingSize, Literal(str(food.get('servingSize')))))
        if food.get('servingSizeUnit'):
            g.add((fnode, EX.servingSizeUnit, Literal(food.get('servingSizeUnit'))))

    g.serialize(destination=output_path, format='turtle')
    return output_path

# -------------------------
# Main CLI
# -------------------------

def main():
    parser = argparse.ArgumentParser(description="Build TTL KG from nutrient mapping + (large) food JSON.")
    parser.add_argument('--mapping', '-m', required=True, help="Path to nutrient mapping JSON")
    parser.add_argument('--input', '-i', required=True, help="Path to food JSON (large okay)")
    parser.add_argument('--out', '-o', required=True, help="Output TTL path")
    parser.add_argument('--n', '-n', type=int, default=None, help="Number of foods to include (omit or 0 for all)")
    parser.add_argument('--prefix', default=None, help="Optional ijson prefix (e.g. BrandedFoods.item)")
    parser.add_argument('--use-rdflib', action='store_true', help="Force rdflib writer (holds graph in memory)")
    parser.add_argument('--verbose', action='store_true', help="Verbose output")
    args = parser.parse_args()

    # normalize n: treat 0 as 'all'
    if args.n == 0:
        args.n = None

    mapping = load_mapping(args.mapping)
    foods_iter = stream_foods(args.input, args.prefix, args.n, verbose=args.verbose)

    # Decide writer: prefer rdflib only if requested or available and small sample
    use_rdflib = False
    if args.use_rdflib:
        try:
            import rdflib  # noqa
            use_rdflib = True
        except Exception:
            use_rdflib = False
    else:
        try:
            import rdflib  # noqa
            # auto-use rdflib only when n is small / specified to avoid OOM;
            # if args.n is None we prefer plain streaming writer
            if args.n is not None and args.n <= 50000:
                use_rdflib = True
            else:
                use_rdflib = False
        except Exception:
            use_rdflib = False

    if use_rdflib and args.verbose:
        print("[i] rdflib available: using rdflib writer (note: this builds graph in memory)")

    if use_rdflib:
        # rdflib writer needs materialized list (progress printed while building)
        out = write_ttl_rdflib(args.out, mapping, foods_iter, verbose=args.verbose)
    else:
        out = write_ttl_plain(args.out, mapping, foods_iter, verbose=args.verbose)

    print(f"[+] TTL written to: {out}")

if __name__ == '__main__':
    main()
