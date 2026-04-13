#!/usr/bin/env python3
"""
Stream a large food JSON and build a dynamic, deduplicated nutrient mapping.

Usage example:
  python nutrient_map.py --input /path/foods.json --n 100 \
    --out-map sample_map_100.json --out-ttl sample_map_100.ttl \
    --collisions collisions_100.csv --verbose

Requirements:
  pip install ijson
  (optional for TTL) pip install rdflib

Notes:
 - Detects common JSON wrappers automatically: {"BrandedFoods": [...]}, {"foods": [...]}, or a top-level array.
 - The local_name generation is dynamic (heuristic-driven) — no hard-coded canonical rules required.
"""

import argparse
import json
import re
from collections import OrderedDict, defaultdict
from decimal import Decimal, InvalidOperation

# ---------------------------
# Heuristic helpers (dynamic)
# ---------------------------

def normalize_token(s: str) -> str:
    """Normalize a short token: remove non-alphanum, collapse underscores, capitalize tokens."""
    if not s:
        return None
    # keep content but remove parentheses, collapse non-alnum -> underscore
    s = re.sub(r'\(([^)]+)\)', r'\1', s)
    s = re.sub(r'[^0-9A-Za-z]+', '_', s).strip('_')
    s = re.sub(r'_+', '_', s)
    parts = [p for p in s.split('_') if p]
    # capitalize alpha tokens but keep tokens like D2, B-6 preserved reasonably
    parts = [p.capitalize() if not re.match(r'^[A-Z0-9]+$', p) else p for p in parts]
    return '_'.join(parts) if parts else None

def base_from_short_label(short_label: str) -> str:
    """Create a base friendly name from the short_label (text before comma)."""
    if not short_label:
        return "Nutrient"
    first = short_label.split(',')[0].strip()
    return normalize_token(first) or "Nutrient"

def split_tokens(local_name: str):
    """Split a normalized local_name into list of tokens (no empties)."""
    if not local_name:
        return []
    return [t for t in re.split(r'[_\s]+', local_name) if t]

def combine_unique_tokens(base: str, qualifier: str):
    """
    Combine base and qualifier into a single local_name while removing repeated tokens.
    - keeps order: base tokens then qualifier tokens not already present.
    - deduplicates case-insensitively.
    - collapses immediate repeated sequences like D2_D3_D2_D3 -> D2_D3
    """
    base_tokens = split_tokens(base)
    qual_tokens = split_tokens(qualifier)
    seen = set()
    out = []
    # add base tokens first
    for t in base_tokens:
        key = t.lower()
        if key not in seen:
            out.append(t)
            seen.add(key)
    # add qualifier tokens only if they add something new
    for t in qual_tokens:
        key = t.lower()
        if key not in seen:
            out.append(t)
            seen.add(key)
    # If output ended up empty for some reason, fallback to base or qualifier
    if not out:
        out = base_tokens or qual_tokens or ['Nutrient']
    # collapse patterns like X_Y_X_Y -> X_Y (remove repeating tail if it repeats)
    # We'll do a conservative pass: if the first half repeats exactly the second half, keep one half.
    if len(out) % 2 == 0:
        half = len(out) // 2
        if out[:half] == out[half:]:
            out = out[:half]
    return '_'.join(out)

def extract_qualifier_from_full(full_label: str) -> str:
    """
    Attempt to extract a short qualifier from the full label.
    Heuristics:
      - if comma present, use the last part after comma
      - look for `(X)` parenthesis -> use inside
      - look for 'total <word>' or 'added' or 'as <word>' phrases
      - otherwise use last word of the string if it's short
    """
    if not full_label:
        return None
    s = full_label.strip()
    # prefer content in parentheses if it's short
    m = re.search(r'\(([^\)]+)\)', s)
    if m:
        cand = m.group(1).strip()
        if 1 <= len(cand) <= 8:
            return normalize_token(cand)

    parts = [p.strip() for p in s.split(',') if p.strip()]
    if len(parts) >= 2:
        last = parts[-1]
        # try patterns like "total saturated", "total trans"
        m2 = re.search(r'total\s+([a-zA-Z0-9\-]+)', last, flags=re.I)
        if m2:
            return normalize_token(m2.group(1))
        # try single token at end
        candidate = last.split()[-1]
        if 1 <= len(candidate) <= 12:
            return normalize_token(candidate)

    # try phrases inside whole string
    m3 = re.search(r'total\s+([a-zA-Z0-9\-]+)', s, flags=re.I)
    if m3:
        return normalize_token(m3.group(1))
    m4 = re.search(r'\badded\b', s, flags=re.I)
    if m4:
        return 'Added'
    # fallback to last word if reasonably short
    lastword = s.split()[-1]
    if 1 <= len(lastword) <= 12:
        return normalize_token(lastword)
    return None

def make_acronym_from_label(full_label: str) -> str:
    """
    Extract an acronym if present after comma or in parentheses - e.g. 'Sodium, Na' -> 'Na'.
    Very conservative: returns short token length <=6 with letters/digits.
    """
    if not full_label:
        return None
    # check comma parts
    parts = [p.strip() for p in full_label.split(',') if p.strip()]
    if len(parts) >= 2:
        last = parts[-1]
        m = re.match(r'^[A-Za-z0-9]{1,6}$', last)
        if m:
            return last
    # inside parentheses
    m = re.search(r'\(([^)]+)\)', full_label)
    if m:
        candidate = m.group(1).strip()
        if re.match(r'^[A-Za-z0-9]{1,6}$', candidate):
            return candidate
    return None

# ---------------------------
# Local name resolver (dynamic)
# ---------------------------

def resolve_unique_local_names(nutrient_entries: dict):
    """
    Improved unique local name resolver:
      - uses base_from_short_label and extract_qualifier_from_full (assumed available)
      - combines base & qualifier with de-duplication
      - resolves collisions by appending qualifiers, or ultimately fda_id
    Mutates nutrient_entries in place and returns collisions report.
    """
    candidate_map = defaultdict(list)
    id_to_candidate = {}
    collisions_report = []

    # initial candidate assignment
    for fid, ent in nutrient_entries.items():
        full = ent.get('full_label') or ''
        short = ent.get('short_label') or full or ''
        base = base_from_short_label(short)
        qualifier = extract_qualifier_from_full(full)
        # normalize both
        base_norm = normalize_token(base) or base or 'Nutrient'
        qual_norm = normalize_token(qualifier) if qualifier else None
        if qual_norm:
            candidate = combine_unique_tokens(base_norm, qual_norm)
        else:
            candidate = base_norm
        id_to_candidate[fid] = candidate
        candidate_map[candidate].append(fid)

    # disambiguate collisions deterministically
    final_local = {}
    for candidate, fids in candidate_map.items():
        if len(fids) == 1:
            final_local[fids[0]] = candidate
            continue

        # multiple IDs share candidate -> attempt per-id refinement
        used = set()
        for fid in fids:
            ent = nutrient_entries[fid]
            full = ent.get('full_label') or ''
            # try to get a richer qualifier: take two-word tail if available, else last token
            qualifier = extract_qualifier_from_full(full)
            qual_norm = normalize_token(qualifier) if qualifier else None

            # build a list of candidate attempts
            attempts = []
            if qual_norm:
                attempts.append(combine_unique_tokens(candidate, qual_norm))
                attempts.append(f"{candidate}_{qual_norm}")
            # try adding fda id suffix (guaranteed unique)
            attempts.append(f"{candidate}_{fid}")

            chosen = None
            for a in attempts:
                if a not in used:
                    chosen = a
                    break
            if chosen is None:
                # final fallback - numeric suffix
                i = 1
                while f"{candidate}_{i}" in used:
                    i += 1
                chosen = f"{candidate}_{i}"
            final_local[fid] = chosen
            used.add(chosen)

        collisions_report.append({
            "candidate": candidate,
            "fda_ids": fids,
            "resolved": {fid: final_local[fid] for fid in fids}
        })

    # write back and ensure every entry has a local_name
    for fid, ent in nutrient_entries.items():
        ln = final_local.get(fid) or id_to_candidate.get(fid)
        # final cleanup: remove duplicate adjacent tokens (e.g., Vitamin_B_6_B_6 -> Vitamin_B_6)
        if ln:
            tokens = split_tokens(ln)
            # remove consecutive duplicates (case-insensitive)
            cleaned = []
            last = None
            for t in tokens:
                if last is None or t.lower() != last.lower():
                    cleaned.append(t)
                last = t
            ln = '_'.join(cleaned)
        else:
            ln = f"Nutrient_{fid}"
        ent['local_name'] = ln

    return collisions_report

# ---------------------------
# JSON streaming & extraction
# ---------------------------

def detect_prefix(path):
    """Peeks at the beginning of the file to guess the JSON structure and return an ijson prefix."""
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
    # default
    return 'BrandedFoods.item'

def sample_and_extract(input_path, n, prefix_hint=None, verbose=False):
    """
    Stream first n food records and extract nutrients metadata.
    Returns (nutrients OrderedDict keyed by fda_id (int) -> entry dict, foods_seen int)
    """
    import ijson
    prefix = prefix_hint or detect_prefix(input_path)
    if verbose:
        print(f"[i] using ijson prefix: {prefix}")

    nutrients = OrderedDict()
    count_foods = 0

    with open(input_path, 'rb') as f:
        try:
            for food in ijson.items(f, prefix):
                if not isinstance(food, dict):
                    # skip non-dict streamed items
                    continue
                count_foods += 1

                # lightweight progress logging
                if verbose and count_foods % 10000 == 0:
                    print(f"[i] processed {count_foods} foods...")

                nutrient_list = food.get('foodNutrients') or food.get('nutrients') or []
                if isinstance(nutrient_list, dict):
                    nutrient_list = [nutrient_list]
                if not isinstance(nutrient_list, list):
                    continue
                for fn in nutrient_list:
                    # expect nested nutrient object under 'nutrient' or direct fields
                    n_block = None
                    if isinstance(fn, dict):
                        n_block = fn.get('nutrient') or fn
                    else:
                        n_block = fn
                    if not isinstance(n_block, dict):
                        continue
                    nid = n_block.get('id') or n_block.get('nutrientId') or n_block.get('nutrient_id')
                    if nid is None:
                        continue
                    try:
                        fid = int(nid)
                    except Exception:
                        fid = str(nid)
                    name = n_block.get('name') or n_block.get('nutrientName') or ''
                    number = n_block.get('number')
                    unit = n_block.get('unitName') or n_block.get('unit')
                    short_label = (name.split(',')[0].strip() if name else name)

                    # create or update entry
                    if fid not in nutrients:
                        nutrients[fid] = {
                            "fda_id": fid,
                            "number": number,
                            "unit": unit,
                            "short_label": short_label,
                            "full_label": name,
                            "local_name": None,
                            "acronym": make_acronym_from_label(name)
                        }
                    else:
                        # fill blanks
                        ent = nutrients[fid]
                        if not ent.get('full_label') and name:
                            ent['full_label'] = name
                        if not ent.get('unit') and unit:
                            ent['unit'] = unit
                        if not ent.get('acronym'):
                            ent['acronym'] = make_acronym_from_label(name)

                # Only stop early when a positive integer limit was provided.
                if n is not None and isinstance(n, int) and n > 0 and count_foods >= n:
                    break
        except ijson.common.IncompleteJSONError:
            if verbose:
                print("[!] Incomplete JSON encountered — returning what was extracted so far.")
    return nutrients, count_foods

# ---------------------------
# Output writers
# ---------------------------

def write_mapping_json(nutrients: dict, out_path: str):
    out = {str(k): v for k, v in nutrients.items()}
    with open(out_path, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    return out_path

def write_collisions_csv(collisions, out_path):
    # write simple CSV with candidate, fda_ids (pipe-separated), resolved JSON
    import csv
    with open(out_path, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.writer(fh)
        writer.writerow(['candidate', 'fda_ids', 'resolved_map'])
        for c in collisions:
            writer.writerow([c['candidate'], '|'.join(map(str, c['fda_ids'])), json.dumps(c['resolved'])])
    return out_path

def write_ttl(nutrients: dict, ttl_path: str):
    """
    Write TTL. Tries to use rdflib; if not installed, writes a plain text TTL.
    Each nutrient node will be named by its 'local_name' (safe).
    """
    try:
        from rdflib import Graph, Namespace, Literal, RDF, RDFS, URIRef
        from rdflib.namespace import SKOS
    except Exception:
        # fallback
        with open(ttl_path, 'w', encoding='utf-8') as fh:
            fh.write('@prefix : <https://example.org/foodkg#> .\n')
            fh.write('@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n')
            fh.write('@prefix skos: <http://www.w3.org/2004/02/skos/core#> .\n')
            fh.write('@prefix vaem: <http://www.linkedmodel.org/schema/vaem#> .\n\n')
            fh.write(':FoodItem a <http://www.w3.org/2002/07/owl#Class> ; rdfs:label "Food Item"@en .\n\n')
            fh.write(':Nutrient a <http://www.w3.org/2002/07/owl#Class> ; rdfs:label "Nutrient"@en .\n\n')
            for fid, ent in nutrients.items():
                local = ent.get('local_name') or f"Nutrient_{fid}"
                short = ent.get('short_label')
                full = ent.get('full_label')
                fh.write(f":{local} a :Nutrient ;\n")
                if short:
                    fh.write(f'  rdfs:label "{short}"@en ;\n  skos:prefLabel "{short}" ;\n')
                if full and full != short:
                    fh.write(f'  rdfs:label "{full}"@en ;\n')
                fh.write(f'  :fda_id {ent.get("fda_id")} ;\n')
                if ent.get('acronym'):
                    fh.write(f'  vaem:acronym "{ent.get("acronym")}" ;\n')
                fh.write('.\n\n')
        return ttl_path

    # rdflib path
    EX = Namespace('https://example.org/foodkg#')
    VAEM = Namespace('http://www.linkedmodel.org/schema/vaem#')
    g = Graph()
    g.bind('', EX)
    g.bind('rdfs', RDFS)
    g.bind('skos', SKOS)
    g.bind('vaem', VAEM)

    # classes
    g.add((EX.FoodItem, RDF.type, URIRef('http://www.w3.org/2002/07/owl#Class')))
    g.add((EX.FoodItem, RDFS.label, Literal('Food Item', lang='en')))
    g.add((EX.Nutrient, RDF.type, URIRef('http://www.w3.org/2002/07/owl#Class')))
    g.add((EX.Nutrient, RDFS.label, Literal('Nutrient', lang='en')))

    for fid, ent in nutrients.items():
        local = ent.get('local_name') or f"Nutrient_{fid}"
        node = EX[local]
        g.add((node, RDF.type, EX.Nutrient))
        short = ent.get('short_label')
        full = ent.get('full_label')
        if short:
            g.add((node, RDFS.label, Literal(short, lang='en')))
            g.add((node, SKOS.prefLabel, Literal(short)))
        if full and full != short:
            g.add((node, RDFS.label, Literal(full, lang='en')))
        # add fda_id as literal
        try:
            g.add((node, EX.fda_id, Literal(int(ent.get('fda_id')))))
        except Exception:
            g.add((node, EX.fda_id, Literal(str(ent.get('fda_id')))))
        if ent.get('acronym'):
            g.add((node, VAEM.acronym, Literal(ent.get('acronym'))))
    g.serialize(destination=ttl_path, format='turtle')
    return ttl_path

# ---------------------------
# Main CLI
# ---------------------------

def main():
    parser = argparse.ArgumentParser(description="Sample the first N food items and build a dynamic nutrient mapping.")
    parser.add_argument('--input', '-i', required=True, help="Path to the large JSON file")
    parser.add_argument('--n', '-n', type=int, default=None,
                        help="Number of food records to sample (default: all records when omitted)")
    parser.add_argument('--out-map', default='nutrient_map.json', help="Output nutrient mapping JSON path")
    parser.add_argument('--out-ttl', default=None, help="Optional TTL output path")
    parser.add_argument('--collisions', default=None, help="Optional CSV path to write collisions report")
    parser.add_argument('--prefix', default=None, help="Optional ijson prefix (e.g. BrandedFoods.item)")
    parser.add_argument('--verbose', action='store_true', help="Verbose output")
    args = parser.parse_args()

    # Normalize --n: None means 'process all'; allow --n 0 as shorthand for all as well.
    if args.n == 0:
        args.n = None

    nutrients, foods_seen = sample_and_extract(args.input, args.n, prefix_hint=args.prefix, verbose=args.verbose)
    if args.verbose:
        print(f"[i] sampled {foods_seen} foods; found {len(nutrients)} unique nutrient IDs")

    # Resolve local names dynamically (guarantee uniqueness)
    collisions = resolve_unique_local_names(nutrients)
    if args.verbose:
        print(f"[i] resolved local names for {len(nutrients)} nutrients; collisions groups: {len(collisions)}")

    # write mapping json
    map_path = write_mapping_json(nutrients, args.out_map)
    print(f"[+] mapping JSON written: {map_path}")

    # optional collisions CSV
    if args.collisions:
        csv_path = write_collisions_csv(collisions, args.collisions)
        print(f"[+] collisions CSV written: {csv_path}")

    # optional TTL
    if args.out_ttl:
        ttl_path = write_ttl(nutrients, args.out_ttl)
        print(f"[+] TTL written: {ttl_path}")

if __name__ == '__main__':
    main()
