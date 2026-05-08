#!/usr/bin/env python3
"""
download_data.py

Download ~500 diverse, high-resolution single-chain protein structures
(50–100 observed residues) from RCSB PDB.

Criteria
--------
- Polypeptide(L) only — no DNA/RNA
- Resolution < 3.0 Å (X-ray or cryo-EM)
- Observed ATOM residue count 50–100
- Diversity enforced by secondary-structure composition:
    all-alpha  : >40% helix
    all-beta   : >40% strand
    alpha-beta : everything else

Outputs
-------
- data/pdb/<pdb_id>_<chain>.pdb   ATOM-only cleaned PDB
- data/ca/<pdb_id>_<chain>.npy    Ca coordinates, shape [N, 3] float32
- data/manifest.csv               metadata table

Usage
-----
    python download_data.py [--target 500] [--resume]
"""

import os
import csv
import sys
import time
import argparse
import requests
import numpy as np
from pathlib import Path
from collections import defaultdict

# ─── Configuration ────────────────────────────────────────────────────────────
PDB_DIR       = Path("data/pdb")
CA_DIR        = Path("data/ca")
MANIFEST_PATH = Path("data/manifest.csv")

DEFAULT_TARGET = 500
MIN_OBS        = 50
MAX_OBS        = 100
MAX_RES        = 3.0
RATE_S         = 0.4   # seconds between requests (stay well under RCSB rate limit)
GQL_BATCH      = 50    # entries per GraphQL call

HELIX_THRESH   = 0.40
SHEET_THRESH   = 0.40

MANIFEST_COLS  = [
    "protein_id", "pdb_id", "chain_id",
    "length", "resolution", "source_method",
    "ss_class", "pct_helix", "pct_sheet",
]

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
DATA_URL   = "https://data.rcsb.org/graphql"
PDB_URL    = "https://files.rcsb.org/download/{}.pdb"

SS_CLASSES = ("all-alpha", "all-beta", "alpha-beta")


# ─── RCSB Search ─────────────────────────────────────────────────────────────

def search_entities(offset: int, rows: int = 200) -> dict:
    """
    Query RCSB Search API at polymer_entity level.
    Returns raw JSON response.
    """
    payload = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "entity_poly.rcsb_entity_polymer_type",
                        "operator": "exact_match",
                        "value": "Protein",
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "entity_poly.rcsb_sample_sequence_length",
                        "operator": "range",
                        "value": {
                            "from": MIN_OBS, "to": MAX_OBS,
                            "include_lower": True, "include_upper": True,
                        },
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "less_or_equal",
                        "value": MAX_RES,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.polymer_entity_count_DNA",
                        "operator": "equals",
                        "value": 0,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.polymer_entity_count_RNA",
                        "operator": "equals",
                        "value": 0,
                    },
                },
            ],
        },
        "return_type": "polymer_entity",
        "request_options": {
            "paginate": {"start": offset, "rows": rows},
            "results_content_type": ["experimental"],
            "sort": [{"sort_by": "score", "direction": "desc"}],
        },
    }
    resp = requests.post(
        SEARCH_URL,
        json=payload,
        headers={"Content-Type": "application/json"},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


# ─── RCSB Metadata ───────────────────────────────────────────────────────────

GQL_QUERY = """
query($entry_ids: [String!]!) {
  entries(entry_ids: $entry_ids) {
    rcsb_id
    rcsb_entry_info {
      resolution_combined
      experimental_method
      polymer_entity_count
    }
    polymer_entities {
      rcsb_id
      entity_poly {
        rcsb_sample_sequence_length
        rcsb_entity_polymer_type
      }
      rcsb_polymer_entity_container_identifiers {
        auth_asym_ids
      }
    }
  }
}
"""


def fetch_metadata(entity_ids: list[str]) -> dict:
    """
    Batch-fetch metadata for a list of entity IDs ("XXXX_N").
    Returns dict: entity_id -> {chain_id, resolution, source_method,
                                seq_length, n_polymer_entities}
    """
    # Deduplicate PDB IDs while preserving entity membership
    pdb_to_entities: dict[str, list[str]] = defaultdict(list)
    for eid in entity_ids:
        pdb_id = eid.split("_")[0].upper()
        pdb_to_entities[pdb_id].append(eid)

    result = {}

    for i in range(0, len(pdb_to_entities), GQL_BATCH):
        batch_pdbs = list(pdb_to_entities.keys())[i : i + GQL_BATCH]
        try:
            resp = requests.post(
                DATA_URL,
                json={"query": GQL_QUERY, "variables": {"entry_ids": batch_pdbs}},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json().get("data", {}) or {}
        except Exception as e:
            print(f"    [metadata error] {e}")
            time.sleep(RATE_S * 4)
            continue

        for entry in data.get("entries", []) or []:
            entry_id = entry["rcsb_id"]
            info = entry.get("rcsb_entry_info") or {}
            resolution_raw = info.get("resolution_combined")
            resolution = (resolution_raw[0] if isinstance(resolution_raw, list) else resolution_raw)
            n_poly = info.get("polymer_entity_count", 99)
            exp = (info.get("experimental_method") or "").upper()
            if "X-RAY" in exp:
                source = "X-ray"
            elif "ELECTRON MICROSCOPY" in exp or "CRYO" in exp:
                source = "cryo-EM"
            else:
                source = exp or "unknown"

            for entity in entry.get("polymer_entities", []) or []:
                eid = entity["rcsb_id"]  # e.g. "1ABC_1"
                if eid not in pdb_to_entities.get(entry_id, []):
                    continue
                poly = entity.get("entity_poly") or {}
                seq_len = poly.get("rcsb_sample_sequence_length")
                ids = entity.get("rcsb_polymer_entity_container_identifiers") or {}
                auth_chains = ids.get("auth_asym_ids") or []
                chain_id = auth_chains[0] if auth_chains else None

                result[eid] = {
                    "chain_id": chain_id,
                    "resolution": resolution,
                    "source_method": source,
                    "seq_length": seq_len,
                    "n_polymer_entities": n_poly,
                    "n_chains_in_entity": len(auth_chains),
                }

        time.sleep(RATE_S)

    return result


# ─── PDB Download & Parsing ──────────────────────────────────────────────────

def download_pdb(pdb_id: str) -> str | None:
    try:
        resp = requests.get(PDB_URL.format(pdb_id.upper()), timeout=30)
        if resp.status_code == 200:
            return resp.text
    except requests.RequestException:
        pass
    return None


def parse_chain(pdb_text: str, chain_id: str):
    """
    Extract ATOM records for chain_id.

    Returns
    -------
    atom_lines : list[str]
    n_observed : int          unique residues with ATOM coords
    n_helix    : int          observed residues classified as helix
    n_sheet    : int          observed residues classified as sheet
    """
    atom_lines: list[str] = []
    obs_seqnums: dict[int, str] = {}  # seqnum -> icode

    helix_seqnums: set[int] = set()
    sheet_seqnums: set[int] = set()

    for raw in pdb_text.splitlines():
        line = raw.ljust(80)
        rec  = line[:6].strip()

        if rec == "HELIX":
            if len(line) > 37 and line[19] == chain_id:
                try:
                    helix_seqnums.update(range(int(line[21:25]), int(line[33:37]) + 1))
                except ValueError:
                    pass

        elif rec == "SHEET":
            if len(line) > 37 and line[21] == chain_id:
                try:
                    sheet_seqnums.update(range(int(line[22:26]), int(line[33:37]) + 1))
                except ValueError:
                    pass

        elif rec == "ATOM":
            if len(line) > 21 and line[21] == chain_id:
                atom_lines.append(raw)
                try:
                    obs_seqnums[int(line[22:26])] = line[26].strip()
                except ValueError:
                    pass

    obs_set  = set(obs_seqnums.keys())
    n_helix  = len(obs_set & helix_seqnums)
    n_sheet  = len(obs_set & sheet_seqnums)

    return atom_lines, len(obs_set), n_helix, n_sheet


def classify_ss(n_obs: int, n_helix: int, n_sheet: int) -> tuple[str, float, float]:
    if n_obs == 0:
        return "unknown", 0.0, 0.0
    pct_h = n_helix / n_obs
    pct_s = n_sheet / n_obs
    if pct_h > HELIX_THRESH:
        cls = "all-alpha"
    elif pct_s > SHEET_THRESH:
        cls = "all-beta"
    else:
        cls = "alpha-beta"
    return cls, pct_h, pct_s


def extract_ca(atom_lines: list[str]) -> np.ndarray:
    coords: list[list[float]] = []
    seen: set[tuple] = set()
    for raw in atom_lines:
        line = raw.ljust(80)
        if line[12:16].strip() != "CA":
            continue
        try:
            key = (int(line[22:26]), line[26])
            if key in seen:
                continue
            seen.add(key)
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
        except (ValueError, IndexError):
            pass
    return np.array(coords, dtype=np.float32)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Download diverse PDB structures for Genie 2")
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET,
                        help="Number of structures to collect (default 500)")
    parser.add_argument("--resume", action="store_true",
                        help="Skip already-downloaded structures and append to manifest")
    args = parser.parse_args()

    PDB_DIR.mkdir(parents=True, exist_ok=True)
    CA_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    # ── Resume / initialise manifest ─────────────────────────────────────────
    existing_ids: set[str] = set()
    class_counts: dict[str, int] = defaultdict(int)

    manifest_mode = "a" if (args.resume and MANIFEST_PATH.exists()) else "w"
    if manifest_mode == "a":
        with open(MANIFEST_PATH, newline="") as f:
            for row in csv.DictReader(f):
                existing_ids.add(row["protein_id"])
                class_counts[row.get("ss_class", "unknown")] += 1
        print(f"Resuming: {len(existing_ids)} already downloaded "
              f"(α={class_counts['all-alpha']} β={class_counts['all-beta']} "
              f"αβ={class_counts['alpha-beta']})")

    manifest_fh = open(MANIFEST_PATH, manifest_mode, newline="")
    writer = csv.DictWriter(manifest_fh, fieldnames=MANIFEST_COLS)
    if manifest_mode == "w":
        writer.writeheader()

    # ── Search & download loop ────────────────────────────────────────────────
    target     = args.target
    per_class  = target // len(SS_CLASSES)  # ~167 each
    overflow   = target % len(SS_CLASSES)   # remainder goes to alpha-beta
    downloaded = len(existing_ids)
    offset     = 0
    SEARCH_ROWS = 200
    total_hits  = None

    def bucket_full(cls: str) -> bool:
        cap = per_class + (overflow if cls == "alpha-beta" else 0)
        return class_counts[cls] >= cap

    try:
        while downloaded < target:
            if total_hits is not None and offset >= total_hits:
                print(f"\nExhausted all {total_hits} search results.")
                break

            print(f"\n[{downloaded}/{target}] Querying RCSB (offset={offset})...")
            try:
                search_resp = search_entities(offset, SEARCH_ROWS)
                time.sleep(RATE_S)
            except requests.HTTPError as e:
                print(f"  Search HTTP error: {e}")
                break

            total_hits = search_resp.get("total_count", 0)
            hits       = search_resp.get("result_set", [])
            if not hits:
                print("  Empty result set — done.")
                break

            entity_ids = [h["identifier"] for h in hits]

            # Fetch metadata in GQL_BATCH-sized sub-batches
            meta = fetch_metadata(entity_ids)

            for eid in entity_ids:
                if downloaded >= target:
                    break

                info     = meta.get(eid)
                if not info:
                    continue

                chain_id = info["chain_id"]
                pdb_id   = eid.split("_")[0].lower()

                if not chain_id:
                    continue

                protein_id = f"{pdb_id}_{chain_id}"
                if protein_id in existing_ids:
                    continue

                resolution = info["resolution"]
                if resolution is None or resolution > MAX_RES:
                    continue

                # ── Download ──────────────────────────────────────────────
                pdb_text = download_pdb(pdb_id)
                time.sleep(RATE_S)
                if not pdb_text:
                    print(f"  {protein_id}: download failed")
                    continue

                # ── Parse & validate ──────────────────────────────────────
                atom_lines, n_obs, n_helix, n_sheet = parse_chain(pdb_text, chain_id)

                if n_obs < MIN_OBS or n_obs > MAX_OBS:
                    print(f"  {protein_id}: {n_obs} observed residues — skip")
                    continue

                if not atom_lines:
                    continue

                # ── Classify secondary structure ──────────────────────────
                ss_class, pct_h, pct_s = classify_ss(n_obs, n_helix, n_sheet)

                if ss_class in SS_CLASSES and bucket_full(ss_class):
                    print(f"  {protein_id}: {ss_class} bucket full — skip")
                    continue

                # ── Ca coordinates ────────────────────────────────────────
                ca = extract_ca(atom_lines)
                if len(ca) == 0:
                    print(f"  {protein_id}: no Ca atoms — skip")
                    continue

                # ── Save files ────────────────────────────────────────────
                pdb_out = PDB_DIR / f"{protein_id}.pdb"
                with open(pdb_out, "w") as f:
                    f.write("\n".join(atom_lines))
                    f.write("\nTER\nEND\n")

                np.save(CA_DIR / f"{protein_id}.npy", ca)

                # ── Manifest row ──────────────────────────────────────────
                writer.writerow({
                    "protein_id":    protein_id,
                    "pdb_id":        pdb_id,
                    "chain_id":      chain_id,
                    "length":        n_obs,
                    "resolution":    f"{resolution:.2f}",
                    "source_method": info["source_method"],
                    "ss_class":      ss_class,
                    "pct_helix":     f"{pct_h:.3f}",
                    "pct_sheet":     f"{pct_s:.3f}",
                })
                manifest_fh.flush()

                existing_ids.add(protein_id)
                class_counts[ss_class] += 1
                downloaded += 1

                print(
                    f"  + {protein_id:<12} | {n_obs:3d} res | "
                    f"{resolution:.2f} Å | {info['source_method']:<8} | {ss_class}"
                    f"  [α={class_counts['all-alpha']} "
                    f"β={class_counts['all-beta']} "
                    f"αβ={class_counts['alpha-beta']}]"
                )

            offset += SEARCH_ROWS

    finally:
        manifest_fh.close()

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Collected: {downloaded}/{target} structures")
    for cls in SS_CLASSES + ("unknown",):
        if class_counts[cls]:
            print(f"  {cls:<12}: {class_counts[cls]}")
    print(f"PDB files : {PDB_DIR}/")
    print(f"Ca caches : {CA_DIR}/")
    print(f"Manifest  : {MANIFEST_PATH}")

    if downloaded < target:
        sys.exit(f"\nWARNING: only {downloaded} structures collected "
                 f"(target was {target}). Re-run with --resume to try again.")


if __name__ == "__main__":
    main()
