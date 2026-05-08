#!/usr/bin/env python3
"""
prepare_labels.py

For each PDB in data/pdb/, extract Ca coordinates and compute:
  - Secondary structure labels (P-SEA via Biotite's annotate_sse)
  - Binary contact map  (Ca distance < 8 Å AND |i-j| >= 6)
  - Cleaned Ca coordinate tensor

Outputs per protein_id under data/labels/{protein_id}/:
  coords_clean.pt   float32 [N, 3]
  ss_labels.pt      int64   [N]      0=helix  1=strand  2=coil
  contact_labels.pt int64   [N, N]   binary

Usage
-----
    python prepare_labels.py [--pdb-dir data/pdb] [--out-dir data/labels]
                             [--contact-thresh 8.0] [--seq-sep 6]
                             [--resume]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import biotite.structure as struc
import biotite.structure.io.pdb as pdb_io

# ── Label mapping ──────────────────────────────────────────────────────────
SS_MAP = {"a": 0, "b": 1, "c": 2}   # helix / strand / coil


def load_ca(pdb_path: Path) -> np.ndarray | None:
    """
    Read a PDB file and return Ca coordinates as float32 array [N, 3].
    Returns None if the file has fewer than 2 Ca atoms.
    """
    try:
        f = pdb_io.PDBFile.read(str(pdb_path))
        atoms = f.get_structure(model=1)
    except Exception as e:
        print(f"  [read error] {pdb_path.name}: {e}", file=sys.stderr)
        return None

    ca = atoms[(atoms.atom_name == "CA") & struc.filter_amino_acids(atoms)]
    if len(ca) < 2:
        return None
    return ca.coord.astype(np.float32), ca


def compute_ss(ca_atoms) -> np.ndarray:
    """
    Run P-SEA secondary structure annotation on a Ca-only AtomArray.
    Returns int64 array [N] with 0=helix, 1=strand, 2=coil.
    """
    sse = struc.annotate_sse(ca_atoms)         # array of 'a', 'b', 'c'
    return np.array([SS_MAP.get(str(s), 2) for s in sse], dtype=np.int64)


def compute_contacts(coords: np.ndarray, thresh: float, seq_sep: int) -> np.ndarray:
    """
    Compute binary contact map from Ca coordinates.

    Contact(i,j) = 1  iff  dist(i,j) < thresh  AND  |i-j| >= seq_sep

    Returns int64 array [N, N].
    """
    n = len(coords)
    # Pairwise squared distances — efficient via broadcasting
    diff = coords[:, None, :] - coords[None, :, :]   # [N, N, 3]
    dist = np.sqrt((diff ** 2).sum(axis=-1))          # [N, N]

    # Sequence-separation mask
    idx = np.arange(n)
    sep = np.abs(idx[:, None] - idx[None, :])         # [N, N]

    contacts = ((dist < thresh) & (sep >= seq_sep)).astype(np.int64)
    return contacts


def process(pdb_path: Path, out_dir: Path,
            contact_thresh: float, seq_sep: int) -> bool:
    """
    Process one PDB file and write outputs to out_dir.
    Returns True on success.
    """
    result = load_ca(pdb_path)
    if result is None:
        print(f"  [skip] {pdb_path.stem}: no Ca atoms", file=sys.stderr)
        return False

    coords, ca_atoms = result
    n = len(coords)

    ss    = compute_ss(ca_atoms)
    ctmap = compute_contacts(coords, contact_thresh, seq_sep)

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(torch.from_numpy(coords),  out_dir / "coords_clean.pt")
    torch.save(torch.from_numpy(ss),      out_dir / "ss_labels.pt")
    torch.save(torch.from_numpy(ctmap),   out_dir / "contact_labels.pt")

    n_contacts = int(ctmap.sum())
    return True, n, ss, n_contacts


def main():
    parser = argparse.ArgumentParser(description="Prepare labels for Genie 2 PDB dataset")
    parser.add_argument("--pdb-dir",        type=Path, default=Path("data/pdb"))
    parser.add_argument("--out-dir",        type=Path, default=Path("data/labels"))
    parser.add_argument("--contact-thresh", type=float, default=8.0,
                        help="Ca distance threshold for contacts in Angstroms (default 8.0)")
    parser.add_argument("--seq-sep",        type=int,   default=6,
                        help="Minimum sequence separation for contacts (default 6)")
    parser.add_argument("--resume",         action="store_true",
                        help="Skip protein_ids that already have all three output files")
    args = parser.parse_args()

    pdb_files = sorted(args.pdb_dir.glob("*.pdb"))
    if not pdb_files:
        sys.exit(f"No PDB files found in {args.pdb_dir}")

    print(f"Found {len(pdb_files)} PDB files  →  {args.out_dir}/")
    print(f"Contact: dist < {args.contact_thresh} Å  |i-j| ≥ {args.seq_sep}\n")

    done = skipped = failed = 0
    ss_counts = {0: 0, 1: 0, 2: 0}

    for pdb_path in pdb_files:
        protein_id = pdb_path.stem
        out_dir    = args.out_dir / protein_id

        if args.resume:
            needed = ["coords_clean.pt", "ss_labels.pt", "contact_labels.pt"]
            if all((out_dir / f).exists() for f in needed):
                skipped += 1
                continue

        result = process(pdb_path, out_dir, args.contact_thresh, args.seq_sep)

        if result is False:
            failed += 1
            continue

        _, n, ss, n_contacts = result
        for label in ss:
            ss_counts[int(label)] += 1

        done += 1
        pct_h = (ss == 0).sum() / n
        pct_s = (ss == 1).sum() / n
        print(f"  {protein_id:<14} N={n:3d}  "
              f"helix={pct_h:.2f}  strand={pct_s:.2f}  "
              f"contacts={n_contacts}")

    # Summary
    total_res = sum(ss_counts.values())
    print(f"\n{'='*55}")
    print(f"Processed : {done}  skipped : {skipped}  failed : {failed}")
    if total_res:
        print(f"SS composition across all residues:")
        print(f"  helix  : {ss_counts[0]:6d}  ({ss_counts[0]/total_res:.1%})")
        print(f"  strand : {ss_counts[1]:6d}  ({ss_counts[1]/total_res:.1%})")
        print(f"  coil   : {ss_counts[2]:6d}  ({ss_counts[2]/total_res:.1%})")
    print(f"Output    : {args.out_dir}/")


if __name__ == "__main__":
    main()
