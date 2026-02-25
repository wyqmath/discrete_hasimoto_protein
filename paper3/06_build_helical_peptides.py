"""
06_build_helical_peptides.py — Build extended helical peptide dataset
=====================================================================
Input:
  - 3.0/data/dataset_index.csv          (1986 chains from Step 1)
  - 3.0/data/geometry/*.npz             (geometry data from Step 1)
  - 3.0/data/dssp/*.npy                 (DSSP data from Step 1)
  - 2.0/supplementary_table_s1.csv      (Paper 2's 50 helical chains)
  - 2.0/helical_dataset/*.pdb           (Paper 2's PDB files)

Output:
  - 3.0/data/helical_peptides_index.csv
    Columns: pdb_id, chain_id, chain_tag, length, helix_fraction,
             helix_source, is_in_paper2_50, source, geometry_file, dssp_file
  - 3.0/figures/helical_peptides_overview.png

Strategy:
  1. From Step 1 (CullPDB, DSSP-based): helix_fraction >= 0.70  (~204 chains)
  2. From Paper 2 original 50: include all, mark overlap with Step 1
  3. For Paper 2 chains not in Step 1: compute geometry + DSSP using
     PDB files from 2.0/helical_dataset/
  4. Merge, deduplicate, output index

Screening relaxation vs Paper 2 original:
  - Length: 20-50 -> no upper limit (CullPDB has 40-300)
  - Helix fraction: >85% (PDB HELIX) -> >=70% (DSSP-based)
  - Method: X-ray only -> includes all in CullPDB (X-ray by construction)
  - Paper 2 originals kept regardless of DSSP helix fraction
"""

import os
import csv
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── paths ──
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
GEO_DIR = os.path.join(DATA, "geometry")
DSSP_DIR = os.path.join(DATA, "dssp")
PDB_DIR_STEP1 = os.path.join(DATA, "pdb_files")
FIG_DIR = os.path.join(BASE, "figures")
os.makedirs(GEO_DIR, exist_ok=True)
os.makedirs(DSSP_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

DATASET_INDEX = os.path.join(DATA, "dataset_index.csv")
PAPER2_TABLE = os.path.join(BASE, "..", "2.0", "supplementary_table_s1.csv")
PAPER2_PDB_DIR = os.path.join(BASE, "..", "2.0", "helical_dataset")

OUT_CSV = os.path.join(DATA, "helical_peptides_index.csv")
OUT_FIG = os.path.join(FIG_DIR, "helical_peptides_overview.png")

MIN_HELIX_FRAC = 0.70  # relaxed from Paper 2's 0.85
MKDSSP_BIN = "mkdssp"
MIN_CA_ATOMS = 7

# ============================================================
# Self-contained geometry functions (copied from 03_compute_geometry.py)
# ============================================================

def parse_pdb(path, chain):
    """Parse PDB file, extract Cα coords for given chain (first MODEL only)."""
    coords = []
    seen_resids = set()
    for ln in open(path):
        if ln.startswith("MODEL") and coords:
            break
        if ln.startswith("ENDMDL") and coords:
            break
        if not ln.startswith("ATOM"):
            continue
        atom_name = ln[12:16].strip()
        if atom_name != "CA":
            continue
        ch = ln[21]
        if ch != chain:
            continue
        altloc = ln[16]
        if altloc not in (' ', '', 'A'):
            continue
        resid = ln[22:27]
        if resid in seen_resids:
            continue
        seen_resids.add(resid)
        try:
            x, y, z = float(ln[30:38]), float(ln[38:46]), float(ln[46:54])
        except ValueError:
            continue
        coords.append([x, y, z])
    return np.array(coords) if coords else None


def compute_geometry(coords):
    """Compute κ, τ, bond_lengths from Cα coordinates."""
    dr = np.diff(coords, axis=0)
    bl = np.linalg.norm(dr, axis=1)
    t = dr / bl[:, None]

    cos_k = np.clip(np.sum(t[:-1] * t[1:], axis=1), -1, 1)
    kappa = np.arccos(cos_k)

    b = np.cross(t[:-1], t[1:])
    bn = np.linalg.norm(b, axis=1, keepdims=True)
    bh = b / np.where(bn < 1e-10, 1e-10, bn)

    ct = np.clip(np.sum(bh[:-1] * bh[1:], axis=1), -1, 1)
    st = np.sum(np.cross(bh[:-1], bh[1:]) * t[1:-1], axis=1)
    tau = np.arctan2(st, ct)

    return kappa, tau, bl


def compute_veff_and_E(kappa, tau, bl):
    """Compute V_re, V_im, E from κ, τ, bond_lengths."""
    beta_plus = 1.0 / bl[1:]
    beta_minus = 1.0 / bl[:-1]

    L = min(len(kappa) - 2, len(tau) - 1)
    if L <= 0:
        return np.array([]), np.array([]), np.array([]), 0.0

    idx = np.arange(1, L + 1)
    r_plus = kappa[idx + 1] / np.where(kappa[idx] < 1e-15, 1e-15, kappa[idx])
    r_minus = kappa[idx - 1] / np.where(kappa[idx] < 1e-15, 1e-15, kappa[idx])

    bp, bm = beta_plus[idx], beta_minus[idx]
    tau_fwd, tau_cur = tau[idx], tau[idx - 1]

    V_re = bp * r_plus * np.cos(tau_fwd) + bm * r_minus * np.cos(tau_cur) - (bp + bm)
    V_im = bp * r_plus * np.sin(tau_fwd) - bm * r_minus * np.sin(tau_cur)

    beta_avg = 0.5 * (np.mean(beta_plus) + np.mean(beta_minus))
    E = np.abs(np.cos(tau[:L]) - (1.0 + V_re / (2.0 * beta_avg)))

    return V_re, V_im, E, beta_avg


# ============================================================
# Self-contained DSSP functions (copied from 04_compute_dssp.py)
# ============================================================

SS_MAP = {
    'H': 'H', 'G': 'H', 'I': 'H',
    'E': 'E', 'B': 'E',
    'T': 'C', 'S': 'C', ' ': 'C', '': 'C',
}


def run_dssp(pdb_path):
    """Run mkdssp, return raw output text or None."""
    try:
        result = subprocess.run(
            [MKDSSP_BIN, "--output-format", "dssp", pdb_path],
            capture_output=True, text=True, timeout=60
        )
        return result.stdout if result.stdout else None
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return None


def parse_dssp_output(dssp_text, chain_id):
    """Parse classic DSSP format, return list of (resseq, aa, ss_3class)."""
    lines = dssp_text.split('\n')
    data_start = None
    for i, ln in enumerate(lines):
        if ln.strip().startswith('#  RESIDUE AA'):
            data_start = i + 1
            break
    if data_start is None:
        return []

    residues = []
    for ln in lines[data_start:]:
        if len(ln) < 17:
            continue
        aa = ln[13] if len(ln) > 13 else ''
        if aa == '!':
            continue
        ch = ln[11]
        if ch != chain_id:
            continue
        resseq_str = ln[5:11].strip()
        ss_raw = ln[16] if len(ln) > 16 else ' '
        ss_3 = SS_MAP.get(ss_raw, 'C')
        residues.append((resseq_str, aa, ss_3))
    return residues


def compute_dssp_for_chain(pdb_path, chain_id, n_ca):
    """Compute DSSP for a chain, return ss array of length n_ca or None."""
    dssp_text = run_dssp(pdb_path)
    if dssp_text is None:
        return None

    residues = parse_dssp_output(dssp_text, chain_id)
    if not residues:
        return None

    ss = np.array([r[2] for r in residues], dtype='U1')

    # Handle length mismatch (truncate or pad)
    if len(ss) > n_ca:
        ss = ss[:n_ca]
    elif len(ss) < n_ca:
        diff = n_ca - len(ss)
        if diff <= 3:
            ss = np.concatenate([ss, np.array(['C'] * diff, dtype='U1')])
        else:
            return None  # too large a mismatch

    return ss


# ============================================================
# Process a Paper 2 chain: compute geometry + DSSP
# ============================================================

def process_paper2_chain(pdb_id, chain_id):
    """Process a Paper 2 chain not in Step 1. Returns (success, info_dict)."""
    tag = f"{pdb_id}_{chain_id}"
    geo_path = os.path.join(GEO_DIR, f"{tag}.npz")
    dssp_path = os.path.join(DSSP_DIR, f"{tag}.npy")

    # Find PDB file
    pdb_path = os.path.join(PAPER2_PDB_DIR, f"{pdb_id}.pdb")
    if not os.path.exists(pdb_path):
        # Also check Step 1 PDB dir
        pdb_path = os.path.join(PDB_DIR_STEP1, f"{pdb_id}.pdb")
        if not os.path.exists(pdb_path):
            return False, f"no_pdb_file"

    # 1. Geometry (skip if already exists)
    if os.path.exists(geo_path):
        data = np.load(geo_path)
        n_ca = len(data['ca_coords'])
    else:
        coords = parse_pdb(pdb_path, chain_id)
        if coords is None or len(coords) < MIN_CA_ATOMS:
            return False, f"parse_failed (coords={'None' if coords is None else len(coords)})"

        bl_check = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        if np.any(bl_check < 1.0) or np.any(bl_check > 10.0):
            return False, f"abnormal_bond_length"

        kappa, tau, bl = compute_geometry(coords)
        if np.any(kappa < 1e-15):
            return False, "zero_curvature"

        V_re, V_im, E, beta_avg = compute_veff_and_E(kappa, tau, bl)
        if len(V_re) == 0:
            return False, "too_short_for_veff"

        np.savez_compressed(geo_path,
                            ca_coords=coords, kappa=kappa, tau=tau,
                            bond_lengths=bl, V_re=V_re, V_im=V_im,
                            E=E, beta_avg=np.array([beta_avg]))
        n_ca = len(coords)

    # 2. DSSP (skip if already exists)
    if os.path.exists(dssp_path):
        ss = np.load(dssp_path)
    else:
        ss = compute_dssp_for_chain(pdb_path, chain_id, n_ca)
        if ss is None:
            return False, "dssp_failed"
        np.save(dssp_path, ss)

    return True, {"n_ca": n_ca, "ss": ss}


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 70)
    print("Step 2.2: Build extended helical peptide dataset")
    print("=" * 70)

    # ── Part 1: Load Step 1 dataset, filter high-helix chains ──
    print("\n[1] Loading Step 1 dataset and filtering helix_fraction >= %.2f ..." % MIN_HELIX_FRAC)
    step1_all = []
    with open(DATASET_INDEX) as f:
        for row in csv.DictReader(f):
            step1_all.append(row)

    step1_helical = [r for r in step1_all if float(r['helix_fraction']) >= MIN_HELIX_FRAC]
    step1_tags = {f"{r['pdb_id']}_{r['chain_id']}" for r in step1_all}

    print(f"  Step 1 total: {len(step1_all)} chains")
    print(f"  Helix >= {MIN_HELIX_FRAC}: {len(step1_helical)} chains")

    # ── Part 2: Load Paper 2's 50 chains ──
    print("\n[2] Loading Paper 2's 50 helical chains ...")
    paper2_chains = []
    with open(PAPER2_TABLE) as f:
        for row in csv.DictReader(f):
            paper2_chains.append({
                'pdb_id': row['PDB_ID'],
                'chain_id': row['Chain'],
                'tag': f"{row['PDB_ID']}_{row['Chain']}",
                'length': int(row['N']),
                'helix_frac_pdb': float(row['Helix_frac']),
                'zone': row['Zone'],
            })
    print(f"  Paper 2 chains: {len(paper2_chains)}")

    paper2_tags = {c['tag'] for c in paper2_chains}
    overlap = paper2_tags & step1_tags
    print(f"  Already in Step 1: {len(overlap)}")
    print(f"  Need processing: {len(paper2_tags - step1_tags)}")

    # ── Part 3: Process Paper 2 chains not in Step 1 ──
    print("\n[3] Processing Paper 2 chains not in Step 1 ...")
    p2_processed = {}  # tag -> info
    p2_failures = []
    for c in paper2_chains:
        tag = c['tag']
        if tag in step1_tags:
            # Already have geometry + DSSP from Step 1
            continue

        ok, result = process_paper2_chain(c['pdb_id'], c['chain_id'])
        if ok:
            p2_processed[tag] = result
            print(f"  OK: {tag} (N={result['n_ca']})")
        else:
            p2_failures.append((tag, result))
            print(f"  FAIL: {tag} ({result})")

    print(f"\n  Processed: {len(p2_processed)}, Failed: {len(p2_failures)}")
    if p2_failures:
        print("  Failures:")
        for tag, reason in p2_failures:
            print(f"    {tag}: {reason}")

    # ── Part 4: Build merged index ──
    print("\n[4] Building merged helical peptide index ...")
    records = []

    # 4a. Step 1 helical chains
    for r in step1_helical:
        tag = f"{r['pdb_id']}_{r['chain_id']}"
        records.append({
            'pdb_id': r['pdb_id'],
            'chain_id': r['chain_id'],
            'chain_tag': tag,
            'length': int(r['length']),
            'helix_fraction': float(r['helix_fraction']),
            'helix_source': 'dssp',
            'is_in_paper2_50': 1 if tag in paper2_tags else 0,
            'source': 'cullpdb',
            'geometry_file': f"geometry/{r['pdb_id']}_{r['chain_id']}.npz",
            'dssp_file': f"dssp/{r['pdb_id']}_{r['chain_id']}.npy",
        })

    # 4b. Paper 2 chains not already included
    included_tags = {r['chain_tag'] for r in records}
    for c in paper2_chains:
        tag = c['tag']
        if tag in included_tags:
            continue

        if tag in p2_processed:
            info = p2_processed[tag]
            ss = info['ss']
            n_ca = info['n_ca']
            # Compute DSSP helix fraction (aligned region: ss[2:N-2])
            if n_ca >= 5:
                aligned = ss[2:n_ca - 2]
                hf = np.mean(aligned == 'H') if len(aligned) > 0 else 0.0
            else:
                hf = c['helix_frac_pdb']

            records.append({
                'pdb_id': c['pdb_id'],
                'chain_id': c['chain_id'],
                'chain_tag': tag,
                'length': n_ca,
                'helix_fraction': round(float(hf), 4),
                'helix_source': 'dssp',
                'is_in_paper2_50': 1,
                'source': 'paper2',
                'geometry_file': f"geometry/{tag}.npz",
                'dssp_file': f"dssp/{tag}.npy",
            })
        elif tag in step1_tags:
            # In Step 1 but below helix threshold — still include as Paper 2 member
            r = next(r for r in step1_all if f"{r['pdb_id']}_{r['chain_id']}" == tag)
            records.append({
                'pdb_id': r['pdb_id'],
                'chain_id': r['chain_id'],
                'chain_tag': tag,
                'length': int(r['length']),
                'helix_fraction': float(r['helix_fraction']),
                'helix_source': 'dssp',
                'is_in_paper2_50': 1,
                'source': 'cullpdb',
                'geometry_file': f"geometry/{r['pdb_id']}_{r['chain_id']}.npz",
                'dssp_file': f"dssp/{r['pdb_id']}_{r['chain_id']}.npy",
            })
        else:
            # Failed processing — skip but note
            pass

    # Sort by helix_fraction descending
    records.sort(key=lambda r: -r['helix_fraction'])

    # ── Part 5: Write CSV ──
    print(f"\n[5] Writing {len(records)} records to {OUT_CSV} ...")
    fieldnames = ['pdb_id', 'chain_id', 'chain_tag', 'length', 'helix_fraction',
                  'helix_source', 'is_in_paper2_50', 'source', 'geometry_file', 'dssp_file']
    with open(OUT_CSV, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    # ── Part 6: Statistics ──
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print("=" * 70)
    n_total = len(records)
    n_p2 = sum(1 for r in records if r['is_in_paper2_50'])
    n_cullpdb = sum(1 for r in records if r['source'] == 'cullpdb')
    n_paper2_src = sum(1 for r in records if r['source'] == 'paper2')
    lengths = [r['length'] for r in records]
    hfracs = [r['helix_fraction'] for r in records]

    print(f"  Total helical peptides: {n_total}")
    print(f"    From CullPDB (Step 1): {n_cullpdb}")
    print(f"    From Paper 2 (new):    {n_paper2_src}")
    print(f"  Paper 2 original 50 included: {n_p2}")
    print(f"  Paper 2 original 50 failed:   {len(p2_failures)}")
    print(f"  Length range: {min(lengths)}-{max(lengths)}, median={np.median(lengths):.0f}")
    print(f"  Helix fraction: {min(hfracs):.2f}-{max(hfracs):.2f}, "
          f"mean={np.mean(hfracs):.3f}, median={np.median(hfracs):.3f}")

    # Helix fraction distribution
    hf_bins = [0, 0.70, 0.80, 0.90, 1.01]
    hf_labels = ['<0.70', '0.70-0.80', '0.80-0.90', '>=0.90']
    for lo, hi, label in zip(hf_bins[:-1], hf_bins[1:], hf_labels):
        cnt = sum(1 for h in hfracs if lo <= h < hi)
        print(f"    {label}: {cnt}")

    # ── Part 7: Plot overview ──
    print(f"\n[6] Generating overview figure ...")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 7a. Helix fraction distribution
    ax = axes[0]
    p2_hf = [r['helix_fraction'] for r in records if r['is_in_paper2_50']]
    new_hf = [r['helix_fraction'] for r in records if not r['is_in_paper2_50']]
    bins_hf = np.arange(0, 1.05, 0.05)
    ax.hist([new_hf, p2_hf], bins=bins_hf, stacked=True,
            label=['New (CullPDB)', 'Paper 2 original'], color=['steelblue', 'coral'])
    ax.axvline(MIN_HELIX_FRAC, color='red', ls='--', lw=1, label=f'Threshold={MIN_HELIX_FRAC}')
    ax.set_xlabel('DSSP Helix Fraction')
    ax.set_ylabel('Count')
    ax.set_title(f'Helix Fraction Distribution (N={n_total})')
    ax.legend(fontsize=8)

    # 7b. Length distribution
    ax = axes[1]
    p2_len = [r['length'] for r in records if r['is_in_paper2_50']]
    new_len = [r['length'] for r in records if not r['is_in_paper2_50']]
    bins_len = np.arange(15, 310, 10)
    ax.hist([new_len, p2_len], bins=bins_len, stacked=True,
            label=['New (CullPDB)', 'Paper 2 original'], color=['steelblue', 'coral'])
    ax.set_xlabel('Chain Length (residues)')
    ax.set_ylabel('Count')
    ax.set_title('Length Distribution')
    ax.legend(fontsize=8)

    # 7c. Helix fraction vs length scatter
    ax = axes[2]
    for r in records:
        color = 'coral' if r['is_in_paper2_50'] else 'steelblue'
        alpha = 0.8 if r['is_in_paper2_50'] else 0.4
        marker = 's' if r['is_in_paper2_50'] else 'o'
        ax.scatter(r['length'], r['helix_fraction'], c=color, alpha=alpha,
                   s=20, marker=marker, edgecolors='none')
    # Legend
    ax.scatter([], [], c='coral', s=20, marker='s', label='Paper 2 original')
    ax.scatter([], [], c='steelblue', s=20, marker='o', label='New (CullPDB)')
    ax.axhline(MIN_HELIX_FRAC, color='red', ls='--', lw=1)
    ax.set_xlabel('Chain Length')
    ax.set_ylabel('DSSP Helix Fraction')
    ax.set_title('Helix Fraction vs Length')
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {OUT_FIG}")

    print(f"\nDone.")


if __name__ == '__main__':
    main()
