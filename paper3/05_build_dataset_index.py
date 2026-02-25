"""
Build final dataset index by joining geometry + DSSP successful chains.

Input:
  - 3.0/data/cullpdb_chain_list.csv   (2004 chains with metadata)
  - 3.0/data/geometry/*.npz            (2003 chains)
  - 3.0/data/dssp/*.npy                (1986 chains)

Output:
  - 3.0/data/dataset_index.csv
    Columns: pdb_id, chain_id, chain_tag, length, n_residues_aligned,
             helix_fraction, sheet_fraction, coil_fraction,
             is_in_paper1_856, geometry_file, dssp_file

Prints summary statistics and saves distribution histograms.
"""

import os
import csv
import numpy as np

# ── paths ──
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
GEO_DIR = os.path.join(DATA, "geometry")
DSSP_DIR = os.path.join(DATA, "dssp")
CHAIN_LIST = os.path.join(DATA, "cullpdb_chain_list.csv")
OUT_CSV = os.path.join(DATA, "dataset_index.csv")
FIG_DIR = os.path.join(BASE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ── load chain list ──
chains = []
with open(CHAIN_LIST, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        chains.append(row)
print(f"CullPDB chain list: {len(chains)} chains")

# ── find chains with both geometry and dssp ──
rows = []
for ch in chains:
    pdb_id = ch["pdb_id"]
    chain_id = ch["chain_id"]
    tag = f"{pdb_id}_{chain_id}"
    geo_path = os.path.join(GEO_DIR, f"{tag}.npz")
    dssp_path = os.path.join(DSSP_DIR, f"{tag}.npy")

    if not os.path.exists(geo_path) or not os.path.exists(dssp_path):
        continue

    # Load geometry to get chain length
    geo = np.load(geo_path)
    N = geo["ca_coords"].shape[0]  # number of Cα atoms
    n_Vre = geo["V_re"].shape[0]   # N-4, aligned region

    # Load DSSP
    ss = np.load(dssp_path, allow_pickle=True)

    # Aligned DSSP: ss[2:N-2] should have length N-4
    ss_aligned = ss[2:N-2]
    if len(ss_aligned) != n_Vre:
        # Truncate/pad to match (should be rare)
        min_len = min(len(ss_aligned), n_Vre)
        ss_aligned = ss_aligned[:min_len]

    n_aligned = len(ss_aligned)
    n_H = np.sum(ss_aligned == "H")
    n_E = np.sum(ss_aligned == "E")
    n_C = np.sum(ss_aligned == "C")
    total = n_H + n_E + n_C
    if total == 0:
        continue

    helix_frac = n_H / total
    sheet_frac = n_E / total
    coil_frac = n_C / total

    rows.append({
        "pdb_id": pdb_id,
        "chain_id": chain_id,
        "chain_tag": ch["chain_tag"],
        "length": N,
        "n_residues_aligned": n_aligned,
        "helix_fraction": round(helix_frac, 4),
        "sheet_fraction": round(sheet_frac, 4),
        "coil_fraction": round(coil_frac, 4),
        "is_in_paper1_856": ch["is_in_paper1_856"],
        "geometry_file": f"geometry/{tag}.npz",
        "dssp_file": f"dssp/{tag}.npy",
    })

# ── write CSV ──
fieldnames = [
    "pdb_id", "chain_id", "chain_tag", "length", "n_residues_aligned",
    "helix_fraction", "sheet_fraction", "coil_fraction",
    "is_in_paper1_856", "geometry_file", "dssp_file",
]
with open(OUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"\nDataset index written: {OUT_CSV}")
print(f"Total chains: {len(rows)}")

# ── statistics ──
lengths = np.array([r["length"] for r in rows])
helix_fracs = np.array([r["helix_fraction"] for r in rows])
sheet_fracs = np.array([r["sheet_fraction"] for r in rows])
coil_fracs = np.array([r["coil_fraction"] for r in rows])
is_p1 = np.array([int(r["is_in_paper1_856"]) for r in rows])

print(f"\n--- Summary Statistics ---")
print(f"Paper 1 (856) subset: {is_p1.sum()} chains")
print(f"New chains: {len(rows) - is_p1.sum()}")
print(f"\nChain length: min={lengths.min()}, max={lengths.max()}, "
      f"mean={lengths.mean():.1f}, median={np.median(lengths):.1f}")
print(f"\nHelix fraction: mean={helix_fracs.mean():.3f}, "
      f"median={np.median(helix_fracs):.3f}")
print(f"Sheet fraction: mean={sheet_fracs.mean():.3f}, "
      f"median={np.median(sheet_fracs):.3f}")
print(f"Coil  fraction: mean={coil_fracs.mean():.3f}, "
      f"median={np.median(coil_fracs):.3f}")

# Helix content groups
low_h = np.sum(helix_fracs < 0.20)
mid_h = np.sum((helix_fracs >= 0.20) & (helix_fracs <= 0.50))
high_h = np.sum(helix_fracs > 0.50)
print(f"\nHelix content groups:")
print(f"  Low  (<20%): {low_h}")
print(f"  Mid  (20-50%): {mid_h}")
print(f"  High (>50%): {high_h}")

# Chain length groups
short = np.sum(lengths < 100)
medium = np.sum((lengths >= 100) & (lengths <= 200))
long_ = np.sum(lengths > 200)
print(f"\nChain length groups:")
print(f"  Short (<100):   {short}")
print(f"  Medium (100-200): {medium}")
print(f"  Long  (>200):   {long_}")

# ── histograms ──
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Length distribution
axes[0].hist(lengths, bins=30, color="steelblue", edgecolor="white", alpha=0.8)
axes[0].set_xlabel("Chain length (Cα atoms)")
axes[0].set_ylabel("Count")
axes[0].set_title(f"Chain Length Distribution (n={len(rows)})")
axes[0].axvline(np.median(lengths), color="red", ls="--", label=f"median={np.median(lengths):.0f}")
axes[0].legend()

# Helix fraction distribution
axes[1].hist(helix_fracs, bins=30, color="royalblue", edgecolor="white", alpha=0.8)
axes[1].set_xlabel("Helix fraction")
axes[1].set_ylabel("Count")
axes[1].set_title("Helix Fraction Distribution")
axes[1].axvline(np.median(helix_fracs), color="red", ls="--", label=f"median={np.median(helix_fracs):.3f}")
axes[1].legend()

# SS composition (stacked bar: Paper1 vs New)
labels = ["Paper 1\n(856 subset)", "New chains"]
p1_mask = is_p1 == 1
new_mask = is_p1 == 0
h_means = [helix_fracs[p1_mask].mean(), helix_fracs[new_mask].mean()]
e_means = [sheet_fracs[p1_mask].mean(), sheet_fracs[new_mask].mean()]
c_means = [coil_fracs[p1_mask].mean(), coil_fracs[new_mask].mean()]
x = np.arange(2)
w = 0.5
axes[2].bar(x, h_means, w, label="Helix", color="royalblue")
axes[2].bar(x, e_means, w, bottom=h_means, label="Sheet", color="tomato")
axes[2].bar(x, c_means, w, bottom=np.array(h_means)+np.array(e_means), label="Coil", color="silver")
axes[2].set_xticks(x)
axes[2].set_xticklabels(labels)
axes[2].set_ylabel("Mean fraction")
axes[2].set_title("SS Composition: Paper1 vs New")
axes[2].legend(loc="upper right")
axes[2].set_ylim(0, 1.05)

plt.tight_layout()
fig_path = os.path.join(FIG_DIR, "dataset_overview.png")
plt.savefig(fig_path, dpi=300)
plt.close()
print(f"\nFigure saved: {fig_path}")
