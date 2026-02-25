#!/usr/bin/env python3
"""
11_stratified_analysis.py
=========================
Stratified ROC AUC analysis: compare H_spec(σ*=1.5) vs E[n] across subgroups.

Input:
  - 3.0/data/hspec_sigma1.5.npz  (keys: hspec_all, labels_all, E_all, chain_ids)
  - 3.0/data/dataset_index.csv   (columns: chain_tag, length, helix_fraction, is_in_paper1_856, ...)

Output:
  - 3.0/figures/stratified_auc.png  — grouped bar chart of AUC by subgroup
  - Console: full AUC table

Stratification dimensions:
  1. Helix fraction: Low (<20%), Mid (20-50%), High (>50%)
  2. Chain length: Short (<100), Medium (100-200), Long (>200)
  3. Dataset origin: Paper1-856 vs New additions

Binary labeling: H → 1, E/C → 0
Score convention: -E[n] and -H_spec[n] (lower = more helical = positive class)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, 'data')
FIG_DIR = os.path.join(BASE, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

SIGMA_STAR = 1.5


def load_data():
    """Load H_spec (σ*), E[n], labels, chain_ids."""
    path = os.path.join(DATA_DIR, f'hspec_sigma{SIGMA_STAR}.npz')
    d = np.load(path, allow_pickle=True)
    return d['hspec_all'], d['labels_all'], d['E_all'], d['chain_ids']


def load_index():
    """Load dataset index with per-chain metadata."""
    idx = pd.read_csv(os.path.join(DATA_DIR, 'dataset_index.csv'))
    # Build chain_tag -> metadata mapping
    meta = {}
    for _, row in idx.iterrows():
        tag = f"{row['pdb_id']}_{row['chain_id']}"
        meta[tag] = {
            'length': row['length'],
            'helix_fraction': row['helix_fraction'],
            'is_paper1': int(row['is_in_paper1_856']),
        }
    return meta


def compute_auc_safe(scores, labels):
    """Compute ROC AUC, return NaN if degenerate."""
    valid = ~np.isnan(scores)
    s, l = scores[valid], labels[valid]
    if len(l) < 10 or l.sum() == 0 or l.sum() == len(l):
        return np.nan, int(valid.sum())
    return roc_auc_score(l, s), int(valid.sum())


def main():
    print("Loading data...")
    hspec, labels_str, E_all, chain_ids = load_data()
    meta = load_index()

    binary = (labels_str == 'H').astype(int)
    # Scores: negate so that lower raw value → higher score → positive (helix)
    score_E = -E_all
    score_H = -hspec

    # --- Assign per-residue group labels ---
    n = len(binary)
    grp_helix = np.empty(n, dtype='U4')
    grp_length = np.empty(n, dtype='U6')
    grp_origin = np.empty(n, dtype='U5')

    for i in range(n):
        cid = chain_ids[i]
        if cid in meta:
            m = meta[cid]
            hf = m['helix_fraction']
            ln = m['length']
            ip = m['is_paper1']
        else:
            grp_helix[i] = '?'
            grp_length[i] = '?'
            grp_origin[i] = '?'
            continue

        # Helix fraction groups
        if hf < 0.20:
            grp_helix[i] = 'Low'
        elif hf <= 0.50:
            grp_helix[i] = 'Mid'
        else:
            grp_helix[i] = 'High'

        # Chain length groups
        if ln < 100:
            grp_length[i] = 'Short'
        elif ln <= 200:
            grp_length[i] = 'Medium'
        else:
            grp_length[i] = 'Long'

        # Origin
        grp_origin[i] = 'P1' if ip else 'New'

    # --- Compute AUC per subgroup ---
    results = []

    def add_group(dim_name, group_name, mask):
        auc_e, n_e = compute_auc_safe(score_E[mask], binary[mask])
        auc_h, n_h = compute_auc_safe(score_H[mask], binary[mask])
        n_helix = int(binary[mask].sum())
        n_total = int(mask.sum())
        results.append({
            'dimension': dim_name,
            'group': group_name,
            'n_residues': n_total,
            'n_helix': n_helix,
            'helix_pct': 100.0 * n_helix / n_total if n_total > 0 else 0,
            'AUC_E': auc_e,
            'AUC_Hspec': auc_h,
            'delta_AUC': auc_h - auc_e if not (np.isnan(auc_e) or np.isnan(auc_h)) else np.nan,
        })

    # Overall
    add_group('Overall', 'All', np.ones(n, dtype=bool))

    # By helix fraction
    for g in ['Low', 'Mid', 'High']:
        add_group('Helix%', g, grp_helix == g)

    # By chain length
    for g in ['Short', 'Medium', 'Long']:
        add_group('Length', g, grp_length == g)

    # By origin
    for g in ['P1', 'New']:
        add_group('Origin', g, grp_origin == g)

    df = pd.DataFrame(results)

    # --- Print table ---
    print("\n" + "=" * 95)
    print(f"Stratified AUC Analysis  (σ* = {SIGMA_STAR})")
    print("=" * 95)
    print(f"{'Dimension':<10} {'Group':<8} {'N_res':>8} {'N_helix':>8} {'H%':>6} "
          f"{'AUC(E)':>8} {'AUC(Hsp)':>9} {'ΔAUC':>8}")
    print("-" * 95)
    for _, r in df.iterrows():
        print(f"{r['dimension']:<10} {r['group']:<8} {r['n_residues']:>8d} {r['n_helix']:>8d} "
              f"{r['helix_pct']:>5.1f}% {r['AUC_E']:>8.4f} {r['AUC_Hspec']:>9.4f} "
              f"{r['delta_AUC']:>+8.4f}")
    print("=" * 95)

    # --- Save CSV ---
    csv_path = os.path.join(DATA_DIR, 'stratified_auc_results.csv')
    df.to_csv(csv_path, index=False, float_format='%.6f')
    print(f"\nResults saved: {csv_path}")

    # --- Plot grouped bar chart ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    dimensions = [
        ('Helix%', ['Low', 'Mid', 'High'], 'By Helix Fraction'),
        ('Length', ['Short', 'Medium', 'Long'], 'By Chain Length'),
        ('Origin', ['P1', 'New'], 'By Dataset Origin'),
    ]

    bar_width = 0.35
    colors_e = '#2196F3'
    colors_h = '#FF9800'

    for ax, (dim, groups, title) in zip(axes, dimensions):
        sub = df[df['dimension'] == dim].set_index('group').loc[groups]
        x = np.arange(len(groups))

        bars_e = ax.bar(x - bar_width / 2, sub['AUC_E'], bar_width,
                        label='E[n]', color=colors_e, alpha=0.85, edgecolor='white')
        bars_h = ax.bar(x + bar_width / 2, sub['AUC_Hspec'], bar_width,
                        label=f'H_spec(σ={SIGMA_STAR})', color=colors_h, alpha=0.85,
                        edgecolor='white')

        # Add value labels
        for bar in bars_e:
            h = bar.get_height()
            if not np.isnan(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008,
                        f'{h:.3f}', ha='center', va='bottom', fontsize=8)
        for bar in bars_h:
            h = bar.get_height()
            if not np.isnan(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008,
                        f'{h:.3f}', ha='center', va='bottom', fontsize=8)

        # Add sample size annotation
        for i, g in enumerate(groups):
            row = sub.loc[g]
            ax.text(x[i], 0.02, f'n={int(row["n_residues"])}',
                    ha='center', va='bottom', fontsize=7, color='gray')

        ax.set_xticks(x)
        ax.set_xticklabels(groups, fontsize=10)
        ax.set_ylabel('ROC AUC', fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.set_ylim(0, 1.0)
        ax.axhline(0.5, color='gray', ls=':', lw=0.8, alpha=0.5)
        ax.legend(fontsize=9, loc='upper right')
        ax.grid(axis='y', alpha=0.3)

    fig.suptitle(f'Stratified ROC AUC: E[n] vs H_spec (σ*={SIGMA_STAR})',
                 fontsize=13, fontweight='bold', y=1.02)
    fig.tight_layout()
    out_path = os.path.join(FIG_DIR, 'stratified_auc.png')
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Figure saved: {out_path}")

    # --- Key findings ---
    print("\n--- Key Findings ---")
    for _, r in df[df['dimension'] != 'Overall'].iterrows():
        if r['delta_AUC'] > 0:
            print(f"  {r['dimension']}/{r['group']}: H_spec WINS by {r['delta_AUC']:+.4f}")
        else:
            print(f"  {r['dimension']}/{r['group']}: E[n] wins by {abs(r['delta_AUC']):.4f}")


if __name__ == '__main__':
    main()
