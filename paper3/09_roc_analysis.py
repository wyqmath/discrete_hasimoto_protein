#!/usr/bin/env python3
"""
09_roc_analysis.py
==================
Compute ROC AUC for helix detection: H_spec (per σ) vs E[n] baseline.

Input:
  - 3.0/data/hspec_sigma{3,4,5,6,7,8}.npz
    keys: hspec_all, labels_all, E_all, chain_ids
  - 3.0/data/dataset_index.csv  (column: is_in_paper1_856)

Output:
  - 3.0/figures/roc_comparison.png  — ROC curves: E[n] vs best H_spec(σ*)
  - Console: AUC table for all σ, on Paper1-856 subset and full dataset

Binary labeling: H → 1 (helix), E/C → 0 (non-helix)
Score convention: -E[n] and -H_spec[n] (lower value = more helical = positive)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, 'data')
FIG_DIR = os.path.join(BASE, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

SIGMAS = [3, 4, 5, 6, 7, 8]


def load_data(sigma):
    """Load hspec npz for a given sigma."""
    path = os.path.join(DATA_DIR, f'hspec_sigma{sigma}.npz')
    d = np.load(path, allow_pickle=True)
    return d['hspec_all'], d['labels_all'], d['E_all'], d['chain_ids']


def make_binary_labels(labels):
    """H -> 1, E/C -> 0."""
    return (labels == 'H').astype(int)


def get_paper1_mask(chain_ids):
    """Return boolean mask for residues belonging to Paper 1's 856 subset."""
    idx = pd.read_csv(os.path.join(DATA_DIR, 'dataset_index.csv'))
    paper1_chains = set(
        f"{row.pdb_id}_{row.chain_id}"
        for _, row in idx[idx['is_in_paper1_856'] == 1].iterrows()
    )
    return np.array([c in paper1_chains for c in chain_ids])


def compute_auc(scores, labels, mask=None):
    """Compute ROC AUC on valid (non-NaN) entries, optionally filtered by mask."""
    if mask is not None:
        scores = scores[mask]
        labels = labels[mask]
    valid = ~np.isnan(scores)
    scores = scores[valid]
    labels = labels[valid]
    if len(labels) == 0 or labels.sum() == 0 or labels.sum() == len(labels):
        return np.nan, 0, None, None
    auc_val = roc_auc_score(labels, scores)
    fpr, tpr, _ = roc_curve(labels, scores)
    return auc_val, len(labels), fpr, tpr


def main():
    # --- Load σ=3 data to get E_all, labels_all, chain_ids (same across all σ) ---
    _, labels_str, E_all, chain_ids = load_data(3)
    binary_labels = make_binary_labels(labels_str)
    paper1_mask = get_paper1_mask(chain_ids)

    n_total = len(binary_labels)
    n_paper1 = paper1_mask.sum()
    n_helix = binary_labels.sum()
    print(f"Total residues: {n_total}")
    print(f"Paper1 subset residues: {n_paper1}")
    print(f"Helix residues: {n_helix} ({100*n_helix/n_total:.1f}%)")
    print()

    # --- E[n] baseline AUC ---
    # Score: -E[n] (low E = helix)
    E_scores = -E_all

    auc_E_paper1, n_E_p1, fpr_E_p1, tpr_E_p1 = compute_auc(
        E_scores, binary_labels, paper1_mask)
    auc_E_full, n_E_full, fpr_E_full, tpr_E_full = compute_auc(
        E_scores, binary_labels)

    print("=" * 65)
    print(f"{'Metric':<20} {'Paper1-856':>15} {'Full dataset':>15}")
    print("=" * 65)
    print(f"{'E[n] AUC':<20} {auc_E_paper1:>15.4f} {auc_E_full:>15.4f}")

    # --- H_spec AUC for each σ ---
    results = {}
    for sigma in SIGMAS:
        hspec, _, _, _ = load_data(sigma)
        hspec_scores = -hspec  # low entropy = helix

        auc_p1, n_p1, fpr_p1, tpr_p1 = compute_auc(
            hspec_scores, binary_labels, paper1_mask)
        auc_full, n_full, fpr_full, tpr_full = compute_auc(
            hspec_scores, binary_labels)

        results[sigma] = {
            'auc_paper1': auc_p1, 'n_paper1': n_p1,
            'fpr_paper1': fpr_p1, 'tpr_paper1': tpr_p1,
            'auc_full': auc_full, 'n_full': n_full,
            'fpr_full': fpr_full, 'tpr_full': tpr_full,
        }
        print(f"{'H_spec σ='+str(sigma)+' AUC':<20} {auc_p1:>15.4f} {auc_full:>15.4f}")

    print("=" * 65)

    # --- Find σ* (best AUC on full dataset) ---
    best_sigma = max(SIGMAS, key=lambda s: results[s]['auc_full'])
    best_auc = results[best_sigma]['auc_full']
    print(f"\nBest σ* = {best_sigma} (full-dataset AUC = {best_auc:.4f})")
    print(f"E[n] baseline AUC (Paper1) = {auc_E_paper1:.4f}")
    print(f"E[n] baseline AUC (full)   = {auc_E_full:.4f}")

    # --- NaN statistics ---
    print(f"\nNaN statistics per σ:")
    for sigma in SIGMAS:
        hspec, _, _, _ = load_data(sigma)
        n_nan = np.isnan(hspec).sum()
        print(f"  σ={sigma}: NaN={n_nan} ({100*n_nan/len(hspec):.1f}%), "
              f"valid={len(hspec)-n_nan}")

    # --- Plot ROC comparison (full dataset) ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

    for ax, (subset_name, use_mask) in zip(axes, [
        ('Paper 1 (856 chains)', paper1_mask),
        (f'Full dataset ({n_total} residues)', None),
    ]):
        ax.plot([0, 1], [0, 1], 'k--', lw=0.8, alpha=0.4, label='Random')

        # E[n] curve
        if use_mask is not None:
            auc_e, _, fpr_e, tpr_e = compute_auc(E_scores, binary_labels, use_mask)
        else:
            auc_e, _, fpr_e, tpr_e = auc_E_full, n_E_full, fpr_E_full, tpr_E_full
        ax.plot(fpr_e, tpr_e, 'k-', lw=2.0, alpha=0.8,
                label=f'E[n] AUC={auc_e:.3f}')

        # H_spec curves for each σ
        cmap = plt.cm.viridis
        colors = [cmap(i / (len(SIGMAS) - 1)) for i in range(len(SIGMAS))]
        for sigma, color in zip(SIGMAS, colors):
            r = results[sigma]
            if use_mask is not None:
                hspec, _, _, _ = load_data(sigma)
                auc_h, _, fpr_h, tpr_h = compute_auc(
                    -hspec, binary_labels, use_mask)
            else:
                auc_h = r['auc_full']
                fpr_h, tpr_h = r['fpr_full'], r['tpr_full']

            lw = 2.0 if sigma == best_sigma else 1.2
            ls = '-' if sigma == best_sigma else '--'
            marker = f' σ={sigma}' + (' ★' if sigma == best_sigma else '')
            ax.plot(fpr_h, tpr_h, color=color, lw=lw, ls=ls,
                    label=f'H_spec{marker} AUC={auc_h:.3f}')

        ax.set_xlabel('False Positive Rate', fontsize=11)
        ax.set_ylabel('True Positive Rate (Helix)', fontsize=11)
        ax.set_title(subset_name, fontsize=12)
        ax.legend(fontsize=8, loc='lower right', framealpha=0.9)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect('equal')

    fig.tight_layout()
    out_path = os.path.join(FIG_DIR, 'roc_comparison.png')
    fig.savefig(out_path, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(f"\nROC comparison figure saved: {out_path}")

    # --- Summary ---
    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)
    print(f"E[n] AUC (Paper1-856): {auc_E_paper1:.4f}")
    print(f"E[n] AUC (full):       {auc_E_full:.4f}")
    print(f"Best H_spec σ*={best_sigma}:")
    print(f"  AUC (Paper1-856): {results[best_sigma]['auc_paper1']:.4f}")
    print(f"  AUC (full):       {results[best_sigma]['auc_full']:.4f}")
    delta_p1 = results[best_sigma]['auc_paper1'] - auc_E_paper1
    delta_full = results[best_sigma]['auc_full'] - auc_E_full
    print(f"  ΔAUC vs E[n] (Paper1): {delta_p1:+.4f}")
    print(f"  ΔAUC vs E[n] (full):   {delta_full:+.4f}")


if __name__ == '__main__':
    main()
