#!/usr/bin/env python3
"""
12_hspec_distribution.py
========================
Distribution analysis of H_spec(σ*=1.5) across H/E/C secondary structure classes.

Input:
  - 3.0/data/hspec_sigma1.5.npz  (keys: hspec_all, labels_all, E_all, chain_ids)

Output:
  - 3.0/figures/hspec_distribution_by_ss.png  — overlaid histograms + KDE + stats
  - Console: Cohen's d, optimal threshold θ*, Youden's J, sensitivity, specificity

Analysis:
  1. Histograms of H_spec for H, E, C residues (overlaid, semi-transparent)
  2. Kernel density estimation (KDE) overlay
  3. Cohen's d effect sizes: H vs E, H vs C, H vs (E+C)
  4. Optimal threshold θ* via Youden's J maximization for binary H vs non-H
"""

import numpy as np
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, 'data')
FIG_DIR = os.path.join(BASE, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

SIGMA_STAR = 1.5


def cohens_d(x, y):
    """Cohen's d effect size (pooled SD)."""
    nx, ny = len(x), len(y)
    mx, my = np.mean(x), np.mean(y)
    sx, sy = np.var(x, ddof=1), np.var(y, ddof=1)
    sp = np.sqrt(((nx - 1) * sx + (ny - 1) * sy) / (nx + ny - 2))
    return (my - mx) / sp if sp > 0 else 0.0


def main():
    # --- Load data ---
    path = os.path.join(DATA_DIR, f'hspec_sigma{SIGMA_STAR}.npz')
    d = np.load(path, allow_pickle=True)
    hspec = d['hspec_all']
    labels = d['labels_all']
    E_all = d['E_all']

    valid = ~np.isnan(hspec)
    hspec, labels, E_all = hspec[valid], labels[valid], E_all[valid]

    h_H = hspec[labels == 'H']
    h_E = hspec[labels == 'E']
    h_C = hspec[labels == 'C']
    h_nonH = hspec[labels != 'H']

    print(f"Total residues: {len(hspec)} (H={len(h_H)}, E={len(h_E)}, C={len(h_C)})")
    print(f"Mean H_spec:  H={h_H.mean():.4f}, E={h_E.mean():.4f}, C={h_C.mean():.4f}")
    print(f"Std  H_spec:  H={h_H.std():.4f}, E={h_E.std():.4f}, C={h_C.std():.4f}")

    # --- Cohen's d ---
    d_HE = cohens_d(h_H, h_E)
    d_HC = cohens_d(h_H, h_C)
    d_HnonH = cohens_d(h_H, h_nonH)
    print(f"\nCohen's d (H vs E):   {d_HE:.4f}")
    print(f"Cohen's d (H vs C):   {d_HC:.4f}")
    print(f"Cohen's d (H vs E+C): {d_HnonH:.4f}")

    # --- Optimal threshold θ* via Youden's J ---
    binary = (labels == 'H').astype(int)
    scores = -hspec  # lower H_spec → more helical → higher score
    auc = roc_auc_score(binary, scores)
    fpr, tpr, thresholds = roc_curve(binary, scores)
    J = tpr - fpr
    idx_best = np.argmax(J)
    theta_star = -thresholds[idx_best]  # convert back to H_spec scale
    J_max = J[idx_best]
    sens = tpr[idx_best]
    spec = 1 - fpr[idx_best]

    print(f"\nROC AUC (H vs non-H): {auc:.4f}")
    print(f"Optimal θ* = {theta_star:.4f}")
    print(f"Youden's J = {J_max:.4f}")
    print(f"Sensitivity = {sens:.4f}")
    print(f"Specificity = {spec:.4f}")

    # Also compute for E[n] baseline
    scores_E = -E_all
    auc_E = roc_auc_score(binary, scores_E)
    fpr_E, tpr_E, thr_E = roc_curve(binary, scores_E)
    J_E = tpr_E - fpr_E
    idx_E = np.argmax(J_E)
    theta_E = -thr_E[idx_E]
    print(f"\nE[n] baseline AUC: {auc_E:.4f}")
    print(f"E[n] optimal threshold: {theta_E:.4f}")
    print(f"E[n] Youden's J: {J_E[idx_E]:.4f}")
    print(f"E[n] Sensitivity: {tpr_E[idx_E]:.4f}, Specificity: {1 - fpr_E[idx_E]:.4f}")

    # --- KDE ---
    x_grid = np.linspace(hspec.min(), hspec.max(), 500)
    kde_H = gaussian_kde(h_H)(x_grid)
    kde_E = gaussian_kde(h_E)(x_grid)
    kde_C = gaussian_kde(h_C)(x_grid)

    # --- Plot ---
    fig, axes = plt.subplots(2, 1, figsize=(10, 9), gridspec_kw={'height_ratios': [3, 1.2]})

    # Panel (a): Histograms + KDE
    ax = axes[0]
    bins = np.linspace(hspec.min(), hspec.max(), 80)
    ax.hist(h_H, bins=bins, density=True, alpha=0.35, color='#2166ac', label=f'H (n={len(h_H):,})')
    ax.hist(h_E, bins=bins, density=True, alpha=0.35, color='#b2182b', label=f'E (n={len(h_E):,})')
    ax.hist(h_C, bins=bins, density=True, alpha=0.35, color='#999999', label=f'C (n={len(h_C):,})')
    ax.plot(x_grid, kde_H, color='#2166ac', lw=2)
    ax.plot(x_grid, kde_E, color='#b2182b', lw=2)
    ax.plot(x_grid, kde_C, color='#999999', lw=2)
    ax.axvline(theta_star, color='black', ls='--', lw=1.5, label=f'θ*={theta_star:.3f}')
    ax.set_xlabel(f'H_spec (σ={SIGMA_STAR})', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title(f'Spectral Entropy Distribution by Secondary Structure (σ*={SIGMA_STAR})', fontsize=13)
    ax.legend(fontsize=10)

    # Add stats text box
    stats_text = (
        f"Cohen's d (H vs E): {d_HE:.3f}\n"
        f"Cohen's d (H vs C): {d_HC:.3f}\n"
        f"Cohen's d (H vs E+C): {d_HnonH:.3f}\n"
        f"AUC = {auc:.3f}  |  J = {J_max:.3f}\n"
        f"Sens = {sens:.3f}  |  Spec = {spec:.3f}"
    )
    ax.text(0.98, 0.97, stats_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='wheat', alpha=0.8),
            family='monospace')

    # Panel (b): Cumulative distributions
    ax2 = axes[1]
    for data, color, label in [(h_H, '#2166ac', 'H'), (h_E, '#b2182b', 'E'), (h_C, '#999999', 'C')]:
        sorted_d = np.sort(data)
        cdf = np.arange(1, len(sorted_d) + 1) / len(sorted_d)
        ax2.plot(sorted_d, cdf, color=color, lw=1.5, label=label)
    ax2.axvline(theta_star, color='black', ls='--', lw=1.5)
    ax2.set_xlabel(f'H_spec (σ={SIGMA_STAR})', fontsize=12)
    ax2.set_ylabel('CDF', fontsize=12)
    ax2.set_title('Cumulative Distribution', fontsize=11)
    ax2.legend(fontsize=10, loc='lower right')

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, 'hspec_distribution_by_ss.png')
    plt.savefig(out_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {out_path}")


if __name__ == '__main__':
    main()
