#!/usr/bin/env python3
"""
19_combo_score.py
=================
Combo score: S[n] = alpha * E_tilde[n] + (1-alpha) * H_tilde[n]

Sweep alpha in [0, 1], find alpha* that maximizes AUC for helix detection.
DeLong test for statistical significance of AUC improvement over E[n] alone.

Input:
  - 3.0/data/hspec_sigma1.5.npz  (keys: hspec_all, labels_all, E_all, chain_ids)
  - 3.0/data/dataset_index.csv   (column: is_in_paper1_856)

Output:
  - 3.0/figures/combo_auc_sweep.png   — AUC(alpha) curve + ROC comparison
  - 3.0/data/combo_score_results.csv  — alpha sweep results
  - Console: optimal alpha, AUC improvement, DeLong p-value
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from scipy import stats as sp_stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, 'data')
FIG_DIR = os.path.join(BASE, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


# ============================================================
# DeLong test implementation (following Sun & Xu, 2014)
# ============================================================

def _placement_values(y_true, scores):
    """
    Compute placement values for DeLong test using midrank approach.
    Much faster than pairwise comparison for large N.
    Returns: V10 (shape m,), V01 (shape n,), auc
    where m = #positives, n = #negatives
    """
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    # Compute midranks
    i = 0
    N = len(scores)
    while i < N:
        j = i
        while j < N and scores[order[j]] == scores[order[i]]:
            j += 1
        midrank = 0.5 * (i + j + 1)  # 1-based
        for k in range(i, j):
            ranks[order[k]] = midrank
        i = j

    pos_mask = y_true == 1
    neg_mask = ~pos_mask
    m = pos_mask.sum()
    n = neg_mask.sum()

    # Placement values
    V10 = (ranks[pos_mask] - np.arange(1, m + 1)[np.argsort(np.argsort(scores[pos_mask]))]) / n
    # Simpler: use rank among all, subtract rank among own group
    ranks_pos = ranks[pos_mask]
    ranks_neg = ranks[neg_mask]

    # V10[i] = (rank of positive i among negatives) / n = (overall_rank - rank_among_positives) / n
    # V01[j] = (rank of negative j among positives) / m
    pos_scores = scores[pos_mask]
    neg_scores = scores[neg_mask]

    # For each positive, count how many negatives it beats
    V10 = np.zeros(m)
    V01 = np.zeros(n)

    # Use sorted arrays for O(N log N) computation
    neg_sorted = np.sort(neg_scores)
    pos_sorted = np.sort(pos_scores)

    # V10: for each positive, fraction of negatives with lower score
    V10 = (np.searchsorted(neg_sorted, pos_scores, side='left') +
           np.searchsorted(neg_sorted, pos_scores, side='right')) / (2.0 * n)

    # V01: for each negative, fraction of positives with lower score
    V01 = (np.searchsorted(pos_sorted, neg_scores, side='left') +
           np.searchsorted(pos_sorted, neg_scores, side='right')) / (2.0 * m)

    auc = np.mean(V10)
    return V10, V01, auc


def delong_test(y_true, score1, score2):
    """
    DeLong test comparing two AUCs (fast midrank-based).
    Returns: auc1, auc2, z_stat, p_value (two-sided)
    score1, score2: higher = more likely positive class
    """
    m = (y_true == 1).sum()
    n = (y_true == 0).sum()

    V10_1, V01_1, auc1 = _placement_values(y_true, score1)
    V10_2, V01_2, auc2 = _placement_values(y_true, score2)

    # Covariance of AUC estimates
    SX = np.cov(np.vstack([V10_1, V10_2]))  # 2x2, among positives
    SY = np.cov(np.vstack([V01_1, V01_2]))  # 2x2, among negatives
    S = SX / m + SY / n  # 2x2 covariance of AUCs

    # z-statistic for difference
    diff = auc1 - auc2
    var_diff = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if var_diff <= 0:
        return auc1, auc2, 0.0, 1.0
    z = np.abs(diff) / np.sqrt(var_diff)
    p = 2 * (1 - sp_stats.norm.cdf(z))

    return auc1, auc2, z, p


def main():
    # --- Load data ---
    print("Loading sigma=1.5 data...")
    d = np.load(os.path.join(DATA_DIR, 'hspec_sigma1.5.npz'), allow_pickle=True)
    hspec = d['hspec_all']
    labels_str = d['labels_all']
    E = d['E_all']
    chain_ids = d['chain_ids']

    # Binary labels: H=1, E/C=0
    y = (labels_str == 'H').astype(int)
    n_total = len(y)
    n_pos = y.sum()
    print(f"Total residues: {n_total}, Helix: {n_pos} ({100*n_pos/n_total:.1f}%)")

    # Paper1-856 mask
    idx = pd.read_csv(os.path.join(DATA_DIR, 'dataset_index.csv'))
    paper1_chains = set(
        f"{row.pdb_id}_{row.chain_id}"
        for _, row in idx[idx['is_in_paper1_856'] == 1].iterrows()
    )
    paper1_mask = np.array([c in paper1_chains for c in chain_ids])

    # --- Z-score standardize (negate: lower raw value = more helical -> higher score = more helical) ---
    E_neg = -E
    H_neg = -hspec

    E_z = (E_neg - np.mean(E_neg)) / np.std(E_neg)
    H_z = (H_neg - np.mean(H_neg)) / np.std(H_neg)

    # --- Sweep alpha ---
    alphas = np.arange(0, 1.005, 0.01)
    auc_full = np.zeros(len(alphas))
    auc_p1 = np.zeros(len(alphas))

    print("Sweeping alpha...")
    for i, alpha in enumerate(alphas):
        S = alpha * E_z + (1 - alpha) * H_z
        auc_full[i] = roc_auc_score(y, S)
        auc_p1[i] = roc_auc_score(y[paper1_mask], S[paper1_mask])

    # Find optimal alpha
    i_best = np.argmax(auc_full)
    alpha_star = alphas[i_best]
    auc_best = auc_full[i_best]

    i_best_p1 = np.argmax(auc_p1)
    alpha_star_p1 = alphas[i_best_p1]
    auc_best_p1 = auc_p1[i_best_p1]

    # AUC at alpha=1 (E only) and alpha=0 (H only)
    auc_E_only = auc_full[np.argmin(np.abs(alphas - 1.0))]
    auc_H_only = auc_full[np.argmin(np.abs(alphas - 0.0))]
    auc_E_only_p1 = auc_p1[np.argmin(np.abs(alphas - 1.0))]
    auc_H_only_p1 = auc_p1[np.argmin(np.abs(alphas - 0.0))]

    print(f"\n{'='*65}")
    print("FULL DATASET")
    print(f"{'='*65}")
    print(f"AUC(E only, alpha=1):    {auc_E_only:.4f}")
    print(f"AUC(H only, alpha=0):    {auc_H_only:.4f}")
    print(f"AUC(combo, alpha*={alpha_star:.2f}): {auc_best:.4f}")
    print(f"ΔAUC vs E[n]:            {auc_best - auc_E_only:+.4f}")

    print(f"\n{'='*65}")
    print("PAPER1-856 SUBSET")
    print(f"{'='*65}")
    print(f"AUC(E only, alpha=1):    {auc_E_only_p1:.4f}")
    print(f"AUC(H only, alpha=0):    {auc_H_only_p1:.4f}")
    print(f"AUC(combo, alpha*={alpha_star_p1:.2f}): {auc_best_p1:.4f}")
    print(f"ΔAUC vs E[n]:            {auc_best_p1 - auc_E_only_p1:+.4f}")

    # --- DeLong test: combo(alpha*) vs E-only ---
    print(f"\n{'='*65}")
    print("DeLong Test: S(alpha*) vs E[n]")
    print(f"{'='*65}")

    S_star = alpha_star * E_z + (1 - alpha_star) * H_z
    auc1, auc2, z_stat, p_val = delong_test(y, S_star, E_z)
    print(f"AUC(combo):  {auc1:.6f}")
    print(f"AUC(E[n]):   {auc2:.6f}")
    print(f"z-statistic: {z_stat:.4f}")
    print(f"p-value:     {p_val:.2e}")
    print(f"Significant at 0.001: {'YES' if p_val < 0.001 else 'NO'}")

    # DeLong on Paper1 subset
    S_star_p1_alpha = alpha_star_p1 * E_z[paper1_mask] + (1 - alpha_star_p1) * H_z[paper1_mask]
    auc1_p1, auc2_p1, z_p1, p_p1 = delong_test(
        y[paper1_mask], S_star_p1_alpha, E_z[paper1_mask]
    )
    print(f"\nPaper1-856 DeLong:")
    print(f"AUC(combo):  {auc1_p1:.6f}")
    print(f"AUC(E[n]):   {auc2_p1:.6f}")
    print(f"z-statistic: {z_p1:.4f}")
    print(f"p-value:     {p_p1:.2e}")

    # --- Save CSV ---
    df = pd.DataFrame({
        'alpha': alphas,
        'auc_full': auc_full,
        'auc_paper1': auc_p1
    })
    csv_path = os.path.join(DATA_DIR, 'combo_score_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Panel A: AUC(alpha) sweep
    ax = axes[0]
    ax.plot(alphas, auc_full, 'b-', lw=2, label='Full dataset')
    ax.plot(alphas, auc_p1, 'r--', lw=2, label='Paper1-856')
    ax.axvline(alpha_star, color='b', ls=':', alpha=0.7)
    ax.axvline(1.0, color='gray', ls=':', alpha=0.5)
    ax.axhline(auc_E_only, color='gray', ls='--', alpha=0.5, label=f'E[n] only: {auc_E_only:.4f}')
    ax.plot(alpha_star, auc_best, 'bo', ms=10, zorder=5,
            label=f'α*={alpha_star:.2f}, AUC={auc_best:.4f}')
    ax.plot(alpha_star_p1, auc_best_p1, 'r^', ms=10, zorder=5,
            label=f'α*={alpha_star_p1:.2f} (P1), AUC={auc_best_p1:.4f}')
    ax.set_xlabel('α (weight on E[n])', fontsize=12)
    ax.set_ylabel('ROC AUC', fontsize=12)
    ax.set_title('(A) AUC vs mixing parameter α', fontsize=13)
    ax.legend(fontsize=9, loc='lower left')
    ax.set_xlim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)

    # Panel B: ROC curves comparison
    ax = axes[1]
    # E only
    fpr_e, tpr_e, _ = roc_curve(y, E_z)
    ax.plot(fpr_e, tpr_e, 'gray', lw=1.5, ls='--', label=f'E[n] only (AUC={auc_E_only:.4f})')
    # H only
    fpr_h, tpr_h, _ = roc_curve(y, H_z)
    ax.plot(fpr_h, tpr_h, 'green', lw=1.5, ls=':', label=f'H_spec only (AUC={auc_H_only:.4f})')
    # Combo
    fpr_s, tpr_s, _ = roc_curve(y, S_star)
    ax.plot(fpr_s, tpr_s, 'blue', lw=2.5, label=f'Combo α*={alpha_star:.2f} (AUC={auc_best:.4f})')
    ax.plot([0, 1], [0, 1], 'k:', alpha=0.3)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(f'(B) ROC comparison — DeLong p={p_val:.2e}', fontsize=13)
    ax.legend(fontsize=9, loc='lower right')
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect('equal')

    fig.tight_layout()
    fig_path = os.path.join(FIG_DIR, 'combo_auc_sweep.png')
    fig.savefig(fig_path, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {fig_path}")

    # --- Final summary ---
    print(f"\n{'='*65}")
    print("FINAL SUMMARY")
    print(f"{'='*65}")
    print(f"Optimal α* = {alpha_star:.2f}")
    print(f"Combo AUC   = {auc_best:.4f} (vs E-only {auc_E_only:.4f}, ΔAUC = {auc_best-auc_E_only:+.4f})")
    print(f"DeLong p    = {p_val:.2e}")
    if auc_best > auc_E_only and p_val < 0.001:
        print(">>> POSITIVE RESULT: Combo significantly outperforms E[n] alone <<<")
    elif auc_best > auc_E_only:
        print(f">>> Combo outperforms E[n] but p={p_val:.4f} (marginal significance) <<<")
    else:
        print(">>> No improvement from combo score <<<")


if __name__ == '__main__':
    main()
