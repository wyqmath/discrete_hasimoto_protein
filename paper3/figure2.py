#!/usr/bin/env python3
"""
figure2.py — Figure 2: H_spec distribution (left) + ROC comparison (right 1×2)
Left: 12_hspec_distribution.py logic (histogram+KDE+CDF)
Right: 09_roc_analysis.py logic (ROC curves E[n] vs H_spec multi-σ, Paper1 + Full)
"""
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'data')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'mathtext.fontset': 'dejavusans',
})

SIGMA_STAR = 1.5
SIGMAS_ROC = [1.5, 2.0, 2.5, 3, 3.5, 4, 5, 6, 7, 8]

def cohens_d(x, y):
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx-1)*np.var(x,ddof=1)+(ny-1)*np.var(y,ddof=1))/(nx+ny-2))
    return (np.mean(y)-np.mean(x))/sp if sp > 0 else 0.0

def compute_auc(scores, labels, mask=None):
    if mask is not None: scores, labels = scores[mask], labels[mask]
    valid = ~np.isnan(scores); scores, labels = scores[valid], labels[valid]
    if len(labels) == 0 or labels.sum() == 0 or labels.sum() == len(labels):
        return np.nan, 0, None, None
    auc_val = roc_auc_score(labels, scores)
    fpr, tpr, _ = roc_curve(labels, scores)
    return auc_val, len(labels), fpr, tpr

def main():
    # ── Left panel data (distribution) ──
    d = np.load(os.path.join(DATA, f'hspec_sigma{SIGMA_STAR}.npz'), allow_pickle=True)
    hspec = d['hspec_all']; labels = d['labels_all']; E_all = d['E_all']
    valid = ~np.isnan(hspec)
    hspec, labels, E_all = hspec[valid], labels[valid], E_all[valid]
    h_H, h_E, h_C = hspec[labels=='H'], hspec[labels=='E'], hspec[labels=='C']
    h_nonH = hspec[labels != 'H']

    print(f"Total residues: {len(hspec)} (H={len(h_H)}, E={len(h_E)}, C={len(h_C)})")
    print(f"Mean H_spec:  H={h_H.mean():.4f}, E={h_E.mean():.4f}, C={h_C.mean():.4f}")
    print(f"Std  H_spec:  H={h_H.std():.4f}, E={h_E.std():.4f}, C={h_C.std():.4f}")

    d_HE = cohens_d(h_H, h_E); d_HC = cohens_d(h_H, h_C); d_HnonH = cohens_d(h_H, h_nonH)
    print(f"\nCohen's d (H vs E):   {d_HE:.4f}")
    print(f"Cohen's d (H vs C):   {d_HC:.4f}")
    print(f"Cohen's d (H vs E+C): {d_HnonH:.4f}")

    binary = (labels == 'H').astype(int); scores = -hspec
    auc = roc_auc_score(binary, scores)
    fpr, tpr, thresholds = roc_curve(binary, scores)
    J = tpr - fpr; idx_best = np.argmax(J)
    theta_star = -thresholds[idx_best]; J_max = J[idx_best]
    sens = tpr[idx_best]; spec = 1 - fpr[idx_best]

    print(f"\nROC AUC (H vs non-H): {auc:.4f}")
    print(f"Optimal theta* = {theta_star:.4f}")
    print(f"Youden's J = {J_max:.4f}")
    print(f"Sensitivity = {sens:.4f}")
    print(f"Specificity = {spec:.4f}")

    scores_E = -E_all
    auc_E = roc_auc_score(binary, scores_E)
    fpr_E, tpr_E, thr_E = roc_curve(binary, scores_E)
    J_E = tpr_E - fpr_E; idx_E = np.argmax(J_E)
    theta_E = -thr_E[idx_E]
    print(f"\nE[n] baseline AUC: {auc_E:.4f}")
    print(f"E[n] optimal threshold: {theta_E:.4f}")
    print(f"E[n] Youden's J: {J_E[idx_E]:.4f}")
    print(f"E[n] Sensitivity: {tpr_E[idx_E]:.4f}, Specificity: {1 - fpr_E[idx_E]:.4f}")

    x_grid = np.linspace(hspec.min(), hspec.max(), 500)
    kde_H = gaussian_kde(h_H)(x_grid)
    kde_E_dist = gaussian_kde(h_E)(x_grid)
    kde_C = gaussian_kde(h_C)(x_grid)

    # ── Right panel data (ROC) ──
    d3 = np.load(os.path.join(DATA, 'hspec_sigma3.npz'), allow_pickle=True)
    labels_str = d3['labels_all']; E_roc = d3['E_all']; chain_ids = d3['chain_ids']
    binary_roc = (labels_str == 'H').astype(int)
    idx_csv = pd.read_csv(os.path.join(DATA, 'dataset_index.csv'))
    p1_chains = set(f"{r.pdb_id}_{r.chain_id}" for _,r in idx_csv[idx_csv['is_in_paper1_856']==1].iterrows())
    p1_mask = np.array([c in p1_chains for c in chain_ids])
    E_scores = -E_roc

    n_total = len(binary_roc); n_paper1 = p1_mask.sum(); n_helix = binary_roc.sum()
    print(f"\nROC analysis — Total residues: {n_total}")
    print(f"Wang (2026) subset residues: {n_paper1}")
    print(f"Helix residues: {n_helix} ({100*n_helix/n_total:.1f}%)")

    auc_E_p1, _, fpr_E_p1, tpr_E_p1 = compute_auc(E_scores, binary_roc, p1_mask)
    auc_E_full, _, fpr_E_full, tpr_E_full = compute_auc(E_scores, binary_roc)

    print(f"\n{'='*65}")
    print(f"{'Metric':<20} {'Wang2026-856':>15} {'Full dataset':>15}")
    print(f"{'='*65}")
    print(f"{'E[n] AUC':<20} {auc_E_p1:>15.4f} {auc_E_full:>15.4f}")

    results = {}
    for sigma in SIGMAS_ROC:
        hs = np.load(os.path.join(DATA, f'hspec_sigma{sigma}.npz'), allow_pickle=True)['hspec_all']
        hs_scores = -hs
        auc_p1, n_p1, fpr_p1, tpr_p1 = compute_auc(hs_scores, binary_roc, p1_mask)
        auc_full, n_full, fpr_full, tpr_full = compute_auc(hs_scores, binary_roc)
        results[sigma] = {'auc_paper1': auc_p1, 'fpr_paper1': fpr_p1, 'tpr_paper1': tpr_p1,
                          'auc_full': auc_full, 'fpr_full': fpr_full, 'tpr_full': tpr_full}
        print(f"{'H_spec s='+str(sigma)+' AUC':<20} {auc_p1:>15.4f}{auc_full:>15.4f}")
    print(f"{'='*65}")

    best_sigma = max(SIGMAS_ROC, key=lambda s: results[s]['auc_full'])
    print(f"\nBest sigma* = {best_sigma} (full-dataset AUC = {results[best_sigma]['auc_full']:.4f})")

    # ── Figure ──
    # 手动定位，确保左列 (hist+CDF) 总高度严格等于右列 ROC 正方形高度
    fig_w = 21.0; fig_h = 7.0
    fig = plt.figure(figsize=(fig_w, fig_h))

    col_w_frac = 0.27     # 每列宽度 (fig 比例)
    gap_frac   = 0.06     # 列间距 (fig 比例)
    left_margin = 0.05
    bot = 0.12; top = 0.92

    # ROC 正方形: 物理宽 = col_w_frac * fig_w, 物理高应相等
    roc_w_inch = col_w_frac * fig_w          # 5.67 inch
    roc_h_frac = roc_w_inch / fig_h          # 转为 fig 高度比例
    # 居中放置
    roc_bot = bot
    roc_h   = min(roc_h_frac, top - bot)     # 不超出上边界
    total_h = roc_h                           # 左列总高度与 ROC 严格一致

    gap_inner = 0.04
    h_hist = total_h * 0.70 - gap_inner / 2
    h_cdf  = total_h * 0.30 - gap_inner / 2

    x0 = left_margin
    ax_hist = fig.add_axes([x0, roc_bot + h_cdf + gap_inner, col_w_frac, h_hist])
    ax_cdf  = fig.add_axes([x0, roc_bot, col_w_frac, h_cdf])

    x1 = x0 + col_w_frac + gap_frac
    ax_roc_p1   = fig.add_axes([x1, roc_bot, col_w_frac, roc_h])

    x2 = x1 + col_w_frac + gap_frac
    ax_roc_full = fig.add_axes([x2, roc_bot, col_w_frac, roc_h])

    # ── Left top: histogram + KDE ──
    bins = np.linspace(hspec.min(), hspec.max(), 80)
    ax_hist.hist(h_H, bins=bins, density=True, alpha=0.35, color='#2166ac', label=f'H (n={len(h_H):,})')
    ax_hist.hist(h_E, bins=bins, density=True, alpha=0.35, color='#b2182b', label=f'E (n={len(h_E):,})')
    ax_hist.hist(h_C, bins=bins, density=True, alpha=0.35, color='#999999', label=f'C (n={len(h_C):,})')
    ax_hist.plot(x_grid, kde_H, color='#2166ac', lw=2)
    ax_hist.plot(x_grid, kde_E_dist, color='#b2182b', lw=2)
    ax_hist.plot(x_grid, kde_C, color='#999999', lw=2)
    ax_hist.axvline(theta_star, color='black', ls='--', lw=1.5, label=f'$\\theta$*={theta_star:.3f}')

    # ── Left bottom: CDF ──
    for data_arr, color, label in [(h_H,'#2166ac','H'),(h_E,'#b2182b','E'),(h_C,'#999999','C')]:
        s = np.sort(data_arr); cdf = np.arange(1,len(s)+1)/len(s)
        ax_cdf.plot(s, cdf, color=color, lw=1.5, label=label)
    ax_cdf.axvline(theta_star, color='black', ls='--', lw=1.5)
    ax_cdf.set_xlabel(f'$H_{{spec}}$ ($\\sigma$={SIGMA_STAR})', fontsize=11)
    ax_cdf.set_ylabel('CDF', fontsize=11)
    ax_cdf.legend(fontsize=9, loc='lower right')

    # ── Right: ROC curves ──
    # High-contrast discrete palette for 10 σ values
    ROC_COLORS = ['#e41a1c', '#ff7f00', '#f0c929', '#4daf4a', '#66c2a5',
                  '#377eb8', '#984ea3', '#a65628', '#999999', '#666666']

    for ax, (subset_name, use_mask) in zip(
        [ax_roc_p1, ax_roc_full],
        [('Wang (2026) subset (856 chains)', p1_mask), ('Full dataset', None)]
    ):
        ax.plot([0,1],[0,1],'k--',lw=0.8,alpha=0.4,label='Random')
        if use_mask is not None:
            auc_e, _, fpr_e, tpr_e = compute_auc(E_scores, binary_roc, use_mask)
        else:
            auc_e, fpr_e, tpr_e = auc_E_full, fpr_E_full, tpr_E_full
        ax.plot(fpr_e, tpr_e, 'k-', lw=2.0, alpha=0.8, label=f'E[n] AUC={auc_e:.3f}')

        for sigma, color in zip(SIGMAS_ROC, ROC_COLORS):
            r = results[sigma]
            if use_mask is not None:
                hs = np.load(os.path.join(DATA, f'hspec_sigma{sigma}.npz'), allow_pickle=True)['hspec_all']
                auc_h, _, fpr_h, tpr_h = compute_auc(-hs, binary_roc, use_mask)
            else:
                auc_h, fpr_h, tpr_h = r['auc_full'], r['fpr_full'], r['tpr_full']
            lw = 2.0 if sigma == best_sigma else 1.2
            ls = '-' if sigma == best_sigma else '--'
            ax.plot(fpr_h, tpr_h, color=color, lw=lw, ls=ls,
                    label=f'$H_{{spec}}$ $\\sigma$={sigma} AUC={auc_h:.3f}')

        ax.set_xlabel('False Positive Rate', fontsize=11)
        ax.set_ylabel('True Positive Rate (Helix)', fontsize=11)
        ax.set_title(subset_name, fontsize=12)
        ax.legend(fontsize=5.5, loc='lower right', framealpha=0.9)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)

    out = os.path.join(BASE, 'figures', 'figure2.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=600, bbox_inches='tight'); plt.close(fig)
    print(f'\nSaved: {out}')

if __name__ == '__main__':
    main()
