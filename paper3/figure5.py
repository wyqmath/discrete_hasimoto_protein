#!/usr/bin/env python3
"""
figure5.py — Figure 5: H_spec vs E correlation (left 2×2) + combo AUC sweep (right 1×2)
Left: from 13_hspec_vs_E_correlation.py
Right: from 19_combo_score.py
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import roc_auc_score, roc_curve
from matplotlib.colors import LogNorm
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

def main():
    # ── Load shared data ──
    d = np.load(os.path.join(DATA, f'hspec_sigma{SIGMA_STAR}.npz'), allow_pickle=True)
    hspec = d['hspec_all'].astype(float); E_all = d['E_all'].astype(float)
    labels = d['labels_all']; chain_ids = d['chain_ids']
    valid = ~(np.isnan(hspec) | np.isnan(E_all))
    hspec, E_all, labels, chain_ids = hspec[valid], E_all[valid], labels[valid], chain_ids[valid]

    rho_g, p_rho = spearmanr(hspec, E_all); r_g, p_r = pearsonr(hspec, E_all)

    # ── Terminal: correlation ──
    _tiny = np.finfo(float).tiny          # ≈ 2.2e-308

    def _pfmt_term(p):
        """Format p-value for terminal."""
        if p == 0.0:
            return f'p < {_tiny:.1e}(float64 underflow)'
        return f'p = {p:.2e}'

    print("=" * 60); print("H_spec vs E[n] CORRELATION"); print("=" * 60)
    print(f"Total valid residues: {len(hspec)}")
    print(f"\nGlobal Spearman rho = {rho_g:.4f}({_pfmt_term(p_rho)})")
    print(f"Global Pearson  r = {r_g:.4f}  ({_pfmt_term(p_r)})")
    for ss in ['H', 'E', 'C']:
        m = labels == ss
        if m.sum() > 5:
            rho_ss, _ = spearmanr(hspec[m], E_all[m])
            print(f"  {ss}: Spearman rho = {rho_ss:.4f}  (n={m.sum():,})")

    # Per-chain correlations
    unique_chains = np.unique(chain_ids)
    c_rhos, c_lens, c_hfracs = [], [], []
    for cid in unique_chains:
        m = chain_ids == cid; h_c = hspec[m]; e_c = E_all[m]; l_c = labels[m]
        if len(h_c) < 5 or np.std(h_c) < 1e-12 or np.std(e_c) < 1e-12: continue
        rho_c, _ = spearmanr(h_c, e_c)
        if np.isnan(rho_c): continue
        c_rhos.append(rho_c); c_lens.append(len(h_c)); c_hfracs.append(np.mean(l_c == 'H'))
    c_rhos = np.array(c_rhos); c_lens = np.array(c_lens); c_hfracs = np.array(c_hfracs)

    print(f"\nPer-chain Spearman rho (n={len(c_rhos)}chains):")
    print(f"  Mean  = {c_rhos.mean():.4f}")
    print(f"  Median= {np.median(c_rhos):.4f}")
    print(f"  Std   = {c_rhos.std():.4f}")
    print(f"  [Q1, Q3] = [{np.percentile(c_rhos, 25):.4f}, {np.percentile(c_rhos, 75):.4f}]")
    print(f"  Fraction rho > 0: {(c_rhos > 0).mean():.3f}")
    print(f"  Fraction rho > 0.3: {(c_rhos > 0.3).mean():.3f}")
    print(f"  Fraction rho > 0.5: {(c_rhos > 0.5).mean():.3f}")

    # ── Combo data ──
    y = (labels == 'H').astype(int)
    idx_csv = pd.read_csv(os.path.join(DATA, 'dataset_index.csv'))
    p1_chains = set(f"{r.pdb_id}_{r.chain_id}" for _, r in idx_csv[idx_csv['is_in_paper1_856']==1].iterrows())
    p1_mask = np.array([c in p1_chains for c in chain_ids])
    E_z = ((-E_all) - np.mean(-E_all)) / np.std(-E_all)
    H_z = ((-hspec) - np.mean(-hspec)) / np.std(-hspec)
    alphas = np.arange(0, 1.005, 0.01)
    auc_full = np.array([roc_auc_score(y, a*E_z + (1-a)*H_z) for a in alphas])
    auc_p1 = np.array([roc_auc_score(y[p1_mask], a*E_z[p1_mask] + (1-a)*H_z[p1_mask]) for a in alphas])
    i_best = np.argmax(auc_full); alpha_star = alphas[i_best]; auc_best = auc_full[i_best]
    auc_E_only = auc_full[-1]; auc_H_only = auc_full[0]
    i_best_p1 = np.argmax(auc_p1); alpha_star_p1 = alphas[i_best_p1]; auc_best_p1 = auc_p1[i_best_p1]
    auc_E_only_p1 = auc_p1[-1]; auc_H_only_p1 = auc_p1[0]
    S_star = alpha_star * E_z + (1 - alpha_star) * H_z

    # ── Terminal: combo score ──
    print(f"\n{'='*65}"); print("COMBO SCORE SWEEP"); print(f"{'='*65}")
    print(f"Total residues: {len(y)}, Helix: {y.sum()} ({100*y.mean():.1f}%)")
    print(f"\nFULL DATASET:")
    print(f"  AUC(E only, alpha=1):    {auc_E_only:.4f}")
    print(f"  AUC(H only, alpha=0):    {auc_H_only:.4f}")
    print(f"  AUC(combo, alpha*={alpha_star:.2f}): {auc_best:.4f}")
    print(f"  delta_AUC vs E[n]:       {auc_best - auc_E_only:+.4f}")
    print(f"\nWANG (2026) 856-CHAIN SUBSET:")
    print(f"  AUC(E only):    {auc_E_only_p1:.4f}")
    print(f"  AUC(H only):    {auc_H_only_p1:.4f}")
    print(f"  AUC(combo, alpha*={alpha_star_p1:.2f}): {auc_best_p1:.4f}")
    print(f"  delta_AUC vs E[n]:       {auc_best_p1 - auc_E_only_p1:+.4f}")

    # ── Figure ──
    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.32,
                          left=0.06, right=0.96, top=0.94, bottom=0.09)

    # helper: format p-value for figure annotations
    def _pfmt(p):
        if p == 0.0:
            return r'$p < 10^{-308}$'
        exp = int(np.floor(np.log10(p)))
        coef = p / 10**exp
        return f'$p = {coef:.1f}' + r'\times 10^{' + f'{exp}' + r'}$'

    # (a) Scatter density — log-scale X axis
    ax = fig.add_subplot(gs[0, 0])
    E_plot = np.clip(E_all, 1e-3, None)
    log_E = np.log10(E_plot)
    h2d, xe, ye = np.histogram2d(log_E, hspec, bins=200)
    ax.pcolormesh(xe, ye, h2d.T, cmap='viridis', norm=LogNorm(vmin=1), rasterized=True)
    ax.set_xlabel('$E[n]$', fontsize=10); ax.set_ylabel(f'$H_{{spec}}$ (σ={SIGMA_STAR})', fontsize=10)
    ax.set_title(f'(a)', fontsize=10)
    xt = [-3, -2, -1, 0, 1]
    ax.set_xticks(xt); ax.set_xticklabels([f'$10^{{{v}}}$' for v in xt])
    ax.text(0.97, 0.03,
            f'ρ = {rho_g:.3f}, {_pfmt(p_rho)}\nr = {r_g:.3f}, {_pfmt(p_r)}',
            transform=ax.transAxes, fontsize=7, va='bottom', ha='right',
            bbox=dict(boxstyle='round', fc='white', alpha=0.85))

    # (b) By SS type — log-scale X axis
    ax = fig.add_subplot(gs[0, 1])
    rng = np.random.default_rng(42); n_sub = 8000
    for ss, c, lb in [('C','#999999','Coil'),('E','#b2182b','Sheet'),('H','#2166ac','Helix')]:
        m = labels == ss; idx = rng.choice(m.sum(), min(n_sub, m.sum()), replace=False)
        E_ss = np.clip(E_all[m][idx], 1e-3, None)
        ax.scatter(np.log10(E_ss), hspec[m][idx], s=1, alpha=0.25, color=c, label=lb, rasterized=True)
    ax.set_xlabel('$E[n]$', fontsize=10); ax.set_ylabel(f'$H_{{spec}}$', fontsize=10)
    ax.set_title('(b)', fontsize=10); ax.legend(fontsize=8, markerscale=5, loc='lower right')
    ax.set_xticks(xt); ax.set_xticklabels([f'$10^{{{v}}}$' for v in xt])

    # (c) Per-chain ρ histogram
    ax = fig.add_subplot(gs[1, 0])
    ax.hist(c_rhos, bins=np.linspace(-0.6, 1.0, 50), color='steelblue', edgecolor='white', alpha=0.8)
    ax.axvline(np.median(c_rhos), color='red', ls='--', lw=1.5, label=f'med = {np.median(c_rhos):.3f}')
    ax.axvline(0, color='black', ls=':', lw=1)
    ax.set_xlabel('Spearman ρ (per chain)', fontsize=10); ax.set_ylabel('Count', fontsize=10)
    ax.set_title(f'(c)', fontsize=10); ax.legend(fontsize=9)

    # (d) Per-chain ρ vs helix fraction
    ax = fig.add_subplot(gs[1, 1])
    sc = ax.scatter(c_hfracs, c_rhos, s=8, alpha=0.4, c=c_lens, cmap='plasma', edgecolors='none', rasterized=True)
    plt.colorbar(sc, ax=ax, shrink=0.8).set_label('Chain length', fontsize=9)
    ax.axhline(0, color='black', ls=':', lw=1)
    ax.set_xlabel('Helix fraction', fontsize=10); ax.set_ylabel('Spearman ρ', fontsize=10)
    ax.set_title('(d)', fontsize=10)

    # (e) AUC(α) sweep — legend upper left
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(alphas, auc_full, 'b-', lw=2, label='Full')
    ax.plot(alphas, auc_p1, 'r--', lw=2, label='Wang (2026)')
    ax.axvline(alpha_star, color='b', ls=':', alpha=0.7)
    ax.axhline(auc_E_only, color='gray', ls='--', alpha=0.5, label=f'$E[n]$ only: {auc_E_only:.4f}')
    ax.plot(alpha_star, auc_best, 'bo', ms=10, zorder=5, label=f'α* = {alpha_star:.2f}, AUC = {auc_best:.4f}')
    ax.set_xlabel('α (weight on $E[n]$)', fontsize=10); ax.set_ylabel('ROC AUC', fontsize=10)
    ax.set_title('(e)', fontsize=10); ax.legend(fontsize=7, loc='upper left'); ax.grid(True, alpha=0.3)

    # (f) ROC comparison — no aspect='equal' to match other subplot sizes
    ax = fig.add_subplot(gs[1, 2])
    fpr_e, tpr_e, _ = roc_curve(y, E_z); fpr_h, tpr_h, _ = roc_curve(y, H_z)
    fpr_s, tpr_s, _ = roc_curve(y, S_star)
    ax.plot(fpr_e, tpr_e, 'gray', ls='--', lw=1.5, label=f'$E[n]$ only ({auc_E_only:.4f})')
    ax.plot(fpr_h, tpr_h, 'green', ls=':', lw=1.5, label=f'$H_{{spec}}$ only ({auc_H_only:.4f})')
    ax.plot(fpr_s, tpr_s, 'blue', lw=2.5, label=f'Combo α* = {alpha_star:.2f}({auc_best:.4f})')
    ax.plot([0,1],[0,1],'k:',alpha=0.3)
    ax.set_xlabel('FPR', fontsize=10); ax.set_ylabel('TPR', fontsize=10)
    ax.set_title('(f)', fontsize=10); ax.legend(fontsize=7, loc='lower right')
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)

    out = os.path.join(BASE, 'figures', 'figure5.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=600, bbox_inches='tight'); plt.close(fig)
    print(f'Saved: {out}')

if __name__ == '__main__':
    main()

