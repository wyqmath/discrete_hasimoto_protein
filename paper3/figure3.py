#!/usr/bin/env python3
"""
figure3.py — Figure 3: sigma sweep (left) + boundary contamination 2x2 (right)
Left: 10_sigma_sweep.py (dual y-axis AUC + H_helix_mean vs sigma)
Right: 25_boundary_contamination_validation.py (A-D four panels)
"""
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from sklearn.metrics import roc_auc_score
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

SIGMAS = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0]
LAYER_DEFS = [('d=0',0,0),('d=1',1,1),('d=2',2,2),('d=3-4',3,4),('d=5-7',5,7),('d≥8',8,999)]


def main():
    sweep = pd.read_csv(os.path.join(DATA, 'sigma_sweep_results.csv'))
    bnd = pd.read_csv(os.path.join(DATA, 'boundary_contamination_validation.csv'))
    bnd_npz = np.load(os.path.join(DATA, 'boundary_contamination_validation.npz'), allow_pickle=True)
    dbnd_all = bnd_npz['dbnd_all']; labels_all = bnd_npz['labels_all']
    is_helix = (labels_all == 'H')

    d3 = np.load(os.path.join(DATA, 'hspec_sigma3.npz'), allow_pickle=True)
    binary_b = (d3['labels_all'] == 'H').astype(int); E_b = d3['E_all']
    valid_e = ~np.isnan(E_b)
    auc_E_full = roc_auc_score(binary_b[valid_e], -E_b[valid_e])

    # ── Terminal: sigma sweep ──
    print("=" * 90); print("SIGMA SWEEP RESULTS"); print("=" * 90)
    print(f"{'sigma':>5} | {'AUC_full':>9} | {'AUC_P1':>9}| {'J_full':>7} | "
          f"{'H_helix':>8} | {'H_sheet':>8} | {'H_coil':>8} | {'NaN%':>6}")
    print("-" * 90)
    for _, r in sweep.iterrows():
        print(f"{r['sigma']:5.1f} | {r['auc_full']:9.4f}| {r['auc_paper1']:9.4f} | "
              f"{r['youden_j_full']:7.4f} | {r['h_helix_mean']:8.4f}| {r['h_sheet_mean']:8.4f} | "
              f"{r['h_coil_mean']:8.4f} | {r['nan_fraction']*100:5.1f}%")
    print("-" * 90)
    best_idx = sweep['auc_full'].idxmax()
    sigma_star = sweep.loc[best_idx, 'sigma']; auc_star = sweep.loc[best_idx, 'auc_full']
    print(f"E[n] baseline: AUC_full={auc_E_full:.4f}")
    print(f"sigma* = {sigma_star} (AUC = {auc_star:.4f}), delta = {auc_star - auc_E_full:+.4f}")

    s_arr = sweep['sigma'].values; a_arr = sweep['auc_full'].values
    vm = ~np.isnan(a_arr); sigma_star_cont = sigma_star; cs = None; sf = None
    if vm.sum() >= 4:
        cs = CubicSpline(s_arr[vm], a_arr[vm])
        sf = np.linspace(s_arr[vm].min(), s_arr[vm].max(), 500)
        sigma_star_cont = sf[np.argmax(cs(sf))]
        print(f"sigma* (spline) = {sigma_star_cont:.2f}(AUC = {cs(sf).max():.4f})")

    # ── Terminal: boundary contamination ──
    print("\n" + "=" * 60); print("BOUNDARY CONTAMINATION"); print("=" * 60)
    for ln, d_lo, d_hi in LAYER_DEFS:
        mask = (dbnd_all >= d_lo) & (dbnd_all <= d_hi); n = mask.sum()
        h_frac = is_helix[mask].mean() if n > 0 else 0
        print(f"  {ln}: n={n}({100*n/len(dbnd_all):.1f}%), helix={100*h_frac:.1f}%")

    interior_aucs = []; boundary_aucs = []
    sub_all = bnd[bnd['layer'] == 'all']
    for sigma in SIGMAS:
        ri = bnd[(bnd['layer'] == 'd≥8') & (bnd['sigma'] == sigma)]
        rb = bnd[(bnd['layer'] == 'd=0') & (bnd['sigma'] == sigma)]
        interior_aucs.append(ri['auc_hspec'].values[0] if len(ri) > 0 else np.nan)
        boundary_aucs.append(rb['auc_hspec'].values[0] if len(rb) > 0 else np.nan)
    interior_aucs = np.array(interior_aucs); boundary_aucs = np.array(boundary_aucs)
    print(f"\nInterior (d≥8): {interior_aucs[0]:.4f} -> {interior_aucs[-1]:.4f}")
    print(f"Boundary (d=0):  {boundary_aucs[0]:.4f} -> {boundary_aucs[-1]:.4f}")

    # ── Figure ──
    fig = plt.figure(figsize=(22, 10))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.2, 1, 1], hspace=0.3, wspace=0.3)
    ax_left = fig.add_subplot(gs[:, 0])
    ax_A = fig.add_subplot(gs[0, 1]); ax_B = fig.add_subplot(gs[0, 2])
    ax_C = fig.add_subplot(gs[1, 1]); ax_D = fig.add_subplot(gs[1, 2])

    # ═══ Left: sigma sweep dual y-axis ═══
    c1, c2 = '#2166ac', '#b2182b'
    ax_left.set_xlabel('$\\sigma$ (residues)', fontsize=11)
    ax_left.set_ylabel('ROC AUC', fontsize=11, color=c1)
    ax_left.plot(sweep['sigma'], sweep['auc_full'], 'o-', color=c1, lw=2, ms=7, label='AUC (full)', zorder=5)
    ax_left.plot(sweep['sigma'], sweep['auc_paper1'], 's--', color=c1, lw=1.5, ms=5, alpha=0.6, label='AUC (Wang 2026)')
    if cs is not None:
        ax_left.plot(sf, cs(sf), '-', color=c1, lw=1, alpha=0.3)
    ax_left.axhline(auc_E_full, color='gray', ls=':', lw=1.5, alpha=0.8, label=f'E[n] AUC={auc_E_full:.3f}')
    ax_left.axvline(sigma_star, color=c1, ls='--', lw=1, alpha=0.4)
    ax_left.annotate(f'$\\sigma$*={sigma_star}', xy=(sigma_star, auc_star),
                     xytext=(sigma_star+0.5, auc_star+0.02), fontsize=10, color=c1,
                     arrowprops=dict(arrowstyle='->', color=c1, lw=1.2))
    ax_left.tick_params(axis='y', labelcolor=c1); ax_left.set_xlim(1.0, 8.5); ax_left.set_ylim(0.35, 0.85)
    ax2 = ax_left.twinx()
    ax2.set_ylabel('Mean $H_{spec}$', fontsize=11, color=c2)
    ax2.plot(sweep['sigma'], sweep['h_helix_mean'], '^-', color=c2, lw=2, ms=6, label='$H_{helix}$')
    ax2.plot(sweep['sigma'], sweep['h_coil_mean'], 'v-', color=c2, lw=1.2, ms=4, alpha=0.5, label='$H_{coil}$')
    ax2.tick_params(axis='y', labelcolor=c2); ax2.set_ylim(0.2, 0.6)
    l1, lb1 = ax_left.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
    ax_left.legend(l1+l2, lb1+lb2, fontsize=7, loc='upper right', framealpha=0.9)
    ax_left.text(0.5, 1.02, '(a)', transform=ax_left.transAxes, fontsize=11, ha='center', va='bottom')

    # ═══ Panel A: AUC(sigma) per layer ═══
    colors_layer = plt.cm.viridis(np.linspace(0, 0.9, len(LAYER_DEFS)))
    for i, (ln, _, _) in enumerate(LAYER_DEFS):
        sub = bnd[bnd['layer'] == ln]
        ax_A.plot(sub['sigma'], sub['auc_hspec'], 'o-', color=colors_layer[i], label=ln, lw=1.5, ms=4)
    ax_A.plot(sub_all['sigma'], sub_all['auc_hspec'], 'k--', lw=2, label='all')
    ax_A.axhline(0.5, color='gray', ls=':', alpha=0.5)
    ax_A.set_xlabel('$\\sigma$'); ax_A.set_ylabel('ROC AUC')
    ax_A.text(0.5, 1.02, '(b)', transform=ax_A.transAxes, fontsize=11, ha='center', va='bottom')
    ax_A.legend(fontsize=6, loc='best'); ax_A.set_ylim(0.4, 0.95); ax_A.grid(True, alpha=0.3)

    # ═══ Panel B: AUC heatmap (layer x sigma) ═══
    layer_names = [ld[0] for ld in LAYER_DEFS]
    auc_matrix = np.full((len(LAYER_DEFS), len(SIGMAS)), np.nan)
    for i, (ln, _, _) in enumerate(LAYER_DEFS):
        for j, sigma in enumerate(SIGMAS):
            row = bnd[(bnd['layer'] == ln) & (bnd['sigma'] == sigma)]
            if len(row) > 0:
                auc_matrix[i, j] = row['auc_hspec'].values[0]
    im = ax_B.imshow(auc_matrix, aspect='auto', cmap='RdYlGn', vmin=0.45, vmax=0.85)
    ax_B.set_xticks(range(len(SIGMAS))); ax_B.set_xticklabels([f'{s:.1f}' for s in SIGMAS], fontsize=7)
    ax_B.set_yticks(range(len(LAYER_DEFS))); ax_B.set_yticklabels(layer_names, fontsize=8)
    ax_B.set_xlabel('$\\sigma$'); ax_B.set_ylabel('Boundary layer')
    ax_B.text(0.5, 1.02, '(c)', transform=ax_B.transAxes, fontsize=11, ha='center', va='bottom')
    plt.colorbar(im, ax=ax_B, label='AUC', shrink=0.8)
    for i in range(auc_matrix.shape[0]):
        for j in range(auc_matrix.shape[1]):
            v = auc_matrix[i, j]
            if not np.isnan(v):
                ax_B.text(j, i, f'{v:.3f}', ha='center', va='center', fontsize=5,
                          color='black' if 0.55 < v < 0.75 else 'white')

    # ═══ Panel C: d_bnd distribution ═══
    max_d = min(int(dbnd_all.max()), 30)
    bins_c = np.arange(0, max_d + 2) - 0.5
    ax_C.hist(dbnd_all[is_helix], bins=bins_c, alpha=0.6, label='Helix', color='tab:red', density=True)
    ax_C.hist(dbnd_all[~is_helix], bins=bins_c, alpha=0.6, label='Non-helix', color='tab:blue', density=True)
    ax_C.set_xlabel('$d_{bnd}$'); ax_C.set_ylabel('Density')
    ax_C.text(0.5, 1.02, '(d)', transform=ax_C.transAxes, fontsize=11, ha='center', va='bottom')
    ax_C.legend(fontsize=8); ax_C.set_xlim(-0.5, 25.5); ax_C.grid(True, alpha=0.3)

    # ═══ Panel D: Interior vs boundary AUC(sigma) ═══
    auc_E_val = bnd[(bnd['layer'] == 'all') & (bnd['sigma'] == SIGMAS[0])]['auc_E'].values[0]
    ax_D.plot(SIGMAS, interior_aucs, 'go-', label='Interior (d≥8)', lw=2)
    ax_D.plot(SIGMAS, boundary_aucs, 'rs-', label='Boundary (d=0)', lw=2)
    ax_D.plot(sub_all['sigma'].values, sub_all['auc_hspec'].values, 'k^--', label='Overall', lw=1.5)
    ax_D.axhline(auc_E_val, color='orange', ls=':', lw=1.5, label=f'E[n] ({auc_E_val:.3f})')
    ax_D.axhline(0.5, color='gray', ls=':', alpha=0.5)
    ax_D.set_xlabel('$\\sigma$'); ax_D.set_ylabel('ROC AUC')
    ax_D.text(0.5, 1.02, '(e)', transform=ax_D.transAxes, fontsize=11, ha='center', va='bottom')
    ax_D.legend(fontsize=7); ax_D.set_ylim(0.4, 0.95); ax_D.grid(True, alpha=0.3)

    out = os.path.join(BASE, 'figures', 'figure3.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=600, bbox_inches='tight'); plt.close(fig)
    print(f'\nSaved: {out}')


if __name__ == '__main__':
    main()