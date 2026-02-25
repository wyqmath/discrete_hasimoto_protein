#!/usr/bin/env python3
"""
13_hspec_vs_E_correlation.py
==============================
Residue-level correlation analysis between spectral entropy H_spec(σ*=1.5)
and integrability error E[n].

Input:
  - 3.0/data/hspec_sigma1.5.npz  (keys: hspec_all, labels_all, E_all, chain_ids)

Output:
  - 3.0/figures/hspec_vs_E_correlation.png  — 4-panel figure:
      (a) Scatter density plot of H_spec vs E (all residues)
      (b) Scatter density by SS type (H/E/C)
      (c) Per-chain Spearman ρ distribution histogram
      (d) Per-chain Spearman ρ vs chain length
  - Console: summary statistics
"""

import numpy as np
from scipy.stats import spearmanr, pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import os

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, 'data')
FIG_DIR = os.path.join(BASE, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

SIGMA_STAR = 1.5


def main():
    # --- Load data ---
    path = os.path.join(DATA_DIR, f'hspec_sigma{SIGMA_STAR}.npz')
    d = np.load(path, allow_pickle=True)
    hspec = d['hspec_all'].astype(float)
    E_all = d['E_all'].astype(float)
    labels = d['labels_all']
    chain_ids = d['chain_ids']

    # Remove NaN
    valid = ~(np.isnan(hspec) | np.isnan(E_all))
    hspec, E_all, labels, chain_ids = hspec[valid], E_all[valid], labels[valid], chain_ids[valid]
    print(f"Total valid residues: {len(hspec)}")

    # --- Global correlation ---
    rho_global, p_global = spearmanr(hspec, E_all)
    r_global, pr_global = pearsonr(hspec, E_all)
    print(f"\nGlobal Spearman ρ = {rho_global:.4f}  (p = {p_global:.2e})")
    print(f"Global Pearson  r = {r_global:.4f}  (p = {pr_global:.2e})")

    # --- Per-SS-type correlation ---
    for ss in ['H', 'E', 'C']:
        mask = labels == ss
        rho_ss, p_ss = spearmanr(hspec[mask], E_all[mask])
        print(f"  {ss}: Spearman ρ = {rho_ss:.4f}  (n={mask.sum():,})")

    # --- Per-chain Spearman correlation ---
    unique_chains = np.unique(chain_ids)
    chain_rhos = []
    chain_lengths = []
    chain_helix_fracs = []
    for cid in unique_chains:
        mask = chain_ids == cid
        h_c = hspec[mask]
        e_c = E_all[mask]
        l_c = labels[mask]
        if len(h_c) < 5:
            continue
        # Check for constant arrays
        if np.std(h_c) < 1e-12 or np.std(e_c) < 1e-12:
            continue
        rho_c, _ = spearmanr(h_c, e_c)
        if np.isnan(rho_c):
            continue
        chain_rhos.append(rho_c)
        chain_lengths.append(len(h_c))
        chain_helix_fracs.append(np.mean(l_c == 'H'))

    chain_rhos = np.array(chain_rhos)
    chain_lengths = np.array(chain_lengths)
    chain_helix_fracs = np.array(chain_helix_fracs)

    print(f"\nPer-chain Spearman ρ (n={len(chain_rhos)} chains):")
    print(f"  Mean  = {chain_rhos.mean():.4f}")
    print(f"  Median= {np.median(chain_rhos):.4f}")
    print(f"  Std   = {chain_rhos.std():.4f}")
    print(f"  [Q1, Q3] = [{np.percentile(chain_rhos, 25):.4f}, {np.percentile(chain_rhos, 75):.4f}]")
    print(f"  Fraction ρ > 0: {(chain_rhos > 0).mean():.3f}")
    print(f"  Fraction ρ > 0.3: {(chain_rhos > 0.3).mean():.3f}")
    print(f"  Fraction ρ > 0.5: {(chain_rhos > 0.5).mean():.3f}")

    # --- Plot ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))

    # (a) Scatter density — all residues
    ax = axes[0, 0]
    # Use 2D histogram for density
    h, xedges, yedges = np.histogram2d(E_all, hspec, bins=200)
    ax.pcolormesh(xedges, yedges, h.T, cmap='viridis', norm=LogNorm(vmin=1), rasterized=True)
    ax.set_xlabel('E[n] (integrability error)', fontsize=11)
    ax.set_ylabel(f'H_spec (σ={SIGMA_STAR})', fontsize=11)
    ax.set_title(f'(a) Residue-level density  (n={len(hspec):,})', fontsize=12)
    stats_txt = f'Spearman ρ = {rho_global:.3f}\nPearson r = {r_global:.3f}'
    ax.text(0.97, 0.03, stats_txt, transform=ax.transAxes, fontsize=9,
            va='bottom', ha='right', family='monospace',
            bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.85))

    # (b) Scatter by SS type (subsampled for visibility)
    ax = axes[0, 1]
    rng = np.random.default_rng(42)
    n_sub = 8000
    colors_ss = {'C': '#999999', 'E': '#b2182b', 'H': '#2166ac'}
    labels_ss = {'C': 'Coil', 'E': 'Sheet', 'H': 'Helix'}
    for ss in ['C', 'E', 'H']:  # draw H last so it's on top
        mask = labels == ss
        idx = rng.choice(mask.sum(), size=min(n_sub, mask.sum()), replace=False)
        ax.scatter(E_all[mask][idx], hspec[mask][idx], s=1, alpha=0.25,
                   color=colors_ss[ss], label=labels_ss[ss], rasterized=True)
    ax.set_xlabel('E[n]', fontsize=11)
    ax.set_ylabel(f'H_spec (σ={SIGMA_STAR})', fontsize=11)
    ax.set_title('(b) By secondary structure (subsampled)', fontsize=12)
    ax.legend(fontsize=9, markerscale=5, loc='lower right')

    # (c) Per-chain Spearman ρ histogram
    ax = axes[1, 0]
    bins_rho = np.linspace(-0.6, 1.0, 50)
    ax.hist(chain_rhos, bins=bins_rho, color='steelblue', edgecolor='white', alpha=0.8)
    ax.axvline(np.median(chain_rhos), color='red', ls='--', lw=1.5,
               label=f'Median = {np.median(chain_rhos):.3f}')
    ax.axvline(0, color='black', ls=':', lw=1)
    ax.set_xlabel('Spearman ρ (per chain)', fontsize=11)
    ax.set_ylabel('Count', fontsize=11)
    ax.set_title(f'(c) Per-chain Spearman ρ distribution (n={len(chain_rhos)})', fontsize=12)
    ax.legend(fontsize=10)
    stats_txt2 = (f'Mean = {chain_rhos.mean():.3f}\n'
                  f'Std = {chain_rhos.std():.3f}\n'
                  f'ρ>0: {(chain_rhos > 0).mean():.1%}')
    ax.text(0.03, 0.97, stats_txt2, transform=ax.transAxes, fontsize=9,
            va='top', ha='left', family='monospace',
            bbox=dict(boxstyle='round,pad=0.3', fc='wheat', alpha=0.8))

    # (d) Per-chain ρ vs helix fraction
    ax = axes[1, 1]
    sc = ax.scatter(chain_helix_fracs, chain_rhos, s=8, alpha=0.4,
                    c=chain_lengths, cmap='plasma', edgecolors='none', rasterized=True)
    cbar = plt.colorbar(sc, ax=ax, shrink=0.8)
    cbar.set_label('Chain length (residues)', fontsize=10)
    ax.axhline(0, color='black', ls=':', lw=1)
    ax.set_xlabel('Helix fraction', fontsize=11)
    ax.set_ylabel('Spearman ρ', fontsize=11)
    ax.set_title('(d) Per-chain ρ vs helix fraction', fontsize=12)
    # Correlation between helix_frac and rho
    rho_hf, _ = spearmanr(chain_helix_fracs, chain_rhos)
    ax.text(0.03, 0.03, f'ρ(helix_frac, ρ_chain) = {rho_hf:.3f}',
            transform=ax.transAxes, fontsize=9, va='bottom', ha='left',
            family='monospace', bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.85))

    plt.suptitle(f'Spectral Entropy vs Integrability Error Correlation (σ*={SIGMA_STAR})',
                 fontsize=14, y=1.01)
    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, 'hspec_vs_E_correlation.png')
    plt.savefig(out_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {out_path}")


if __name__ == '__main__':
    main()
