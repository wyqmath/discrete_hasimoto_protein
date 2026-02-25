#!/usr/bin/env python3
"""
15_helical_peptide_analysis.py
===============================
Compute H_spec(σ*=1.5) and E[n] for the extended helical peptide set (251 chains),
then compute per-chain Spearman correlation between H_spec and E.

Input:
  - 3.0/data/helical_peptides_index.csv  (251 chains)
  - 3.0/data/hspec_sigma1.5.npz  (pre-computed for 1986 main-dataset chains)
  - 3.0/data/geometry/{pdb}_{chain}.npz  (keys: V_re, E, kappa)
  - 3.0/data/dssp/{pdb}_{chain}.npy

Output:
  - 3.0/data/helical_peptide_hspec.csv  (per-chain: tag, length, helix_frac,
        spearman_rho, mean_hspec, mean_E, is_in_paper2_50, source)
  - 3.0/figures/helical_peptide_hspec.png  (4-panel figure)
  - Console: summary statistics
"""

import numpy as np
from scipy.signal import stft as scipy_stft
from scipy.stats import spearmanr
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, 'data')
FIG_DIR = os.path.join(BASE, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

SIGMA_STAR = 1.5

# ============================================================
# STFT / spectral entropy (self-contained)
# ============================================================

def compute_stft(V_re, sigma):
    """Compute STFT of V_re using a Gaussian window."""
    nperseg = int(round(6 * sigma))
    if nperseg % 2 == 0:
        nperseg += 1
    if nperseg > len(V_re):
        nperseg = len(V_re) if len(V_re) % 2 == 1 else len(V_re) - 1
    if nperseg < 3:
        nperseg = 3
    noverlap = nperseg - 1
    freqs, times, Zxx = scipy_stft(
        V_re, fs=1.0,
        window=('gaussian', sigma),
        nperseg=nperseg, noverlap=noverlap,
        boundary=None, padded=False
    )
    Sxx = np.abs(Zxx) ** 2
    return freqs, times, Sxx


def compute_spectral_entropy(Sxx):
    """Normalized Shannon entropy of power spectrum, per time bin."""
    K, T = Sxx.shape
    H_spec = np.full(T, np.nan)
    log_K = np.log(K)
    if log_K == 0:
        return H_spec
    for t in range(T):
        col = Sxx[:, t]
        total = col.sum()
        if total <= 0:
            continue
        p = col / total
        mask = p > 0
        H = -np.sum(p[mask] * np.log(p[mask]))
        H_spec[t] = H / log_K
    return H_spec


def align_hspec_to_signal(times, H_spec, L):
    """Align H_spec to original signal indices [0, L-1] via nearest-neighbor."""
    H_aligned = np.full(L, np.nan)
    if len(times) == 0:
        return H_aligned
    for i in range(L):
        j = np.argmin(np.abs(times - i))
        H_aligned[i] = H_spec[j]
    return H_aligned


def compute_hspec_for_chain(V_re, sigma):
    """Compute aligned H_spec for one chain's V_re signal."""
    L = len(V_re)
    if L < 3:
        return np.full(L, np.nan)
    freqs, times, Sxx = compute_stft(V_re, sigma)
    H_spec = compute_spectral_entropy(Sxx)
    return align_hspec_to_signal(times, H_spec, L)


def get_aligned_ss(geo, dssp):
    """Align DSSP labels to V_re indices: ss[2:N-2] where N = len(kappa)+4."""
    N = len(geo['kappa']) + 4
    ss = dssp[2:N-2]
    L = len(geo['V_re'])
    if len(ss) < L:
        ss = np.concatenate([ss, np.array(['C'] * (L - len(ss)))])
    return ss[:L]


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 70)
    print("HELICAL PEPTIDE ANALYSIS: H_spec(σ*=1.5) vs E[n]")
    print("=" * 70)

    # Load helical peptides index
    hp_df = pd.read_csv(os.path.join(DATA_DIR, 'helical_peptides_index.csv'))
    print(f"Helical peptides: {len(hp_df)} chains")

    # Load pre-computed main-dataset H_spec
    npz = np.load(os.path.join(DATA_DIR, f'hspec_sigma{SIGMA_STAR}.npz'), allow_pickle=True)
    npz_hspec = npz['hspec_all'].astype(float)
    npz_E = npz['E_all'].astype(float)
    npz_labels = npz['labels_all']
    npz_chains = npz['chain_ids']

    # Build per-chain index into the npz
    npz_chain_set = set(np.unique(npz_chains))
    # Build start/end indices for each chain in npz
    chain_starts = {}
    prev_chain = None
    for i, c in enumerate(npz_chains):
        if c != prev_chain:
            if prev_chain is not None:
                chain_starts[prev_chain] = (chain_starts[prev_chain], i)
            chain_starts[c] = i
            prev_chain = c
    if prev_chain is not None:
        chain_starts[prev_chain] = (chain_starts[prev_chain], len(npz_chains))

    # Process each helical peptide
    results = []
    n_from_npz = 0
    n_fresh = 0
    n_failed = 0

    for _, row in hp_df.iterrows():
        tag = row.chain_tag
        geo_path = os.path.join(DATA_DIR, row.geometry_file)
        dssp_path = os.path.join(DATA_DIR, row.dssp_file)

        if not os.path.exists(geo_path) or not os.path.exists(dssp_path):
            n_failed += 1
            continue

        geo = np.load(geo_path)
        dssp = np.load(dssp_path, allow_pickle=True)
        V_re = geo['V_re']
        E = geo['E']
        ss = get_aligned_ss(geo, dssp)
        L = len(V_re)

        # Get H_spec: from npz if available, else compute fresh
        if tag in npz_chain_set and tag in chain_starts:
            start, end = chain_starts[tag]
            hspec = npz_hspec[start:end]
            # Verify length match
            if len(hspec) != L:
                hspec = compute_hspec_for_chain(V_re, SIGMA_STAR)
                n_fresh += 1
            else:
                n_from_npz += 1
        else:
            hspec = compute_hspec_for_chain(V_re, SIGMA_STAR)
            n_fresh += 1

        # Compute per-chain Spearman correlation
        valid = ~(np.isnan(hspec) | np.isnan(E))
        n_valid = valid.sum()
        if n_valid >= 5 and np.std(hspec[valid]) > 1e-12 and np.std(E[valid]) > 1e-12:
            rho, p_val = spearmanr(hspec[valid], E[valid])
        else:
            rho = np.nan
            p_val = np.nan

        # Helix fraction from DSSP (aligned region)
        helix_frac_dssp = (ss == 'H').sum() / len(ss) if len(ss) > 0 else 0.0

        results.append({
            'chain_tag': tag,
            'length': row.length,
            'n_residues_Vre': L,
            'helix_fraction': helix_frac_dssp,
            'is_in_paper2_50': int(row.is_in_paper2_50),
            'source': row.source,
            'spearman_rho': rho,
            'spearman_p': p_val,
            'mean_hspec': np.nanmean(hspec),
            'std_hspec': np.nanstd(hspec),
            'mean_E': np.nanmean(E),
            'std_E': np.nanstd(E),
            'nan_frac_hspec': np.isnan(hspec).sum() / L,
        })

    res_df = pd.DataFrame(results)
    out_csv = os.path.join(DATA_DIR, 'helical_peptide_hspec.csv')
    res_df.to_csv(out_csv, index=False)

    print(f"\nData sources: {n_from_npz} from npz, {n_fresh} fresh-computed, {n_failed} failed")
    print(f"Results: {len(res_df)} chains saved to {out_csv}")

    # ---- Summary statistics ----
    valid_rho = res_df.dropna(subset=['spearman_rho'])
    print(f"\n{'='*50}")
    print("PER-CHAIN SPEARMAN ρ(H_spec, E) SUMMARY")
    print(f"{'='*50}")
    print(f"  Chains with valid ρ: {len(valid_rho)}/{len(res_df)}")
    print(f"  Mean  ρ = {valid_rho.spearman_rho.mean():.4f}")
    print(f"  Median ρ = {valid_rho.spearman_rho.median():.4f}")
    print(f"  Std   ρ = {valid_rho.spearman_rho.std():.4f}")
    print(f"  Min   ρ = {valid_rho.spearman_rho.min():.4f}")
    print(f"  Max   ρ = {valid_rho.spearman_rho.max():.4f}")
    print(f"  ρ > 0: {(valid_rho.spearman_rho > 0).sum()}/{len(valid_rho)} "
          f"({100*(valid_rho.spearman_rho > 0).mean():.1f}%)")
    print(f"  ρ > 0.3: {(valid_rho.spearman_rho > 0.3).sum()}/{len(valid_rho)} "
          f"({100*(valid_rho.spearman_rho > 0.3).mean():.1f}%)")

    # Paper2 subset
    p2 = valid_rho[valid_rho.is_in_paper2_50 == 1]
    if len(p2) > 0:
        print(f"\n  Paper2 50 subset ({len(p2)} chains):")
        print(f"    Mean  ρ = {p2.spearman_rho.mean():.4f}")
        print(f"    Median ρ = {p2.spearman_rho.median():.4f}")

    # CullPDB subset
    cp = valid_rho[valid_rho.source == 'cullpdb']
    if len(cp) > 0:
        print(f"\n  CullPDB subset ({len(cp)} chains):")
        print(f"    Mean  ρ = {cp.spearman_rho.mean():.4f}")
        print(f"    Median ρ = {cp.spearman_rho.median():.4f}")

    # Mean H_spec and E
    print(f"\n  Mean H_spec across chains: {res_df.mean_hspec.mean():.4f}")
    print(f"  Mean E across chains:     {res_df.mean_E.mean():.4f}")

    # ---- Figure: 4-panel ----
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # (a) Histogram of per-chain Spearman ρ
    ax = axes[0, 0]
    ax.hist(valid_rho.spearman_rho, bins=30, color='steelblue', edgecolor='white', alpha=0.8)
    ax.axvline(valid_rho.spearman_rho.median(), color='red', ls='--', lw=1.5,
               label=f'Median = {valid_rho.spearman_rho.median():.3f}')
    ax.set_xlabel('Spearman ρ(H_spec, E)')
    ax.set_ylabel('Count')
    ax.set_title('(a) Per-chain Spearman ρ distribution')
    ax.legend(fontsize=9)

    # (b) ρ vs helix fraction
    ax = axes[0, 1]
    colors = ['#e74c3c' if p2 else '#3498db' for p2 in valid_rho.is_in_paper2_50]
    ax.scatter(valid_rho.helix_fraction, valid_rho.spearman_rho,
               c=colors, s=20, alpha=0.6, edgecolors='none')
    ax.set_xlabel('Helix fraction (DSSP)')
    ax.set_ylabel('Spearman ρ(H_spec, E)')
    ax.set_title('(b) ρ vs helix fraction')
    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#e74c3c',
               markersize=7, label=f'Paper2 (n={len(p2)})'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#3498db',
               markersize=7, label=f'CullPDB (n={len(cp)})')
    ]
    ax.legend(handles=legend_elements, fontsize=9)

    # (c) Mean H_spec vs Mean E per chain
    ax = axes[1, 0]
    sc = ax.scatter(res_df.mean_E, res_df.mean_hspec,
                    c=res_df.helix_fraction, cmap='RdYlBu_r',
                    s=20, alpha=0.7, edgecolors='none')
    plt.colorbar(sc, ax=ax, label='Helix fraction')
    ax.set_xlabel('Mean E[n]')
    ax.set_ylabel('Mean H_spec')
    ax.set_title('(c) Mean H_spec vs Mean E per chain')

    # (d) ρ vs chain length (V_re residues)
    ax = axes[1, 1]
    ax.scatter(valid_rho.n_residues_Vre, valid_rho.spearman_rho,
               c='steelblue', s=20, alpha=0.6, edgecolors='none')
    ax.set_xlabel('Chain length (V_re residues)')
    ax.set_ylabel('Spearman ρ(H_spec, E)')
    ax.set_title('(d) ρ vs chain length')

    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, 'helical_peptide_hspec.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nFigure saved: {fig_path}")


if __name__ == '__main__':
    main()
