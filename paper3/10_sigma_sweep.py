#!/usr/bin/env python3
"""
10_sigma_sweep.py
=================
Fine-grained σ sweep for spectral entropy H_spec: compute AUC(σ) and
H_helix_mean(σ), identify optimal σ*, plot J(σ) curve.

Input:
  - 3.0/data/dataset_index.csv
  - 3.0/data/geometry/{pdb}_{chain}.npz  (keys: V_re, E)
  - 3.0/data/dssp/{pdb}_{chain}.npy
  - 3.0/data/hspec_sigma{3,4,5,6,7,8}.npz  (pre-computed, reused)

Output:
  - 3.0/data/hspec_sigma{1.5,2.0,2.5,3.5}.npz  (newly computed)
  - 3.0/data/sigma_sweep_results.csv  (σ, AUC_full, AUC_paper1, H_helix_mean, ...)
  - 3.0/figures/J_sigma_sweep.png  (dual y-axis: AUC + H_helix_mean vs σ)

σ grid: {1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0}
"""

import numpy as np
from scipy.signal import stft as scipy_stft
from scipy.interpolate import CubicSpline
from sklearn.metrics import roc_auc_score, roc_curve
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import time

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, 'data')
FIG_DIR = os.path.join(BASE, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

# Full σ grid (fine-grained)
SIGMAS_ALL = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0]
# Already computed integer σ values
SIGMAS_EXISTING = {3, 4, 5, 6, 7, 8}

# ============================================================
# STFT / spectral entropy (self-contained, from 08_batch)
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


# ============================================================
# Data loading
# ============================================================

def load_chain_data(data_dir):
    """Load dataset index and return list of (chain_tag, V_re_aligned, E_aligned, ss_aligned)."""
    idx = pd.read_csv(os.path.join(data_dir, 'dataset_index.csv'))
    chain_data = []
    for _, row in idx.iterrows():
        tag = f"{row.pdb_id}_{row.chain_id}"
        geo_path = os.path.join(data_dir, row.geometry_file)
        dssp_path = os.path.join(data_dir, row.dssp_file)
        if not os.path.exists(geo_path) or not os.path.exists(dssp_path):
            continue
        geo = np.load(geo_path)
        V_re = geo['V_re']
        E = geo['E']
        ss = np.load(dssp_path, allow_pickle=True)
        N = len(geo['kappa']) + 4  # total Cα count
        ss_aligned = ss[2:N-2]
        L = len(V_re)
        ss_aligned = ss_aligned[:L]
        if len(ss_aligned) < L:
            ss_aligned = np.concatenate([ss_aligned, np.array(['C'] * (L - len(ss_aligned)))])
        chain_data.append((tag, V_re, E, ss_aligned, bool(row.is_in_paper1_856)))
    return chain_data


def batch_compute_hspec(chain_data, sigma):
    """Compute H_spec for all chains at given σ, return concatenated arrays."""
    all_hspec = []
    all_labels = []
    all_E = []
    all_chains = []
    for tag, V_re, E, ss, _ in chain_data:
        hspec = compute_hspec_for_chain(V_re, sigma)
        all_hspec.append(hspec)
        all_labels.append(ss)
        all_E.append(E)
        all_chains.append(np.array([tag] * len(V_re)))
    return (np.concatenate(all_hspec), np.concatenate(all_labels),
            np.concatenate(all_E), np.concatenate(all_chains))


def load_existing_npz(sigma):
    """Load pre-computed hspec npz for integer σ."""
    path = os.path.join(DATA_DIR, f'hspec_sigma{sigma}.npz')
    d = np.load(path, allow_pickle=True)
    return d['hspec_all'], d['labels_all'], d['E_all'], d['chain_ids']


# ============================================================
# ROC AUC computation
# ============================================================

def compute_auc(scores, labels, mask=None):
    """ROC AUC with NaN handling. Score convention: higher = more helical."""
    if mask is not None:
        scores, labels = scores[mask], labels[mask]
    valid = ~np.isnan(scores)
    scores, labels = scores[valid], labels[valid]
    if len(labels) == 0 or labels.sum() == 0 or labels.sum() == len(labels):
        return np.nan, 0
    return roc_auc_score(labels, scores), len(labels)


def compute_youden_j(scores, labels, mask=None):
    """Compute max Youden's J = max(TPR - FPR) for the given scores."""
    if mask is not None:
        scores, labels = scores[mask], labels[mask]
    valid = ~np.isnan(scores)
    scores, labels = scores[valid], labels[valid]
    if len(labels) == 0 or labels.sum() == 0 or labels.sum() == len(labels):
        return np.nan
    fpr, tpr, _ = roc_curve(labels, scores)
    return np.max(tpr - fpr)


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 70)
    print("σ SWEEP: Fine-grained spectral entropy AUC optimization")
    print("=" * 70)

    # Load chain data for new σ computation
    print("\nLoading chain data...")
    t0 = time.time()
    chain_data = load_chain_data(DATA_DIR)
    n_chains = len(chain_data)
    print(f"  Loaded {n_chains} chains ({time.time()-t0:.1f}s)")

    # Build paper1 mask from chain_data
    paper1_tags = set(tag for tag, _, _, _, is_p1 in chain_data if is_p1)

    # Results storage
    results = []

    for sigma in SIGMAS_ALL:
        print(f"\n--- σ = {sigma} ---")

        # Check if integer σ with existing npz
        sigma_int = int(sigma) if sigma == int(sigma) else None
        if sigma_int is not None and sigma_int in SIGMAS_EXISTING:
            print(f"  Loading pre-computed hspec_sigma{sigma_int}.npz")
            hspec_all, labels_all, E_all, chain_ids = load_existing_npz(sigma_int)
        else:
            print(f"  Computing H_spec for σ={sigma}...")
            t1 = time.time()
            hspec_all, labels_all, E_all, chain_ids = batch_compute_hspec(chain_data, sigma)
            elapsed = time.time() - t1
            print(f"  Computed in {elapsed:.1f}s")

            # Save new npz
            out_path = os.path.join(DATA_DIR, f'hspec_sigma{sigma}.npz')
            np.savez_compressed(
                out_path,
                hspec_all=hspec_all, labels_all=labels_all,
                E_all=E_all, chain_ids=chain_ids
            )
            print(f"  Saved: {out_path}")

        # Binary labels
        binary = (labels_all == 'H').astype(int)

        # Paper1 mask
        p1_mask = np.array([c in paper1_tags for c in chain_ids])

        # Scores: -H_spec (lower entropy = more helical)
        scores_hspec = -hspec_all.astype(float)

        # AUC
        auc_full, n_full = compute_auc(scores_hspec, binary)
        auc_p1, n_p1 = compute_auc(scores_hspec, binary, mask=p1_mask)

        # Youden's J
        j_full = compute_youden_j(scores_hspec, binary)
        j_p1 = compute_youden_j(scores_hspec, binary, mask=p1_mask)

        # H_helix_mean
        valid = ~np.isnan(hspec_all)
        h_mask = (labels_all == 'H') & valid
        e_mask = (labels_all == 'E') & valid
        c_mask = (labels_all == 'C') & valid
        h_helix_mean = hspec_all[h_mask].mean() if h_mask.sum() > 0 else np.nan
        h_sheet_mean = hspec_all[e_mask].mean() if e_mask.sum() > 0 else np.nan
        h_coil_mean = hspec_all[c_mask].mean() if c_mask.sum() > 0 else np.nan
        nan_frac = (~valid).sum() / len(hspec_all)

        print(f"  AUC (full):    {auc_full:.4f}  (n={n_full})")
        print(f"  AUC (Paper1):  {auc_p1:.4f}  (n={n_p1})")
        print(f"  Youden J (full): {j_full:.4f}")
        print(f"  H_mean: H={h_helix_mean:.4f}, E={h_sheet_mean:.4f}, C={h_coil_mean:.4f}")
        print(f"  NaN fraction: {nan_frac:.3f}")

        results.append({
            'sigma': sigma,
            'auc_full': auc_full,
            'auc_paper1': auc_p1,
            'youden_j_full': j_full,
            'youden_j_paper1': j_p1,
            'h_helix_mean': h_helix_mean,
            'h_sheet_mean': h_sheet_mean,
            'h_coil_mean': h_coil_mean,
            'nan_fraction': nan_frac,
            'n_valid_full': n_full,
            'n_valid_paper1': n_p1,
        })

    # --- E[n] baseline ---
    print("\n--- E[n] baseline ---")
    _, labels_base, E_base, chains_base = load_existing_npz(3)
    binary_base = (labels_base == 'H').astype(int)
    p1_mask_base = np.array([c in paper1_tags for c in chains_base])
    scores_E = -E_base.astype(float)
    auc_E_full, _ = compute_auc(scores_E, binary_base)
    auc_E_p1, _ = compute_auc(scores_E, binary_base, mask=p1_mask_base)
    j_E_full = compute_youden_j(scores_E, binary_base)
    print(f"  E[n] AUC (full):   {auc_E_full:.4f}")
    print(f"  E[n] AUC (Paper1): {auc_E_p1:.4f}")
    print(f"  E[n] Youden J:     {j_E_full:.4f}")

    # --- Save results CSV ---
    df = pd.DataFrame(results)
    csv_path = os.path.join(DATA_DIR, 'sigma_sweep_results.csv')
    df.to_csv(csv_path, index=False, float_format='%.6f')
    print(f"\nResults saved: {csv_path}")

    # --- Find σ* ---
    best_idx = df['auc_full'].idxmax()
    sigma_star = df.loc[best_idx, 'sigma']
    auc_star = df.loc[best_idx, 'auc_full']
    print(f"\nσ* = {sigma_star} (AUC = {auc_star:.4f})")

    # --- Cubic spline interpolation for continuous optimum ---
    sigmas_arr = df['sigma'].values
    aucs_arr = df['auc_full'].values
    valid_mask = ~np.isnan(aucs_arr)
    if valid_mask.sum() >= 4:
        cs = CubicSpline(sigmas_arr[valid_mask], aucs_arr[valid_mask])
        sigma_fine = np.linspace(sigmas_arr[valid_mask].min(),
                                 sigmas_arr[valid_mask].max(), 500)
        auc_fine = cs(sigma_fine)
        sigma_star_cont = sigma_fine[np.argmax(auc_fine)]
        auc_star_cont = auc_fine.max()
        print(f"σ* (spline interpolation) = {sigma_star_cont:.2f} (AUC = {auc_star_cont:.4f})")
    else:
        sigma_fine, auc_fine = None, None
        sigma_star_cont = sigma_star

    # ============================================================
    # Plot: dual y-axis — AUC(σ) + H_helix_mean(σ)
    # ============================================================
    fig, ax1 = plt.subplots(figsize=(8, 5))

    color_auc = '#2166ac'
    color_hmean = '#b2182b'

    # Left y-axis: AUC
    ax1.set_xlabel('Window width σ (residues)', fontsize=12)
    ax1.set_ylabel('ROC AUC (helix detection)', fontsize=12, color=color_auc)

    # AUC full dataset
    ax1.plot(df['sigma'], df['auc_full'], 'o-', color=color_auc, lw=2,
             markersize=7, label='AUC (full dataset)', zorder=5)
    # AUC Paper1 subset
    ax1.plot(df['sigma'], df['auc_paper1'], 's--', color=color_auc, lw=1.5,
             markersize=5, alpha=0.6, label='AUC (Paper1-852)')

    # Spline interpolation
    if sigma_fine is not None:
        ax1.plot(sigma_fine, auc_fine, '-', color=color_auc, lw=1, alpha=0.3)

    # E[n] baseline
    ax1.axhline(auc_E_full, color='gray', ls=':', lw=1.5, alpha=0.8,
                label=f'E[n] baseline AUC={auc_E_full:.3f}')
    ax1.axhline(0.5, color='lightgray', ls='--', lw=1, alpha=0.5)

    # Mark σ*
    ax1.axvline(sigma_star, color=color_auc, ls='--', lw=1, alpha=0.4)
    ax1.annotate(f'σ*={sigma_star}',
                 xy=(sigma_star, auc_star), xytext=(sigma_star + 0.5, auc_star + 0.02),
                 fontsize=10, color=color_auc,
                 arrowprops=dict(arrowstyle='->', color=color_auc, lw=1.2))

    ax1.tick_params(axis='y', labelcolor=color_auc)
    ax1.set_xlim(1.0, 8.5)
    ax1.set_ylim(0.35, 0.85)

    # Right y-axis: H_helix_mean
    ax2 = ax1.twinx()
    ax2.set_ylabel('Mean H_spec (helix residues)', fontsize=12, color=color_hmean)
    ax2.plot(df['sigma'], df['h_helix_mean'], '^-', color=color_hmean, lw=2,
             markersize=6, label='H_helix_mean')
    ax2.plot(df['sigma'], df['h_coil_mean'], 'v-', color=color_hmean, lw=1.2,
             markersize=4, alpha=0.5, label='H_coil_mean')
    ax2.tick_params(axis='y', labelcolor=color_hmean)
    ax2.set_ylim(0.2, 0.6)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               fontsize=8, loc='center right', framealpha=0.9)

    ax1.set_title('Spectral Entropy AUC vs Window Width σ', fontsize=13)
    fig.tight_layout()

    out_fig = os.path.join(FIG_DIR, 'J_sigma_sweep.png')
    fig.savefig(out_fig, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(f"\nFigure saved: {out_fig}")

    # ============================================================
    # Summary table
    # ============================================================
    print("\n" + "=" * 90)
    print(f"{'σ':>5} | {'AUC_full':>9} | {'AUC_P1':>9} | {'J_full':>7} | "
          f"{'H_helix':>8} | {'H_sheet':>8} | {'H_coil':>8} | {'NaN%':>6}")
    print("-" * 90)
    for _, r in df.iterrows():
        print(f"{r['sigma']:5.1f} | {r['auc_full']:9.4f} | {r['auc_paper1']:9.4f} | "
              f"{r['youden_j_full']:7.4f} | {r['h_helix_mean']:8.4f} | "
              f"{r['h_sheet_mean']:8.4f} | {r['h_coil_mean']:8.4f} | "
              f"{r['nan_fraction']*100:5.1f}%")
    print("-" * 90)
    print(f"E[n] baseline: AUC_full={auc_E_full:.4f}, AUC_P1={auc_E_p1:.4f}, J={j_E_full:.4f}")
    print(f"σ* = {sigma_star} (discrete), σ* ≈ {sigma_star_cont:.2f} (spline)")
    delta = auc_star - auc_E_full
    print(f"ΔAUC(σ* vs E[n]) = {delta:+.4f}")
    print("=" * 90)


if __name__ == '__main__':
    main()
