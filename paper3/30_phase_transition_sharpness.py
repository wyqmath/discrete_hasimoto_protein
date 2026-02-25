#!/usr/bin/env python3
"""
30_phase_transition_sharpness.py
=================================
Task L3.1: Define and compute time-frequency phase transition sharpness at
helix/non-helix boundaries.

Strategy:
  At each helix/non-helix boundary, the STFT spectrogram transitions from
  DC-dominated (helix) to broadband (non-helix). We quantify this transition
  using two complementary metrics computed from the spectral centroid profile:

  1. Spectral centroid f_c[n] = sum(f * P(f,n)) / sum(P(f,n))
     - In helix: f_c ≈ 0 (DC-dominated)
     - In non-helix: f_c > 0 (broadband)

  2. Sharpness metrics at each boundary:
     a) max_grad: max |Δf_c| in a ±W window around the boundary
     b) transition_width: number of residues for f_c to go from 20% to 80%
        of its full excursion (analogous to 10-90% rise time)

Input:
  - 3.0/data/dataset_index.csv
  - 3.0/data/geometry/{pdb}_{chain}.npz  (keys: V_re, E)
  - 3.0/data/dssp/{pdb}_{chain}.npy

Output:
  - 3.0/data/phase_transition_sharpness.npz
  - 3.0/data/phase_transition_sharpness.csv
  - 3.0/figures/phase_transition_sharpness.png
"""

import numpy as np
import pandas as pd
import os
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import stft as scipy_stft
from scipy.optimize import curve_fit

# ── Paths ──
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'data')
FIG  = os.path.join(BASE, 'figures')
os.makedirs(FIG, exist_ok=True)

# ── Parameters ──
SIGMA = 1.5          # optimal window width from sigma sweep
HALF_WIN = 10        # half-window for boundary profile extraction (±10 residues)

# ============================================================
# Core STFT functions (self-contained)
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


def compute_spectral_centroid(freqs, Sxx):
    """
    Compute spectral centroid at each time bin.

    f_c[t] = sum(f * P(f,t)) / sum(P(f,t))

    Returns 1D array of length T.
    """
    K, T = Sxx.shape
    f_c = np.full(T, np.nan)
    for t in range(T):
        col = Sxx[:, t]
        total = col.sum()
        if total <= 0:
            continue
        f_c[t] = np.dot(freqs, col) / total
    return f_c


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
        H_spec[t] = -np.sum(p[mask] * np.log(p[mask])) / log_K
    return H_spec


def align_to_signal(times, values, L):
    """Align STFT-computed values to original signal indices [0, L-1]."""
    aligned = np.full(L, np.nan)
    for i in range(L):
        idx = np.argmin(np.abs(times - i))
        if np.abs(times[idx] - i) <= 0.5:
            aligned[i] = values[idx]
    return aligned


# ============================================================
# Boundary detection and profile extraction
# ============================================================

def find_boundaries(is_H):
    """
    Find helix/non-helix boundary positions.
    A boundary at position i means is_H[i] != is_H[i+1].
    Returns list of (pos, direction) where direction is:
      'H->C' if helix ends at i (is_H[i]=True, is_H[i+1]=False)
      'C->H' if helix starts at i+1 (is_H[i]=False, is_H[i+1]=True)
    """
    boundaries = []
    for i in range(len(is_H) - 1):
        if is_H[i] and not is_H[i + 1]:
            boundaries.append((i, 'H->C'))
        elif not is_H[i] and is_H[i + 1]:
            boundaries.append((i, 'C->H'))
    return boundaries


def sigmoid(x, L, k, x0, b):
    """Sigmoid function: L / (1 + exp(-k*(x-x0))) + b"""
    return L / (1.0 + np.exp(-k * (x - x0))) + b


def measure_sharpness(profile, center_idx):
    """
    Measure transition sharpness from a spectral centroid (or entropy) profile
    centered around a boundary.

    Parameters
    ----------
    profile : 1D array (length 2*HALF_WIN+1)
        Spectral centroid values around the boundary.
    center_idx : int
        Index of the boundary within the profile.

    Returns
    -------
    dict with keys:
        max_grad : float
            Maximum absolute gradient near the boundary (within ±3 residues).
        transition_width : float
            Number of residues for 20%-80% excursion (NaN if fit fails).
        sigmoid_k : float
            Sigmoid steepness parameter (NaN if fit fails).
        left_mean : float
            Mean value on the left side (residues [-HALF_WIN, -3]).
        right_mean : float
            Mean value on the right side (residues [+3, +HALF_WIN]).
        excursion : float
            |right_mean - left_mean|
    """
    result = {
        'max_grad': np.nan,
        'transition_width': np.nan,
        'sigmoid_k': np.nan,
        'left_mean': np.nan,
        'right_mean': np.nan,
        'excursion': np.nan,
    }

    # Remove NaNs
    valid = ~np.isnan(profile)
    if valid.sum() < 5:
        return result

    W = len(profile)
    x = np.arange(W) - center_idx  # centered at 0

    # Left and right means (excluding ±2 around boundary)
    left_mask = valid & (x <= -3)
    right_mask = valid & (x >= 3)
    if left_mask.sum() < 2 or right_mask.sum() < 2:
        return result

    left_mean = np.nanmean(profile[left_mask])
    right_mean = np.nanmean(profile[right_mask])
    excursion = abs(right_mean - left_mean)
    result['left_mean'] = left_mean
    result['right_mean'] = right_mean
    result['excursion'] = excursion

    # Max gradient near boundary (±3 residues)
    grad = np.abs(np.diff(profile))
    grad_valid = np.full_like(grad, np.nan)
    for j in range(len(grad)):
        if valid[j] and valid[j + 1]:
            grad_valid[j] = grad[j]
    near_bnd = (np.arange(len(grad_valid)) >= center_idx - 3) & \
               (np.arange(len(grad_valid)) <= center_idx + 3)
    near_grad = grad_valid[near_bnd]
    if np.any(~np.isnan(near_grad)):
        result['max_grad'] = np.nanmax(near_grad)

    # Sigmoid fit for transition width
    if excursion < 1e-6:
        result['transition_width'] = np.nan
        result['sigmoid_k'] = np.nan
        return result

    xv = x[valid].astype(float)
    yv = profile[valid]

    # Initial guess
    L0 = right_mean - left_mean
    k0 = 1.0 if L0 > 0 else -1.0
    x0_0 = 0.0
    b0 = left_mean

    try:
        popt, _ = curve_fit(sigmoid, xv, yv, p0=[L0, k0, x0_0, b0],
                            maxfev=2000)
        L_fit, k_fit, x0_fit, b_fit = popt
        result['sigmoid_k'] = abs(k_fit)

        # Transition width: 20%-80% excursion
        # sigmoid(x) goes from b to b+L; 20% at x where sigmoid = b + 0.2*L
        # 0.2*L = L/(1+exp(-k*(x20-x0))) => exp(-k*(x20-x0)) = 4
        # x20 = x0 - ln(4)/k; x80 = x0 + ln(4)/k
        # width = x80 - x20 = 2*ln(4)/|k|
        if abs(k_fit) > 1e-4:
            result['transition_width'] = 2.0 * np.log(4.0) / abs(k_fit)
        else:
            result['transition_width'] = np.nan
    except (RuntimeError, ValueError, OverflowError):
        pass

    return result


# ============================================================
# Main
# ============================================================

def main():
    t0 = time.time()

    idx = pd.read_csv(os.path.join(DATA, 'dataset_index.csv'))
    print(f"Dataset: {len(idx)} chains")
    print(f"Parameters: sigma={SIGMA}, half_window={HALF_WIN}")

    # Collect boundary measurements
    records = []
    # Also collect averaged profiles for visualization
    profiles_HC = []  # H->C boundaries (spectral centroid)
    profiles_CH = []  # C->H boundaries
    profiles_HC_hspec = []  # H->C (spectral entropy)
    profiles_CH_hspec = []

    n_chains = 0
    n_boundaries = 0
    n_skipped_edge = 0

    for row_idx, row in idx.iterrows():
        chain_id = f"{row['pdb_id']}_{row['chain_id']}"

        # Load geometry
        geom_path = os.path.join(DATA, 'geometry', f'{chain_id}.npz')
        if not os.path.exists(geom_path):
            continue
        geom = np.load(geom_path)
        V_re = geom['V_re']
        E = geom['E']
        N_vr = len(V_re)

        # Load DSSP
        dssp_path = os.path.join(DATA, 'dssp', f'{chain_id}.npy')
        if not os.path.exists(dssp_path):
            continue
        ss_full = np.load(dssp_path, allow_pickle=True)
        ss_aligned = ss_full[2:2 + N_vr]
        if len(ss_aligned) != N_vr:
            min_len = min(len(ss_aligned), N_vr)
            ss_aligned = ss_aligned[:min_len]
            V_re = V_re[:min_len]
            E = E[:min_len]

        if len(V_re) < 2 * HALF_WIN + 5:
            continue

        # Compute STFT
        freqs, times, Sxx = compute_stft(V_re, SIGMA)
        f_c_raw = compute_spectral_centroid(freqs, Sxx)
        h_spec_raw = compute_spectral_entropy(Sxx)

        # Align to signal indices
        L = len(V_re)
        f_c = align_to_signal(times, f_c_raw, L)
        h_spec = align_to_signal(times, h_spec_raw, L)

        # Find boundaries
        is_H = (ss_aligned == 'H')
        boundaries = find_boundaries(is_H)

        n_chains += 1

        for bnd_pos, bnd_dir in boundaries:
            # Extract profile window [bnd_pos - HALF_WIN, bnd_pos + HALF_WIN]
            lo = bnd_pos - HALF_WIN
            hi = bnd_pos + HALF_WIN + 1  # inclusive

            if lo < 0 or hi > L:
                n_skipped_edge += 1
                continue

            profile_fc = f_c[lo:hi].copy()
            profile_hs = h_spec[lo:hi].copy()

            # For C->H boundaries, flip the profile so it always goes
            # from "helix side" to "non-helix side" (left=helix, right=non-helix)
            if bnd_dir == 'C->H':
                profile_fc = profile_fc[::-1]
                profile_hs = profile_hs[::-1]

            center = HALF_WIN  # boundary is at center of the window

            # Measure sharpness on spectral centroid
            sharp_fc = measure_sharpness(profile_fc, center)
            # Measure sharpness on spectral entropy
            sharp_hs = measure_sharpness(profile_hs, center)

            # Determine adjacent helix length
            if bnd_dir == 'H->C':
                # helix is on the left of boundary
                h_len = 0
                for j in range(bnd_pos, -1, -1):
                    if is_H[j]:
                        h_len += 1
                    else:
                        break
            else:
                # helix is on the right of boundary
                h_len = 0
                for j in range(bnd_pos + 1, L):
                    if is_H[j]:
                        h_len += 1
                    else:
                        break

            # Mean E[n] near boundary
            e_lo = max(0, bnd_pos - 2)
            e_hi = min(L, bnd_pos + 3)
            mean_E_bnd = np.nanmean(E[e_lo:e_hi])

            records.append({
                'chain_id': chain_id,
                'bnd_pos': bnd_pos,
                'bnd_dir': bnd_dir,
                'helix_len': h_len,
                'mean_E_bnd': mean_E_bnd,
                'fc_max_grad': sharp_fc['max_grad'],
                'fc_transition_width': sharp_fc['transition_width'],
                'fc_sigmoid_k': sharp_fc['sigmoid_k'],
                'fc_excursion': sharp_fc['excursion'],
                'fc_left_mean': sharp_fc['left_mean'],
                'fc_right_mean': sharp_fc['right_mean'],
                'hs_max_grad': sharp_hs['max_grad'],
                'hs_transition_width': sharp_hs['transition_width'],
                'hs_sigmoid_k': sharp_hs['sigmoid_k'],
                'hs_excursion': sharp_hs['excursion'],
            })

            # Collect profiles for averaging
            if not np.all(np.isnan(profile_fc)):
                if bnd_dir == 'H->C':
                    profiles_HC.append(profile_fc)
                    profiles_HC_hspec.append(profile_hs)
                else:
                    profiles_CH.append(profile_fc)
                    profiles_CH_hspec.append(profile_hs)

            n_boundaries += 1

        if (row_idx + 1) % 200 == 0:
            print(f"  Processed {row_idx+1}/{len(idx)} chains, "
                  f"{n_boundaries} boundaries so far...")

    print(f"\nDone: {n_chains} chains, {n_boundaries} boundaries "
          f"({n_skipped_edge} skipped at edges)")

    # ── Build DataFrame ──
    df = pd.DataFrame(records)
    df.to_csv(os.path.join(DATA, 'phase_transition_sharpness.csv'), index=False)
    print(f"Saved CSV: {len(df)} boundary records")

    # ── Summary statistics ──
    print("\n=== Spectral Centroid Sharpness ===")
    for col in ['fc_max_grad', 'fc_transition_width', 'fc_sigmoid_k', 'fc_excursion']:
        vals = df[col].dropna()
        print(f"  {col}: N={len(vals)}, "
              f"median={vals.median():.4f}, "
              f"mean={vals.mean():.4f}, "
              f"std={vals.std():.4f}, "
              f"Q25={vals.quantile(0.25):.4f}, "
              f"Q75={vals.quantile(0.75):.4f}")

    print("\n=== Spectral Entropy Sharpness ===")
    for col in ['hs_max_grad', 'hs_transition_width', 'hs_sigmoid_k', 'hs_excursion']:
        vals = df[col].dropna()
        print(f"  {col}: N={len(vals)}, "
              f"median={vals.median():.4f}, "
              f"mean={vals.mean():.4f}, "
              f"std={vals.std():.4f}, "
              f"Q25={vals.quantile(0.25):.4f}, "
              f"Q75={vals.quantile(0.75):.4f}")

    # ── Fraction with transition_width ≤ 2 residues ──
    tw_fc = df['fc_transition_width'].dropna()
    tw_hs = df['hs_transition_width'].dropna()
    for tw, name in [(tw_fc, 'f_c'), (tw_hs, 'H_spec')]:
        frac_1 = (tw <= 1).mean()
        frac_2 = (tw <= 2).mean()
        frac_3 = (tw <= 3).mean()
        print(f"\n  {name} transition_width: "
              f"≤1 res: {frac_1:.1%}, ≤2 res: {frac_2:.1%}, ≤3 res: {frac_3:.1%}")

    # ── Correlation with helix length ──
    valid = df[['helix_len', 'fc_transition_width']].dropna()
    if len(valid) > 10:
        from scipy.stats import spearmanr
        rho, p = spearmanr(valid['helix_len'], valid['fc_transition_width'])
        print(f"\n  Spearman(helix_len, fc_transition_width): rho={rho:.3f}, p={p:.2e}")

    # ── Save npz ──
    # Average profiles
    def stack_profiles(profiles):
        if len(profiles) == 0:
            return np.array([])
        arr = np.array(profiles)
        return arr

    np.savez_compressed(
        os.path.join(DATA, 'phase_transition_sharpness.npz'),
        profiles_HC_fc=stack_profiles(profiles_HC),
        profiles_CH_fc=stack_profiles(profiles_CH),
        profiles_HC_hspec=stack_profiles(profiles_HC_hspec),
        profiles_CH_hspec=stack_profiles(profiles_CH_hspec),
    )
    print(f"\nSaved npz: HC profiles {len(profiles_HC)}, CH profiles {len(profiles_CH)}")

    # ============================================================
    # Plotting
    # ============================================================
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    # --- Row 1: Average boundary profiles ---
    # (a) Average spectral centroid profile (all boundaries, oriented H-side left)
    ax = axes[0, 0]
    x_pos = np.arange(2 * HALF_WIN + 1) - HALF_WIN
    all_profiles = profiles_HC + profiles_CH  # all oriented: left=helix, right=non-helix
    if len(all_profiles) > 0:
        arr = np.array(all_profiles)
        mean_prof = np.nanmean(arr, axis=0)
        std_prof = np.nanstd(arr, axis=0)
        sem_prof = std_prof / np.sqrt(np.sum(~np.isnan(arr), axis=0).clip(1))
        ax.plot(x_pos, mean_prof, 'b-', lw=2)
        ax.fill_between(x_pos, mean_prof - 2*sem_prof, mean_prof + 2*sem_prof,
                         alpha=0.3, color='blue')
        ax.axvline(0, color='red', ls='--', lw=1, label='boundary')
        ax.axvspan(-HALF_WIN, 0, alpha=0.05, color='blue')
        ax.axvspan(0, HALF_WIN, alpha=0.05, color='gray')
    ax.set_xlabel('Residue offset from boundary')
    ax.set_ylabel('Spectral centroid $f_c$')
    ax.set_title(f'(a) Mean spectral centroid profile\n(N={len(all_profiles)} boundaries)')
    ax.legend(fontsize=8)
    ax.text(-HALF_WIN/2, ax.get_ylim()[1]*0.95, 'helix', ha='center', fontsize=9, color='blue')
    ax.text(HALF_WIN/2, ax.get_ylim()[1]*0.95, 'non-helix', ha='center', fontsize=9, color='gray')

    # (b) Average spectral entropy profile
    ax = axes[0, 1]
    all_hs_profiles = profiles_HC_hspec + profiles_CH_hspec
    if len(all_hs_profiles) > 0:
        arr = np.array(all_hs_profiles)
        mean_prof = np.nanmean(arr, axis=0)
        std_prof = np.nanstd(arr, axis=0)
        sem_prof = std_prof / np.sqrt(np.sum(~np.isnan(arr), axis=0).clip(1))
        ax.plot(x_pos, mean_prof, 'r-', lw=2)
        ax.fill_between(x_pos, mean_prof - 2*sem_prof, mean_prof + 2*sem_prof,
                         alpha=0.3, color='red')
        ax.axvline(0, color='red', ls='--', lw=1)
        ax.axvspan(-HALF_WIN, 0, alpha=0.05, color='blue')
        ax.axvspan(0, HALF_WIN, alpha=0.05, color='gray')
    ax.set_xlabel('Residue offset from boundary')
    ax.set_ylabel('Spectral entropy $H_{spec}$')
    ax.set_title(f'(b) Mean spectral entropy profile\n(N={len(all_hs_profiles)} boundaries)')

    # (c) Overlay: normalized profiles
    ax = axes[0, 2]
    if len(all_profiles) > 0 and len(all_hs_profiles) > 0:
        arr_fc = np.array(all_profiles)
        arr_hs = np.array(all_hs_profiles)
        mean_fc = np.nanmean(arr_fc, axis=0)
        mean_hs = np.nanmean(arr_hs, axis=0)
        # Normalize to [0, 1]
        fc_norm = (mean_fc - np.nanmin(mean_fc)) / (np.nanmax(mean_fc) - np.nanmin(mean_fc) + 1e-12)
        hs_norm = (mean_hs - np.nanmin(mean_hs)) / (np.nanmax(mean_hs) - np.nanmin(mean_hs) + 1e-12)
        ax.plot(x_pos, fc_norm, 'b-', lw=2, label='$f_c$ (centroid)')
        ax.plot(x_pos, hs_norm, 'r-', lw=2, label='$H_{spec}$ (entropy)')
        ax.axvline(0, color='red', ls='--', lw=1)
        ax.legend(fontsize=9)
    ax.set_xlabel('Residue offset from boundary')
    ax.set_ylabel('Normalized value')
    ax.set_title('(c) Normalized overlay')

    # --- Row 2: Sharpness distributions ---
    # (d) Histogram of transition width (spectral centroid)
    ax = axes[1, 0]
    tw = df['fc_transition_width'].dropna()
    tw_clipped = tw.clip(upper=15)
    ax.hist(tw_clipped, bins=50, color='steelblue', edgecolor='white', alpha=0.8)
    ax.axvline(tw.median(), color='red', ls='--', lw=2,
               label=f'median={tw.median():.2f} res')
    ax.axvline(2.0, color='orange', ls=':', lw=2, label='2 residues')
    ax.set_xlabel('Transition width (residues)')
    ax.set_ylabel('Count')
    ax.set_title(f'(d) $f_c$ transition width distribution\n'
                 f'(≤2 res: {(tw<=2).mean():.1%})')
    ax.legend(fontsize=8)

    # (e) Histogram of transition width (spectral entropy)
    ax = axes[1, 1]
    tw_hs = df['hs_transition_width'].dropna()
    tw_hs_clipped = tw_hs.clip(upper=15)
    ax.hist(tw_hs_clipped, bins=50, color='indianred', edgecolor='white', alpha=0.8)
    ax.axvline(tw_hs.median(), color='red', ls='--', lw=2,
               label=f'median={tw_hs.median():.2f} res')
    ax.axvline(2.0, color='orange', ls=':', lw=2, label='2 residues')
    ax.set_xlabel('Transition width (residues)')
    ax.set_ylabel('Count')
    ax.set_title(f'(e) $H_{{spec}}$ transition width distribution\n'
                 f'(≤2 res: {(tw_hs<=2).mean():.1%})')
    ax.legend(fontsize=8)

    # (f) Transition width vs helix length
    ax = axes[1, 2]
    valid_df = df[['helix_len', 'fc_transition_width']].dropna()
    if len(valid_df) > 0:
        ax.scatter(valid_df['helix_len'], valid_df['fc_transition_width'].clip(upper=15),
                   alpha=0.05, s=5, color='steelblue')
        # Binned means
        bins = [1, 3, 5, 7, 10, 15, 20, 30, 50, 100]
        bin_centers = []
        bin_means = []
        for i in range(len(bins) - 1):
            mask = (valid_df['helix_len'] >= bins[i]) & (valid_df['helix_len'] < bins[i+1])
            if mask.sum() > 5:
                bin_centers.append((bins[i] + bins[i+1]) / 2)
                bin_means.append(valid_df.loc[mask, 'fc_transition_width'].median())
        ax.plot(bin_centers, bin_means, 'ro-', lw=2, markersize=6, label='binned median')
        ax.legend(fontsize=8)
    ax.set_xlabel('Adjacent helix length (residues)')
    ax.set_ylabel('$f_c$ transition width (residues)')
    ax.set_title('(f) Transition width vs helix length')
    ax.set_ylim(0, 15)

    plt.tight_layout()
    fig_path = os.path.join(FIG, 'phase_transition_sharpness.png')
    plt.savefig(fig_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"\nSaved figure: {fig_path}")

    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed:.1f}s")


if __name__ == '__main__':
    main()
