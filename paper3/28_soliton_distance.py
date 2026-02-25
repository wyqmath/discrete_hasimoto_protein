#!/usr/bin/env python3
"""
28_soliton_distance.py
========================
Task L2.3a: For every DSSP helix segment across all chains, compute the
STFT normalized power spectrum and measure its distance to the ideal
DNLS dark-soliton signature.

Metrics per segment:
  - D_KL:  symmetrised KL divergence (Jensen-Shannon divergence) between
           the segment's mean normalised power spectrum and the soliton
           reference spectrum.
  - ΔDC:   absolute deviation of DC energy fraction from soliton value.
  - mean_E, mean_Hspec, mean_SF: segment-averaged integrability error,
           spectral entropy, and spectral flatness.

Input:
    3.0/data/geometry/*.npz   — per-chain geometry (V_re, kappa, tau)
    3.0/data/dssp/*.npy       — per-chain DSSP labels
Output:
    3.0/data/soliton_distance_segments.csv  — per-segment statistics
    3.0/figures/soliton_distance.png        — summary figure (4 panels)
"""

import numpy as np
import os
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import stft as scipy_stft

# ── Paths ──
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'data')
GEOM = os.path.join(DATA, 'geometry')
DSSP = os.path.join(DATA, 'dssp')
FIG  = os.path.join(BASE, 'figures')
os.makedirs(DATA, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# ── Physical parameters (same as 27_soliton_vre_stft.py) ──
KAPPA0  = 1.5253
TAU0    = 0.8226
BETA    = 0.2632
SIGMA_W = 1.5       # optimal window width
MIN_SEG_LEN = 10    # minimum helix segment length for meaningful STFT
EPS = 1e-12          # smoothing for KL divergence

# ============================================================
# Core functions (self-contained, copied from script 27)
# ============================================================

def compute_vre_from_kappa_tau(kappa, tau, beta):
    """V_re[n] from exact decomposition. Returns length len(tau)-1."""
    N = len(tau) - 1
    V_re = np.empty(N)
    for n in range(N):
        k_n = kappa[n + 1]
        if k_n < 1e-14:
            V_re[n] = -2 * beta
            continue
        r_plus = kappa[n + 2] / k_n
        r_minus = kappa[n] / k_n
        V_re[n] = beta * (r_plus * np.cos(tau[n + 1]) +
                          r_minus * np.cos(tau[n])) - 2 * beta
    return V_re


def compute_stft(V_re, sigma):
    """Compute STFT of V_re using a Gaussian window."""
    nperseg = int(round(6 * sigma))
    if nperseg % 2 == 0:
        nperseg += 1
    if nperseg > len(V_re):
        nperseg = len(V_re) if len(V_re) % 2 == 1 else len(V_re) - 1
    noverlap = nperseg - 1
    freqs, times, Zxx = scipy_stft(
        V_re, fs=1.0,
        window=('gaussian', sigma),
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None, padded=False
    )
    Sxx = np.abs(Zxx) ** 2
    return freqs, times, Sxx


def compute_spectral_entropy(Sxx):
    """Normalized spectral entropy per time frame."""
    K, T = Sxx.shape
    H = np.full(T, np.nan)
    log_K = np.log(K)
    for t in range(T):
        col = Sxx[:, t]
        total = col.sum()
        if total <= 0:
            continue
        p = col / total
        mask = p > 0
        H[t] = -np.sum(p[mask] * np.log(p[mask])) / log_K
    return H


def spectral_flatness(Sxx):
    """Wiener spectral flatness per time frame."""
    K, T = Sxx.shape
    sf = np.full(T, np.nan)
    for t in range(T):
        col = Sxx[:, t]
        col = col[col > 0]
        if len(col) < 2:
            continue
        sf[t] = np.exp(np.mean(np.log(col))) / np.mean(col)
    return sf


def dc_energy_fraction(Sxx):
    """Fraction of total power in DC bin per time frame."""
    K, T = Sxx.shape
    dc = np.full(T, np.nan)
    for t in range(T):
        total = Sxx[:, t].sum()
        if total > 0:
            dc[t] = Sxx[0, t] / total
    return dc


def mean_normalized_spectrum(Sxx):
    """Average the per-frame normalized power spectra across time."""
    K, T = Sxx.shape
    avg = np.zeros(K)
    count = 0
    for t in range(T):
        col = Sxx[:, t]
        total = col.sum()
        if total > 0:
            avg += col / total
            count += 1
    if count > 0:
        avg /= count
    return avg


def jensen_shannon_divergence(p, q):
    """Symmetric Jensen-Shannon divergence between two distributions."""
    p = np.asarray(p, dtype=np.float64) + EPS
    q = np.asarray(q, dtype=np.float64) + EPS
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    return 0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m))


# ============================================================
# Generate soliton reference spectrum
# ============================================================

def get_soliton_reference():
    """Generate ideal soliton V_re and compute its reference spectrum."""
    N_sol = 80  # long enough for stable spectrum
    kappa = np.full(N_sol + 2, KAPPA0)
    tau = np.full(N_sol + 1, TAU0)
    V_re = compute_vre_from_kappa_tau(kappa, tau, BETA)
    freqs, times, Sxx = compute_stft(V_re, SIGMA_W)
    ref_spectrum = mean_normalized_spectrum(Sxx)
    ref_dc = np.nanmean(dc_energy_fraction(Sxx))
    ref_hspec = np.nanmean(compute_spectral_entropy(Sxx))
    return ref_spectrum, ref_dc, ref_hspec


# ============================================================
# Segment extraction
# ============================================================

def find_contiguous_segments(mask, min_len):
    """Find contiguous True runs in a boolean mask. Returns list of (start, end)."""
    segs = []
    in_seg = False
    for i, v in enumerate(mask):
        if v and not in_seg:
            start = i
            in_seg = True
        elif not v and in_seg:
            if i - start >= min_len:
                segs.append((start, i))
            in_seg = False
    if in_seg and len(mask) - start >= min_len:
        segs.append((start, len(mask)))
    return segs


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("L2.3a: Soliton distance for all helix segments")
    print("=" * 60)

    # 1. Soliton reference
    ref_spectrum, ref_dc, ref_hspec = get_soliton_reference()
    print(f"Soliton reference: DC_frac={ref_dc:.4f}, H_spec={ref_hspec:.4f}, "
          f"spectrum bins={len(ref_spectrum)}")

    # 2. Enumerate chains
    geom_files = sorted(f for f in os.listdir(GEOM) if f.endswith('.npz'))
    dssp_files = set(f.replace('.npy', '') for f in os.listdir(DSSP) if f.endswith('.npy'))

    results = []
    n_chains = 0
    n_segments = 0
    n_skipped_short = 0

    for gf in geom_files:
        tag = gf.replace('.npz', '')
        if tag not in dssp_files:
            continue

        g = np.load(os.path.join(GEOM, gf))
        V_re = g['V_re']
        E = g['E']
        L = len(V_re)

        d = np.load(os.path.join(DSSP, f'{tag}.npy'), allow_pickle=True)
        # Align DSSP to V_re: V_re starts at residue index 2
        d_al = d[2:2 + L]
        if len(d_al) != L:
            continue

        n_chains += 1
        helix_mask = np.array([x == 'H' for x in d_al])

        # Find helix segments
        segments = find_contiguous_segments(helix_mask, MIN_SEG_LEN)

        for seg_start, seg_end in segments:
            seg_vre = V_re[seg_start:seg_end]
            seg_E = E[seg_start:seg_end]
            seg_len = seg_end - seg_start

            # STFT of segment
            if seg_len < 5:
                n_skipped_short += 1
                continue

            freqs, times, Sxx = compute_stft(seg_vre, SIGMA_W)
            if Sxx.shape[1] == 0:
                n_skipped_short += 1
                continue

            # Segment spectrum
            seg_spectrum = mean_normalized_spectrum(Sxx)

            # Handle different frequency bin counts (due to different nperseg)
            # Resample to match reference if needed
            if len(seg_spectrum) != len(ref_spectrum):
                # Interpolate to reference grid
                seg_x = np.linspace(0, 1, len(seg_spectrum))
                ref_x = np.linspace(0, 1, len(ref_spectrum))
                seg_spectrum_interp = np.interp(ref_x, seg_x, seg_spectrum)
                seg_spectrum_interp = np.maximum(seg_spectrum_interp, 0)
                seg_spectrum_interp /= seg_spectrum_interp.sum() + EPS
            else:
                seg_spectrum_interp = seg_spectrum

            # Metrics
            jsd = jensen_shannon_divergence(seg_spectrum_interp, ref_spectrum)
            seg_dc = np.nanmean(dc_energy_fraction(Sxx))
            delta_dc = abs(seg_dc - ref_dc)
            seg_hspec = np.nanmean(compute_spectral_entropy(Sxx))
            seg_sf = np.nanmean(spectral_flatness(Sxx))
            mean_e = np.nanmean(seg_E)

            results.append({
                'chain': tag,
                'seg_start': seg_start,
                'seg_end': seg_end,
                'seg_len': seg_len,
                'JSD': jsd,
                'delta_DC': delta_dc,
                'DC_frac': seg_dc,
                'H_spec': seg_hspec,
                'SF': seg_sf,
                'mean_E': mean_e,
            })
            n_segments += 1

        if n_chains % 200 == 0:
            print(f"  Processed {n_chains} chains, {n_segments} segments so far...")

    print(f"\nDone: {n_chains} chains, {n_segments} helix segments "
          f"(skipped {n_skipped_short} too short)")

    # 3. Save CSV
    out_csv = os.path.join(DATA, 'soliton_distance_segments.csv')
    with open(out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'chain', 'seg_start', 'seg_end', 'seg_len',
            'JSD', 'delta_DC', 'DC_frac', 'H_spec', 'SF', 'mean_E'])
        writer.writeheader()
        for r in results:
            row = {k: (f'{v:.6f}' if isinstance(v, float) else v) for k, v in r.items()}
            writer.writerow(row)
    print(f"Saved: {out_csv}")

    # 4. Summary statistics
    if not results:
        print("No segments found!")
        return

    jsd_arr = np.array([r['JSD'] for r in results])
    ddc_arr = np.array([r['delta_DC'] for r in results])
    dc_arr  = np.array([r['DC_frac'] for r in results])
    hsp_arr = np.array([r['H_spec'] for r in results])
    sf_arr  = np.array([r['SF'] for r in results])
    me_arr  = np.array([r['mean_E'] for r in results])
    slen_arr = np.array([r['seg_len'] for r in results])

    print(f"\n{'Metric':<12s} {'mean':>8s} {'std':>8s} {'median':>8s} {'min':>8s} {'max':>8s}")
    print("-" * 52)
    for name, arr in [('JSD', jsd_arr), ('delta_DC', ddc_arr), ('DC_frac', dc_arr),
                      ('H_spec', hsp_arr), ('SF', sf_arr), ('mean_E', me_arr),
                      ('seg_len', slen_arr)]:
        print(f"{name:<12s} {arr.mean():8.4f} {arr.std():8.4f} "
              f"{np.median(arr):8.4f} {arr.min():8.4f} {arr.max():8.4f}")

    # Correlations
    from scipy.stats import spearmanr
    rho_jsd_e, p_jsd_e = spearmanr(jsd_arr, me_arr)
    rho_ddc_e, p_ddc_e = spearmanr(ddc_arr, me_arr)
    rho_jsd_h, p_jsd_h = spearmanr(jsd_arr, hsp_arr)
    rho_jsd_len, p_jsd_len = spearmanr(jsd_arr, slen_arr)
    print(f"\nSpearman correlations:")
    print(f"  JSD vs mean_E:   rho={rho_jsd_e:.4f}, p={p_jsd_e:.2e}")
    print(f"  delta_DC vs mean_E: rho={rho_ddc_e:.4f}, p={p_ddc_e:.2e}")
    print(f"  JSD vs H_spec:   rho={rho_jsd_h:.4f}, p={p_jsd_h:.2e}")
    print(f"  JSD vs seg_len:  rho={rho_jsd_len:.4f}, p={p_jsd_len:.2e}")

    # 5. Figure: 4 panels
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Panel A: JSD distribution
    ax = axes[0, 0]
    ax.hist(jsd_arr, bins=60, color='steelblue', edgecolor='white', alpha=0.8)
    ax.axvline(np.median(jsd_arr), color='red', ls='--', label=f'median={np.median(jsd_arr):.4f}')
    ax.set_xlabel('Jensen-Shannon divergence from soliton')
    ax.set_ylabel('Count')
    ax.set_title('(A) JSD distribution of helix segments')
    ax.legend()

    # Panel B: JSD vs mean_E scatter
    ax = axes[0, 1]
    sc = ax.scatter(me_arr, jsd_arr, s=4, alpha=0.3, c=slen_arr, cmap='viridis')
    ax.set_xlabel('mean E[n] (integrability error)')
    ax.set_ylabel('JSD from soliton')
    ax.set_title(f'(B) JSD vs mean E[n]  (ρ={rho_jsd_e:.3f})')
    plt.colorbar(sc, ax=ax, label='segment length')

    # Panel C: DC fraction vs soliton reference
    ax = axes[1, 0]
    ax.hist(dc_arr, bins=60, color='coral', edgecolor='white', alpha=0.8)
    ax.axvline(ref_dc, color='blue', ls='--', lw=2, label=f'soliton DC={ref_dc:.3f}')
    ax.axvline(np.median(dc_arr), color='red', ls='--', label=f'median={np.median(dc_arr):.3f}')
    ax.set_xlabel('DC energy fraction')
    ax.set_ylabel('Count')
    ax.set_title('(C) DC fraction distribution of helix segments')
    ax.legend()

    # Panel D: JSD vs segment length
    ax = axes[1, 1]
    ax.scatter(slen_arr, jsd_arr, s=4, alpha=0.3, c='steelblue')
    ax.set_xlabel('Helix segment length (residues)')
    ax.set_ylabel('JSD from soliton')
    ax.set_title(f'(D) JSD vs segment length  (ρ={rho_jsd_len:.3f})')

    plt.tight_layout()
    out_fig = os.path.join(FIG, 'soliton_distance.png')
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_fig}")

    # Also compute non-helix segments for comparison
    print("\n" + "=" * 60)
    print("Computing non-helix segments for comparison...")
    nonhelix_jsd = []
    nonhelix_dc = []
    n_nh_seg = 0
    for gf in geom_files:
        tag = gf.replace('.npz', '')
        if tag not in dssp_files:
            continue
        g = np.load(os.path.join(GEOM, gf))
        V_re = g['V_re']
        L = len(V_re)
        d = np.load(os.path.join(DSSP, f'{tag}.npy'), allow_pickle=True)
        d_al = d[2:2 + L]
        if len(d_al) != L:
            continue
        nonhelix_mask = np.array([x != 'H' for x in d_al])
        segments = find_contiguous_segments(nonhelix_mask, MIN_SEG_LEN)
        for seg_start, seg_end in segments:
            seg_vre = V_re[seg_start:seg_end]
            if len(seg_vre) < 5:
                continue
            freqs, times, Sxx = compute_stft(seg_vre, SIGMA_W)
            if Sxx.shape[1] == 0:
                continue
            seg_spectrum = mean_normalized_spectrum(Sxx)
            if len(seg_spectrum) != len(ref_spectrum):
                seg_x = np.linspace(0, 1, len(seg_spectrum))
                ref_x = np.linspace(0, 1, len(ref_spectrum))
                seg_spectrum_interp = np.interp(ref_x, seg_x, seg_spectrum)
                seg_spectrum_interp = np.maximum(seg_spectrum_interp, 0)
                seg_spectrum_interp /= seg_spectrum_interp.sum() + EPS
            else:
                seg_spectrum_interp = seg_spectrum
            jsd = jensen_shannon_divergence(seg_spectrum_interp, ref_spectrum)
            seg_dc = np.nanmean(dc_energy_fraction(Sxx))
            nonhelix_jsd.append(jsd)
            nonhelix_dc.append(seg_dc)
            n_nh_seg += 1

    nonhelix_jsd = np.array(nonhelix_jsd)
    nonhelix_dc = np.array(nonhelix_dc)
    print(f"Non-helix segments: {n_nh_seg}")
    print(f"  JSD:    mean={nonhelix_jsd.mean():.4f}, median={np.median(nonhelix_jsd):.4f}")
    print(f"  DC:     mean={nonhelix_dc.mean():.4f}, median={np.median(nonhelix_dc):.4f}")
    print(f"  Helix JSD median={np.median(jsd_arr):.4f} vs Non-helix JSD median={np.median(nonhelix_jsd):.4f}")

    # ROC AUC: JSD as helix detector (low JSD = helix)
    from sklearn.metrics import roc_auc_score
    all_jsd = np.concatenate([jsd_arr, nonhelix_jsd])
    all_labels = np.concatenate([np.ones(len(jsd_arr)), np.zeros(len(nonhelix_jsd))])
    # Low JSD = helix, so use negative JSD as score
    auc_jsd = roc_auc_score(all_labels, -all_jsd)
    # DC fraction: high DC = helix
    all_dc = np.concatenate([dc_arr, nonhelix_dc])
    auc_dc = roc_auc_score(all_labels, all_dc)
    print(f"\nSegment-level ROC AUC (helix vs non-helix):")
    print(f"  JSD (neg):  AUC = {auc_jsd:.4f}")
    print(f"  DC frac:    AUC = {auc_dc:.4f}")

    # Comparison figure: helix vs non-helix JSD
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes2[0]
    bins = np.linspace(0, max(jsd_arr.max(), nonhelix_jsd.max()), 80)
    ax.hist(jsd_arr, bins=bins, alpha=0.6, color='steelblue', label=f'Helix (n={len(jsd_arr)})', density=True)
    ax.hist(nonhelix_jsd, bins=bins, alpha=0.6, color='coral', label=f'Non-helix (n={len(nonhelix_jsd)})', density=True)
    ax.set_xlabel('Jensen-Shannon divergence from soliton')
    ax.set_ylabel('Density')
    ax.set_title(f'JSD distribution: helix vs non-helix (AUC={auc_jsd:.3f})')
    ax.legend()

    ax = axes2[1]
    bins_dc = np.linspace(min(dc_arr.min(), nonhelix_dc.min()),
                          max(dc_arr.max(), nonhelix_dc.max()), 80)
    ax.hist(dc_arr, bins=bins_dc, alpha=0.6, color='steelblue', label='Helix', density=True)
    ax.hist(nonhelix_dc, bins=bins_dc, alpha=0.6, color='coral', label='Non-helix', density=True)
    ax.axvline(ref_dc, color='blue', ls='--', lw=2, label=f'Soliton={ref_dc:.3f}')
    ax.set_xlabel('DC energy fraction')
    ax.set_ylabel('Density')
    ax.set_title(f'DC fraction: helix vs non-helix (AUC={auc_dc:.3f})')
    ax.legend()

    plt.tight_layout()
    out_fig2 = os.path.join(FIG, 'soliton_distance_comparison.png')
    fig2.savefig(out_fig2, dpi=150)
    plt.close(fig2)
    print(f"Saved: {out_fig2}")

    print("\n" + "=" * 60)
    print("Done.")


if __name__ == '__main__':
    main()
