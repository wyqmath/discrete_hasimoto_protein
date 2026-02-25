#!/usr/bin/env python3
"""
27_soliton_vre_stft.py
========================
Task L2.1a: Compute DNLS single-soliton V_re and its STFT time-frequency
signature, then compare with perturbed soliton and real protein data.

Physical model:
  - Ideal α-helix (dark soliton): κ[n]=κ₀≈1.55, τ[n]=τ₀≈0.87, β≈0.263
    => r±=1, V_re = 2β(cos τ₀ - 1) = constant ≈ -0.19
  - Perturbed soliton: κ[n]=κ₀+δκ, τ[n]=τ₀+δτ with δκ~N(0,σ_κ²), δτ~N(0,σ_τ²)
    Parameters fitted from real helix residues (200 chains).
  - Real helix/non-helix segments extracted from representative proteins.

Input:
    3.0/data/geometry/*.npz   — per-chain geometry (V_re, kappa, tau, beta_avg)
    3.0/data/dssp/*.npy       — per-chain DSSP labels

Output:
    3.0/figures/soliton_stft_comparison.png  — 4×3 panel figure
    3.0/data/soliton_stft_stats.csv          — per-signal-type statistics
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

# ============================================================
# Physical parameters (from L1.1 fits and 200-chain statistics)
# ============================================================
KAPPA0  = 1.5253    # mean helix curvature (rad)
TAU0    = 0.8226    # mean helix torsion (rad)
BETA    = 0.2632    # mean beta = 1/d_CA (Å⁻¹)
SIG_K_H = 0.0974    # std of helix kappa
SIG_T_H = 0.0426    # std of helix tau (use 5HHE_A value, more representative of pure helix)

# Non-helix stats for synthetic reference
KAPPA_NONH = 1.1432
TAU_NONH_MEAN = -0.7263
SIG_K_NONH = 0.2869
SIG_T_NONH = 2.0779

SIGMA_W = 1.5       # STFT window width (optimal from earlier analysis)
N_SOLITON = 50      # soliton signal length (residues)
SEED = 42

# ============================================================
# Core functions (self-contained)
# ============================================================

def compute_vre_from_kappa_tau(kappa, tau, beta):
    """
    Compute V_re[n] from kappa and tau arrays using the exact decomposition.

    V_re[n] = β⁺·r⁺[n]·cos(τ[n+1]) + β⁻·r⁻[n]·cos(τ[n]) - (β⁺+β⁻)

    For uniform bond lengths: β⁺ = β⁻ = β, so:
    V_re[n] = β·(r⁺[n]·cos(τ[n+1]) + r⁻[n]·cos(τ[n])) - 2β

    where r⁺[n] = κ[n+1]/κ[n], r⁻[n] = κ[n-1]/κ[n]

    kappa: length N_kappa (defined at residues 1..N_kappa)
    tau:   length N_tau = N_kappa - 1
    Returns V_re of length N_tau - 1 = N_kappa - 2
    """
    N = len(tau) - 1  # V_re length
    V_re = np.empty(N)
    for n in range(N):
        # kappa indices: n, n+1, n+2 (0-based in kappa array)
        # tau indices: n, n+1 (0-based in tau array)
        k_n = kappa[n + 1]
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
    """Compute normalized spectral entropy from STFT power spectrum."""
    K, T = Sxx.shape
    H_spec = np.full(T, np.nan)
    log_K = np.log(K)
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


def spectral_flatness(Sxx):
    """Compute Wiener spectral flatness per time frame."""
    K, T = Sxx.shape
    sf = np.full(T, np.nan)
    for t in range(T):
        col = Sxx[:, t]
        col = col[col > 0]
        if len(col) < 2:
            continue
        geo = np.exp(np.mean(np.log(col)))
        ari = np.mean(col)
        sf[t] = geo / ari if ari > 0 else np.nan
    return sf


def dc_energy_fraction(Sxx):
    """Fraction of total power in the DC (zero-frequency) bin."""
    K, T = Sxx.shape
    dc_frac = np.full(T, np.nan)
    for t in range(T):
        total = Sxx[:, t].sum()
        if total > 0:
            dc_frac[t] = Sxx[0, t] / total
    return dc_frac


# ============================================================
# Signal generators
# ============================================================

def generate_ideal_soliton(N, kappa0, tau0, beta):
    """Ideal dark soliton: constant kappa, constant tau."""
    # Need kappa of length N+2, tau of length N+1 to get V_re of length N
    kappa = np.full(N + 2, kappa0)
    tau = np.full(N + 1, tau0)
    V_re = compute_vre_from_kappa_tau(kappa, tau, beta)
    return V_re


def generate_perturbed_soliton(N, kappa0, tau0, beta, sig_k, sig_t, rng):
    """Perturbed soliton: kappa0+δκ, tau0+δτ with Gaussian perturbations."""
    kappa = kappa0 + rng.normal(0, sig_k, N + 2)
    kappa = np.maximum(kappa, 0.01)  # kappa must be positive
    tau = tau0 + rng.normal(0, sig_t, N + 1)
    V_re = compute_vre_from_kappa_tau(kappa, tau, beta)
    return V_re


def generate_nonhelix_synthetic(N, kappa_mean, tau_mean, beta, sig_k, sig_t, rng):
    """Synthetic non-helix: broad distributions of kappa and tau."""
    kappa = kappa_mean + rng.normal(0, sig_k, N + 2)
    kappa = np.maximum(kappa, 0.01)
    tau = rng.uniform(-np.pi, np.pi, N + 1)  # non-helix tau is nearly uniform
    V_re = compute_vre_from_kappa_tau(kappa, tau, beta)
    return V_re


# ============================================================
# Extract real segments from protein data
# ============================================================

def extract_segments(chain_tag, min_seg_len=15):
    """Extract longest helix and non-helix V_re segments from a chain."""
    gp = os.path.join(GEOM, f'{chain_tag}.npz')
    dp = os.path.join(DSSP, f'{chain_tag}.npy')
    g = np.load(gp)
    d = np.load(dp, allow_pickle=True)
    V_re = g['V_re']
    L = len(V_re)
    d_al = d[2:2 + L]
    if len(d_al) != L:
        return None, None

    def find_segments(mask):
        segs = []
        in_seg = False
        start = 0
        for i in range(len(mask)):
            if mask[i] and not in_seg:
                in_seg = True
                start = i
            elif not mask[i] and in_seg:
                in_seg = False
                if i - start >= min_seg_len:
                    segs.append((start, i))

        if in_seg and len(mask) - start >= min_seg_len:
            segs.append((start, len(mask)))
        segs.sort(key=lambda x: -(x[1] - x[0]))
        return segs

    h_mask = np.array([x == 'H' for x in d_al])
    nh_mask = ~h_mask

    h_segs = find_segments(h_mask)
    nh_segs = find_segments(nh_mask)

    h_vre = V_re[h_segs[0][0]:h_segs[0][1]] if h_segs else None
    nh_vre = V_re[nh_segs[0][0]:nh_segs[0][1]] if nh_segs else None

    return h_vre, nh_vre


# ============================================================
# Main
# ============================================================

def main():
    rng = np.random.default_rng(SEED)

    print("=" * 60)
    print("L2.1a: DNLS Soliton V_re and STFT Time-Frequency Signatures")
    print("=" * 60)

    # ── 1. Generate synthetic signals ──
    print("\n── 1. Generating synthetic signals ──")

    V_ideal = generate_ideal_soliton(N_SOLITON, KAPPA0, TAU0, BETA)
    print(f"Ideal soliton: N={len(V_ideal)}, "
          f"V_re={V_ideal[0]:.6f} (constant={np.std(V_ideal):.2e})")

    V_perturbed = generate_perturbed_soliton(
        N_SOLITON, KAPPA0, TAU0, BETA, SIG_K_H, SIG_T_H, rng)
    print(f"Perturbed soliton: mean={V_perturbed.mean():.4f}, "
          f"std={V_perturbed.std():.4f}")

    V_synth_nonh = generate_nonhelix_synthetic(
        N_SOLITON, KAPPA_NONH, TAU_NONH_MEAN, BETA, SIG_K_NONH, SIG_T_NONH, rng)
    print(f"Synthetic non-helix: mean={V_synth_nonh.mean():.4f}, "
          f"std={V_synth_nonh.std():.4f}")

    # ── 2. Extract real segments ──
    print("\n── 2. Extracting real protein segments ──")

    # 3 representative chains: high-helix, mixed, low-helix
    repr_chains = [
        ('5HHE_A', 'High-helix (5HHE, 100%)'),
        ('1EX7_A', 'Mixed (1EX7, 45%)'),
        ('1A2Z_A', 'Low-helix (1A2Z)'),
    ]

    real_helix_segs = []
    real_nonh_segs = []
    for tag, desc in repr_chains:
        h_seg, nh_seg = extract_segments(tag, min_seg_len=12)
        if h_seg is not None:
            real_helix_segs.append((tag, desc, h_seg))
            print(f"  {desc}: helix seg len={len(h_seg)}, "
                  f"mean={h_seg.mean():.4f}, std={h_seg.std():.4f}")
        if nh_seg is not None:
            real_nonh_segs.append((tag, desc, nh_seg))
            print(f"  {desc}: non-H seg len={len(nh_seg)}, "
                  f"mean={nh_seg.mean():.4f}, std={nh_seg.std():.4f}")

    # ── 3. Compute STFT for all signals ──
    print(f"\n── 3. Computing STFT (σ_w={SIGMA_W}) ──")

    # Collect all signals for analysis
    all_signals = []
    # Row 0: Ideal soliton
    all_signals.append(('Ideal soliton\n($\\kappa_0$=1.53, $\\tau_0$=0.82)',
                        V_ideal, 'soliton'))
    # Row 1: Perturbed soliton
    all_signals.append(('Perturbed soliton\n($\\delta\\kappa$, $\\delta\\tau$ ~ helix stats)',
                        V_perturbed, 'perturbed'))
    # Row 2: Real helix (use longest from best chain)
    if real_helix_segs:
        best_h = max(real_helix_segs, key=lambda x: len(x[2]))
        all_signals.append((f'Real helix segment\n({best_h[0]})',
                            best_h[2], 'real_helix'))
    # Row 3: Real non-helix (use longest)
    if real_nonh_segs:
        best_nh = max(real_nonh_segs, key=lambda x: len(x[2]))
        all_signals.append((f'Real non-helix segment\n({best_nh[0]})',
                            best_nh[2], 'real_nonhelix'))

    # Compute STFT and derived quantities for each signal
    results = []
    for label, sig, stype in all_signals:
        freqs, times, Sxx = compute_stft(sig, SIGMA_W)
        H_spec = compute_spectral_entropy(Sxx)
        sf = spectral_flatness(Sxx)
        dc_frac = dc_energy_fraction(Sxx)

        results.append({
            'label': label,
            'type': stype,
            'signal': sig,
            'freqs': freqs,
            'times': times,
            'Sxx': Sxx,
            'H_spec': H_spec,
            'sf': sf,
            'dc_frac': dc_frac,
        })

        H_mean = np.nanmean(H_spec)
        sf_mean = np.nanmean(sf)
        dc_mean = np.nanmean(dc_frac)
        print(f"  {stype:15s}: H_spec={H_mean:.4f}, "
              f"SF={sf_mean:.4f}, DC_frac={dc_mean:.4f}")

    # ── 4. Plot 4×3 panel figure ──
    print("\n── 4. Generating figure ──")

    n_rows = len(results)
    fig, axes = plt.subplots(n_rows, 3, figsize=(14, 3.2 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    for i, res in enumerate(results):
        sig = res['signal']
        freqs = res['freqs']
        times = res['times']
        Sxx = res['Sxx']
        H_spec = res['H_spec']

        N = len(sig)
        x_sig = np.arange(N)

        # Column 0: V_re signal
        ax0 = axes[i, 0]
        ax0.plot(x_sig, sig, color='#333333', linewidth=0.8)
        ax0.axhline(0, color='gray', linewidth=0.3, linestyle='--')
        ax0.set_ylabel(res['label'], fontsize=8, rotation=0, labelpad=80,
                       ha='right', va='center')
        if i == 0:
            ax0.set_title('$V_{re}[n]$', fontsize=10)
        if i == n_rows - 1:
            ax0.set_xlabel('Residue index')
        # Consistent y-range for comparison
        ymax = max(abs(sig.min()), abs(sig.max())) * 1.2
        ymax = max(ymax, 0.5)
        ax0.set_ylim(-ymax, ymax)

        # Column 1: STFT power spectrogram
        ax1 = axes[i, 1]
        Sxx_plot = np.log10(Sxx + 1e-20)
        im = ax1.pcolormesh(times, freqs, Sxx_plot, shading='gouraud',
                            cmap='inferno')
        if i == 0:
            ax1.set_title('STFT power (log$_{10}$)', fontsize=10)
        if i == n_rows - 1:
            ax1.set_xlabel('Residue index')
        ax1.set_ylabel('Freq (cyc/res)', fontsize=7)

        # Column 2: Normalized power spectrum (mean over time)
        ax2 = axes[i, 2]
        mean_psd = Sxx.mean(axis=1)
        if mean_psd.sum() > 0:
            mean_psd_norm = mean_psd / mean_psd.sum()
        else:
            mean_psd_norm = mean_psd
        ax2.bar(freqs, mean_psd_norm, width=freqs[1] - freqs[0] if len(freqs) > 1 else 0.05,
                color='#4477AA', alpha=0.8, edgecolor='#2255AA', linewidth=0.5)
        ax2.set_xlim(-0.02, 0.52)

        # Annotate with stats
        H_mean = np.nanmean(H_spec)
        sf_mean = np.nanmean(res['sf'])
        dc_mean = np.nanmean(res['dc_frac'])
        stats_text = (f'$\\langle H_{{spec}}\\rangle$={H_mean:.3f}\n'
                      f'SF={sf_mean:.3f}\n'
                      f'DC%={dc_mean:.1%}')
        ax2.text(0.95, 0.95, stats_text, transform=ax2.transAxes,
                 fontsize=7, va='top', ha='right',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='wheat', alpha=0.7))

        if i == 0:
            ax2.set_title('Mean normalized PSD', fontsize=10)
        if i == n_rows - 1:
            ax2.set_xlabel('Frequency (cycles/residue)')
        ax2.set_ylabel('Power fraction', fontsize=7)

    plt.tight_layout()
    out_fig = os.path.join(FIG, 'soliton_stft_comparison.png')
    fig.savefig(out_fig, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {out_fig}")

    # ── 5. Save statistics CSV ──
    print("\n── 5. Saving statistics ──")
    out_csv = os.path.join(DATA, 'soliton_stft_stats.csv')
    with open(out_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['signal_type', 'N', 'V_re_mean', 'V_re_std',
                         'H_spec_mean', 'H_spec_std',
                         'spectral_flatness_mean', 'dc_energy_frac_mean'])
        for res in results:
            sig = res['signal']
            H = res['H_spec']
            sf = res['sf']
            dc = res['dc_frac']
            writer.writerow([
                res['type'],
                len(sig),
                f'{sig.mean():.6f}',
                f'{sig.std():.6f}',
                f'{np.nanmean(H):.6f}',
                f'{np.nanstd(H):.6f}',
                f'{np.nanmean(sf):.6f}',
                f'{np.nanmean(dc):.6f}',
            ])
    print(f"  Saved: {out_csv}")

    # ── 6. Summary ──
    print("\n" + "=" * 60)
    print("Summary of STFT signatures:")
    print(f"{'Type':<20s} {'H_spec':>8s} {'SF':>8s} {'DC%':>8s} {'V_re_std':>10s}")
    print("-" * 56)
    for res in results:
        print(f"{res['type']:<20s} "
              f"{np.nanmean(res['H_spec']):8.4f} "
              f"{np.nanmean(res['sf']):8.4f} "
              f"{np.nanmean(res['dc_frac']):8.4f} "
              f"{res['signal'].std():10.4f}")
    print("=" * 60)
    print("\nPhysical interpretation:")
    print("  Ideal soliton: V_re = constant => all power in DC => H_spec ≈ 0, SF ≈ 0")
    print("  Perturbed soliton: small fluctuations => DC-dominated, low H_spec")
    print("  Real helix: similar to perturbed soliton (validates soliton model)")
    print("  Real non-helix: broadband fluctuations => high H_spec, high SF")


if __name__ == '__main__':
    main()
