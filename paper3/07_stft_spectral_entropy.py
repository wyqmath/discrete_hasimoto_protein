#!/usr/bin/env python3
"""
07_stft_spectral_entropy.py
============================
STFT and spectral entropy computation for V_re[n] signals.

Input:
  - 3.0/data/geometry/{pdb}_{chain}.npz  (keys: V_re, E, ...)
  - 3.0/data/dssp/{pdb}_{chain}.npy      (per-residue DSSP labels)
  - 3.0/data/dataset_index.csv

Output:
  - 3.0/figures/example_stft_hspec.png    (single-chain validation plot)

Functionality:
  Implements compute_stft() and compute_spectral_entropy(), validates on a
  single protein chain (8OSP_A) with sigma=5, producing a 3-row diagnostic
  figure: V_re + DSSP ribbon, STFT power spectrogram, H_spec + DSSP ribbon.
"""

import numpy as np
from scipy.signal import stft as scipy_stft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import os

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'mathtext.fontset': 'dejavusans',
})

# ============================================================
# Core functions (self-contained, no external imports from 3.0/)
# ============================================================

def compute_stft(V_re, sigma):
    """
    Compute STFT of V_re using a Gaussian window.

    Parameters
    ----------
    V_re : 1D array, length L
        Real part of the Hasimoto effective potential.
    sigma : float
        Gaussian window width parameter (in residues).

    Returns
    -------
    freqs : 1D array, length K
        Frequency bins (cycles per residue).
    times : 1D array, length T
        Time (residue index) positions of STFT columns.
    Sxx : 2D array, shape (K, T)
        Power spectral density |STFT|^2.
    """
    # Window length: round(6*sigma), forced odd
    nperseg = int(round(6 * sigma))
    if nperseg % 2 == 0:
        nperseg += 1
    # Ensure window doesn't exceed signal length
    if nperseg > len(V_re):
        nperseg = len(V_re) if len(V_re) % 2 == 1 else len(V_re) - 1

    # Gaussian window: scipy uses std in samples
    # scipy.signal.windows.gaussian(M, std) => std = sigma
    noverlap = nperseg - 1  # slide by 1 residue

    freqs, times, Zxx = scipy_stft(
        V_re,
        fs=1.0,           # 1 sample per residue
        window=('gaussian', sigma),
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,     # no zero-padding at edges
        padded=False
    )

    Sxx = np.abs(Zxx) ** 2
    return freqs, times, Sxx


def compute_spectral_entropy(Sxx):
    """
    Compute normalized spectral entropy from STFT power spectrum.

    Parameters
    ----------
    Sxx : 2D array, shape (K, T)
        Power spectral density from compute_stft.

    Returns
    -------
    H_spec : 1D array, length T
        Normalized spectral entropy in [0, 1].
        Positions with zero total power are set to NaN.
    """
    K, T = Sxx.shape
    H_spec = np.full(T, np.nan)
    log_K = np.log(K)

    for t in range(T):
        col = Sxx[:, t]
        total = col.sum()
        if total <= 0:
            continue
        p = col / total
        # Shannon entropy, handling p=0
        mask = p > 0
        H = -np.sum(p[mask] * np.log(p[mask]))
        H_spec[t] = H / log_K  # normalize to [0, 1]

    return H_spec


def align_hspec_to_signal(times, H_spec, L):
    """
    Align H_spec (computed at STFT time positions) to the original signal
    indices [0, L-1] via nearest-neighbor mapping.

    Returns
    -------
    H_aligned : 1D array, length L
        H_spec values mapped to each residue position. Positions outside
        the STFT coverage are NaN.
    """
    H_aligned = np.full(L, np.nan)
    for i in range(L):
        # Find nearest STFT time bin
        idx = np.argmin(np.abs(times - i))
        # Only assign if within half a bin of coverage
        if np.abs(times[idx] - i) <= 0.5:
            H_aligned[i] = H_spec[idx]
    return H_aligned


# ============================================================
# Plotting helpers
# ============================================================

DSSP_COLORS = {'H': '#4477AA', 'E': '#CC6677', 'C': '#BBBBBB'}

def plot_dssp_ribbon(ax, dssp_labels, x_offset=0, height=0.08):
    """Draw a thin DSSP color ribbon at the bottom of an axis."""
    ymin, ymax = ax.get_ylim()
    ribbon_y = ymin
    ribbon_h = (ymax - ymin) * height
    for i, ss in enumerate(dssp_labels):
        color = DSSP_COLORS.get(ss, '#BBBBBB')
        ax.axvspan(i + x_offset - 0.5, i + x_offset + 0.5,
                   ymin=0, ymax=height, color=color, alpha=0.7,
                   transform=ax.get_xaxis_transform(), linewidth=0)


def add_dssp_legend(ax):
    """Add a small DSSP legend."""
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=DSSP_COLORS['H'], label='Helix (H)'),
        Patch(facecolor=DSSP_COLORS['E'], label='Sheet (E)'),
        Patch(facecolor=DSSP_COLORS['C'], label='Coil (C)'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=7,
              framealpha=0.8, ncol=3)


# ============================================================
# Main: single-chain validation
# ============================================================

def main():
    # --- Configuration ---
    EXAMPLE_PDB = '8OSP'
    EXAMPLE_CHAIN = 'A'
    SIGMA = 5.0
    tag = f'{EXAMPLE_PDB}_{EXAMPLE_CHAIN}'

    BASE = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(BASE, 'figures')
    os.makedirs(out_dir, exist_ok=True)

    # --- Load data ---
    geo = np.load(os.path.join(BASE, 'data', 'geometry', f'{tag}.npz'))
    dssp_full = np.load(os.path.join(BASE, 'data', 'dssp', f'{tag}.npy'), allow_pickle=True)

    V_re = geo['V_re']       # length N-4
    E = geo['E']              # length N-4
    N = geo['ca_coords'].shape[0]

    # Aligned DSSP labels: dssp[2:N-2] matches V_re indices
    dssp_aligned = dssp_full[2:N-2]
    L = len(V_re)
    assert len(dssp_aligned) == L, f"DSSP alignment mismatch: {len(dssp_aligned)} vs {L}"

    print(f"Protein: {tag}, N={N}, V_re length={L}, sigma={SIGMA}")

    # --- Compute STFT and spectral entropy ---
    freqs, times, Sxx = compute_stft(V_re, SIGMA)
    H_spec_raw = compute_spectral_entropy(Sxx)

    print(f"STFT: nperseg={int(round(6*SIGMA))|1}, freqs={len(freqs)}, "
          f"time bins={len(times)}, Sxx shape={Sxx.shape}")

    # Align H_spec to residue indices
    H_spec = align_hspec_to_signal(times, H_spec_raw, L)

    valid = ~np.isnan(H_spec)
    print(f"H_spec: {valid.sum()}/{L} valid, "
          f"range=[{np.nanmin(H_spec):.4f}, {np.nanmax(H_spec):.4f}]")

    # Quick check: mean H_spec by SS type
    for ss in ['H', 'E', 'C']:
        mask = (dssp_aligned == ss) & valid
        if mask.sum() > 0:
            print(f"  H_spec mean ({ss}): {H_spec[mask].mean():.4f} "
                  f"(n={mask.sum()})")

    # --- Plot 3-row figure ---
    residue_idx = np.arange(L)

    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 0.02],
                          height_ratios=[1, 1.2, 1],
                          hspace=0.15, wspace=0.03)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax3 = fig.add_subplot(gs[2, 0], sharex=ax1)
    cax = fig.add_subplot(gs[1, 1])

    # Hide tick labels on shared x-axes except bottom
    plt.setp(ax1.get_xticklabels(), visible=False)
    plt.setp(ax2.get_xticklabels(), visible=False)

    # Row 1: V_re[n] + DSSP ribbon
    ax1.plot(residue_idx, V_re, color='#333333', linewidth=0.8, label='$V_{re}[n]$')
    ax1.set_ylabel('$V_{re}$ (Å$^{-2}$)')
    ax1.axhline(0, color='gray', linewidth=0.3, linestyle='--')
    plot_dssp_ribbon(ax1, dssp_aligned)
    add_dssp_legend(ax1)
    ax1.set_xlim(-1, L)

    # Row 2: STFT power spectrogram
    Sxx_plot = np.log10(Sxx + 1e-20)
    im = ax2.pcolormesh(times, freqs, Sxx_plot, shading='gouraud',
                        cmap='inferno')
    ax2.set_ylabel('Frequency\n(cycles/residue)')
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r'$\log_{10}$(Power)', fontsize=8)

    # Row 3: H_spec[n] + DSSP ribbon
    ax3.plot(residue_idx, H_spec, color='#228B22', linewidth=0.8,
             label='$H_{spec}[n]$')
    ax3.set_ylabel('$H_{spec}$ (normalized)')
    ax3.set_xlabel('Residue index (aligned to $V_{re}$)')
    ax3.set_ylim(-0.05, 1.05)
    plot_dssp_ribbon(ax3, dssp_aligned)
    add_dssp_legend(ax3)

    # Leave empty space in rows 0,2 of the colorbar column
    for row in [0, 2]:
        empty_ax = fig.add_subplot(gs[row, 1])
        empty_ax.axis('off')
    out_path = os.path.join(out_dir, 'example_stft_hspec.png')
    fig.savefig(out_path, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(f"\nSaved: {out_path}")


if __name__ == '__main__':
    main()
