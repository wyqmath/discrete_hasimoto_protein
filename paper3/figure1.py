#!/usr/bin/env python3
"""
figure1.py — Figure 1: STFT spectral entropy example (8OSP_A, σ=5.0)
Three-row panel: V_re + DSSP, STFT spectrogram, H_spec + E[n] + DSSP
"""
import numpy as np
from scipy.signal import stft as scipy_stft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

BASE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'mathtext.fontset': 'dejavusans',
})

DSSP_COLORS = {'H': '#4477AA', 'E': '#CC6677', 'C': '#BBBBBB'}

def compute_stft(V_re, sigma):
    nperseg = int(round(6 * sigma))
    if nperseg % 2 == 0: nperseg += 1
    if nperseg > len(V_re):
        nperseg = len(V_re) if len(V_re) % 2 == 1 else len(V_re) - 1
    noverlap = nperseg - 1
    freqs, times, Zxx = scipy_stft(
        V_re, fs=1.0, window=('gaussian', sigma),
        nperseg=nperseg, noverlap=noverlap, boundary=None, padded=False)
    return freqs, times, np.abs(Zxx) ** 2

def compute_spectral_entropy(Sxx):
    K, T = Sxx.shape
    H_spec = np.full(T, np.nan)
    log_K = np.log(K)
    if log_K == 0: return H_spec
    for t in range(T):
        col = Sxx[:, t]; total = col.sum()
        if total <= 0: continue
        p = col / total; mask = p > 0
        H_spec[t] = -np.sum(p[mask] * np.log(p[mask])) / log_K
    return H_spec

def align_hspec(times, H_spec, L):
    H_aligned = np.full(L, np.nan)
    for i in range(L):
        idx = np.argmin(np.abs(times - i))
        if np.abs(times[idx] - i) <= 0.5:
            H_aligned[i] = H_spec[idx]
    return H_aligned

def plot_dssp_ribbon(ax, dssp_labels, height=0.08):
    for i, ss in enumerate(dssp_labels):
        color = DSSP_COLORS.get(ss, '#BBBBBB')
        ax.axvspan(i - 0.5, i + 0.5, ymin=0, ymax=height,
                   color=color, alpha=0.7,
                   transform=ax.get_xaxis_transform(), linewidth=0)

def add_dssp_legend(ax):
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor=DSSP_COLORS['H'], label='Helix (H)'),
        Patch(facecolor=DSSP_COLORS['E'], label='Sheet (E)'),
        Patch(facecolor=DSSP_COLORS['C'], label='Coil (C)'),
    ], loc='upper right', fontsize=7, framealpha=0.8, ncol=3)

def main():
    tag = '8OSP_A'; SIGMA = 1.5
    geo = np.load(os.path.join(BASE, 'data', 'geometry', f'{tag}.npz'))
    dssp_full = np.load(os.path.join(BASE, 'data', 'dssp', f'{tag}.npy'), allow_pickle=True)
    V_re = geo['V_re']; E_n = geo['E']; N = geo['ca_coords'].shape[0]
    dssp_aligned = dssp_full[2:N-2]; L = len(V_re)
    assert len(dssp_aligned) == L, f"DSSP alignment mismatch: {len(dssp_aligned)} vs {L}"
    print(f"Protein: {tag}, N={N}, V_re length={L}, sigma={SIGMA}")

    freqs, times, Sxx = compute_stft(V_re, SIGMA)
    H_spec_raw = compute_spectral_entropy(Sxx)
    nperseg = int(round(6 * SIGMA))
    if nperseg % 2 == 0: nperseg += 1
    print(f"STFT: nperseg={nperseg}, freqs={len(freqs)}, "
          f"time bins={len(times)}, Sxx shape={Sxx.shape}")

    H_spec = align_hspec(times, H_spec_raw, L)
    valid = ~np.isnan(H_spec)
    print(f"H_spec: {valid.sum()}/{L}valid, "
          f"range=[{np.nanmin(H_spec):.4f}, {np.nanmax(H_spec):.4f}]")
    for ss in ['H', 'E', 'C']:
        mask = (dssp_aligned == ss) & valid
        if mask.sum() > 0:
            print(f"  H_spec mean ({ss}): {H_spec[mask].mean():.4f}(n={mask.sum()})")
    print(f"E[n]: length={len(E_n)}, range=[{E_n.min():.4f}, {E_n.max():.4f}]")

    residue_idx = np.arange(L)

    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 0.02],
                          height_ratios=[1, 1.2, 1], hspace=0.15, wspace=0.03)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax3 = fig.add_subplot(gs[2, 0], sharex=ax1)
    cax = fig.add_subplot(gs[1, 1])
    plt.setp(ax1.get_xticklabels(), visible=False)
    plt.setp(ax2.get_xticklabels(), visible=False)

    ax1.plot(residue_idx, V_re, color='#333333', linewidth=0.8)
    ax1.set_ylabel('$V_{re}$ (Å$^{-2}$)'); ax1.axhline(0, color='gray', lw=0.3, ls='--')
    plot_dssp_ribbon(ax1, dssp_aligned); add_dssp_legend(ax1); ax1.set_xlim(-1, L)

    Sxx_plot = np.log10(Sxx + 1e-20)
    im = ax2.pcolormesh(times, freqs, Sxx_plot, shading='gouraud', cmap='inferno')
    ax2.set_ylabel('Frequency\n(cycles/residue)')
    cb = fig.colorbar(im, cax=cax); cb.set_label(r'$\log_{10}$(Power)', fontsize=8)

    ax3.plot(residue_idx, H_spec, color='k', linewidth=0.9, label='$H_{spec}[n]$')
    ax3.set_ylabel('$H_{spec}$ (normalized)', color='k')
    ax3.set_xlabel('Residue index (aligned to $V_{re}$)')
    ax3.set_ylim(-0.05, 1.05)
    ax3.tick_params(axis='y', labelcolor='k')
    plot_dssp_ribbon(ax3, dssp_aligned)

    # --- Dual Y-axis: E[n] on the right ---
    ax3r = ax3.twinx()
    ax3r.plot(residue_idx, E_n, color='#CC3333', linewidth=0.5, alpha=0.75, label='$E[n]$')
    ax3r.set_ylabel('$E[n]$ (integrability residual)', color='#CC3333')
    ax3r.tick_params(axis='y', labelcolor='#CC3333')

    # Combined legend from both axes
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3r.get_legend_handles_labels()
    from matplotlib.patches import Patch
    dssp_handles = [
        Patch(facecolor=DSSP_COLORS['H'], label='Helix'),
        Patch(facecolor=DSSP_COLORS['E'], label='Sheet'),
        Patch(facecolor=DSSP_COLORS['C'], label='Coil'),
    ]
    ax3.legend(handles=lines1 + lines2 + dssp_handles,
               loc='upper right', fontsize=7, framealpha=0.8, ncol=5)

    for row in [0, 2]:
        empty_ax = fig.add_subplot(gs[row, 1]); empty_ax.axis('off')

    out = os.path.join(BASE, 'figures', 'figure1.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=600, bbox_inches='tight'); plt.close(fig)
    print(f'Saved: {out}')

if __name__ == '__main__':
    main()

