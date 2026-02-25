#!/usr/bin/env python3
"""
17_case_studies.py
==================
Deep case-study analysis of 5 representative helical peptides, comparing
E[n]-based vs H_spec-based segmentation.

Cases selected:
  1. 2MLT_A (Melittin, Paper2) — H_spec improves (tau drift)
  2. 2F4K_A (Paper2)           — H_spec large improvement (avoids over-segmentation)
  3. 1TQG_A (CullPDB)          — H_spec dramatic improvement (E fails)
  4. 4JNU_A (CullPDB)          — H_spec degrades (false cut)
  5. 2K6O_A (Paper2, Zone C)   — Neutral / similar performance

Input:
  - 3.0/data/geometry/{tag}.npz   (ca_coords, kappa, tau, bond_lengths, V_re, E)
  - 3.0/data/dssp/{tag}.npy       (per-residue DSSP labels)
  - 3.0/data/segmented_prediction_results.csv

Output:
  - 3.0/figures/case_study_panel.png   (5×4 panel figure)
  - Console: per-case analysis summary
"""

import numpy as np
import pandas as pd
from scipy.signal import stft as scipy_stft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap
import os

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, 'data')
FIG_DIR = os.path.join(BASE, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

SIGMA_STAR = 1.5
E_THRESHOLD = 0.10
HSPEC_THRESHOLD = 0.4204  # Youden's J optimized on main dataset

# ============================================================
# Case definitions
# ============================================================
CASES = [
    {'tag': '2MLT_A', 'label': 'Melittin (2MLT_A)',
     'note': 'Paper2, τ drift, H_spec improvement'},
    {'tag': '2F4K_A', 'label': 'Villin HP35 (2F4K_A)',
     'note': 'Paper2, large H_spec improvement'},
    {'tag': '1TQG_A', 'label': 'Coiled-coil (1TQG_A)',
     'note': 'CullPDB, dramatic H_spec improvement'},
    {'tag': '4JNU_A', 'label': 'Helical bundle (4JNU_A)',
     'note': 'CullPDB, H_spec degradation'},
    {'tag': '2K6O_A', 'label': 'Antimicrobial (2K6O_A)',
     'note': 'Paper2, Zone C, neutral'},
]

# ============================================================
# Self-contained math functions
# ============================================================

def compute_stft(V_re, sigma):
    """STFT with Gaussian window."""
    nperseg = int(round(6 * sigma))
    if nperseg % 2 == 0:
        nperseg += 1
    if nperseg > len(V_re):
        nperseg = len(V_re) if len(V_re) % 2 == 1 else len(V_re) - 1
    if nperseg < 3:
        nperseg = 3
    noverlap = nperseg - 1
    freqs, times, Zxx = scipy_stft(
        V_re, fs=1.0, window=('gaussian', sigma),
        nperseg=nperseg, noverlap=noverlap,
        boundary=None, padded=False
    )
    return freqs, times, np.abs(Zxx) ** 2


def compute_spectral_entropy(Sxx):
    """Normalized Shannon entropy of power spectrum at each time bin."""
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
    """Align H_spec from STFT time bins to V_re indices [0..L-1]."""
    aligned = np.full(L, np.nan)
    for i, tv in enumerate(times):
        idx = int(round(tv))
        if 0 <= idx < L:
            aligned[idx] = H_spec[i]
    valid = ~np.isnan(aligned)
    if valid.sum() >= 2:
        xp = np.where(valid)[0]
        fp = aligned[valid]
        aligned = np.interp(np.arange(L), xp, fp)
    return aligned


def compute_hspec_for_chain(V_re, sigma):
    """Compute H_spec aligned to V_re indices."""
    if len(V_re) < 5:
        return np.full(len(V_re), np.nan)
    freqs, times, Sxx = compute_stft(V_re, sigma)
    H_raw = compute_spectral_entropy(Sxx)
    return align_hspec_to_signal(times, H_raw, len(V_re))


# ============================================================
# DSSP color helpers
# ============================================================
SS_COLORS = {'H': '#e74c3c', 'E': '#3498db', 'C': '#95a5a6'}
SS_LABELS = {'H': 'Helix', 'E': 'Sheet', 'C': 'Coil'}


def draw_dssp_ribbon(ax, ss_labels, x_offset=0, alpha=0.25):
    """Draw colored background bands for DSSP labels on an axis."""
    for i, ss in enumerate(ss_labels):
        color = SS_COLORS.get(ss, '#cccccc')
        ax.axvspan(i + x_offset - 0.5, i + x_offset + 0.5,
                   color=color, alpha=alpha, linewidth=0)


def get_dssp_aligned(dssp_full, N_ca):
    """Get DSSP labels aligned to V_re indices.
    V_re has length N_ca - 4, corresponding to Cα indices [2..N_ca-3].
    DSSP has length N_ca, so we take dssp[2:N_ca-2].
    """
    L_vre = N_ca - 4
    return dssp_full[2:N_ca - 2][:L_vre]


# ============================================================
# Load data for one chain
# ============================================================

def load_chain(tag):
    """Load geometry, DSSP, and compute H_spec for a chain."""
    geom_path = os.path.join(DATA_DIR, 'geometry', f'{tag}.npz')
    dssp_path = os.path.join(DATA_DIR, 'dssp', f'{tag}.npy')

    geom = np.load(geom_path)
    ca = geom['ca_coords']
    kappa = geom['kappa']
    tau = geom['tau']
    V_re = geom['V_re']
    E = geom['E']

    dssp_full = np.load(dssp_path, allow_pickle=True)
    N_ca = len(ca)
    L = len(V_re)  # N_ca - 4

    # Align DSSP to V_re
    dssp_aligned = get_dssp_aligned(dssp_full, N_ca)

    # tau has length N_ca - 3, V_re has length N_ca - 4
    # tau aligned to V_re: tau[1:N_ca-3] gives length N_ca-4
    # Actually tau has length N_ca-3, indices [0..N_ca-4]
    # V_re[n] uses tau[n] and tau[n+1], so tau indices [0..L] where L = N_ca-4
    # For plotting, tau[0:L] aligns with V_re[0:L] (both start at same residue offset)
    tau_aligned = tau[:L] if len(tau) >= L else np.pad(tau, (0, L - len(tau)), constant_values=np.nan)

    # Compute H_spec
    H_spec = compute_hspec_for_chain(V_re, SIGMA_STAR)

    return {
        'ca': ca, 'kappa': kappa, 'tau_full': tau,
        'V_re': V_re, 'E': E, 'tau': tau_aligned,
        'dssp': dssp_aligned, 'H_spec': H_spec,
        'N_ca': N_ca, 'L': L,
    }


# ============================================================
# Plot one case: 4 rows
# ============================================================

def plot_case(axes, data, case_info, seg_results_row):
    """Plot 4-row panel for one case study.
    Row 0: V_re[n] with DSSP ribbon
    Row 1: τ[n] with sign-flip markers
    Row 2: E[n] with threshold + cut positions
    Row 3: H_spec[n] with threshold + cut positions
    """
    L = data['L']
    x = np.arange(L)
    V_re = data['V_re']
    tau = data['tau']
    E = data['E']
    H_spec = data['H_spec']
    dssp = data['dssp']

    tag = case_info['tag']
    label = case_info['label']

    # Get RMSD info from segmented results
    rmsd_E = seg_results_row['rmsd_E']
    rmsd_H = seg_results_row['rmsd_Hspec']
    nseg_E = int(seg_results_row['nseg_E'])
    nseg_H = int(seg_results_row['nseg_Hspec'])

    # --- Row 0: V_re + DSSP ---
    ax = axes[0]
    draw_dssp_ribbon(ax, dssp)
    ax.plot(x, V_re, 'k-', linewidth=0.8)
    ax.set_ylabel(r'$V_{\rm re}$', fontsize=8)
    ax.set_title(f'{label}  (N={data["N_ca"]})',
                 fontsize=9, fontweight='bold', loc='left')
    ax.set_xlim(-0.5, L - 0.5)
    ax.tick_params(labelsize=7)
    ax.set_xticklabels([])

    # --- Row 1: τ[n] + sign flips ---
    ax = axes[1]
    draw_dssp_ribbon(ax, dssp)
    ax.plot(x, tau, 'k-', linewidth=0.8)
    ax.axhline(0, color='gray', linewidth=0.5, linestyle='--')
    # Mark sign flips
    sign_changes = np.where(np.diff(np.sign(tau)))[0]
    if len(sign_changes) > 0:
        ax.plot(sign_changes + 0.5, np.zeros(len(sign_changes)),
                'rv', markersize=4, label='τ sign flip')
    ax.set_ylabel(r'$\tau[n]$', fontsize=8)
    ax.set_xlim(-0.5, L - 0.5)
    ax.tick_params(labelsize=7)
    ax.set_xticklabels([])

    # --- Row 2: E[n] + threshold ---
    ax = axes[2]
    draw_dssp_ribbon(ax, dssp)
    ax.plot(x, E, 'k-', linewidth=0.8)
    ax.axhline(E_THRESHOLD, color='red', linewidth=1.0, linestyle='--',
               label=f'θ={E_THRESHOLD}')
    # Mark cut positions
    cuts_E = np.where(E > E_THRESHOLD)[0]
    if len(cuts_E) > 0:
        ax.plot(cuts_E, E[cuts_E], 'r|', markersize=6, markeredgewidth=1.5)
    ax.set_ylabel(r'$E[n]$', fontsize=8)
    rmsd_E_str = f'{rmsd_E:.2f}' if rmsd_E < 100 else f'{rmsd_E:.1f}'
    ax.text(0.98, 0.92, f'RMSD={rmsd_E_str} Å, {nseg_E} seg',
            transform=ax.transAxes, fontsize=7, ha='right', va='top',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
    ax.set_xlim(-0.5, L - 0.5)
    ax.tick_params(labelsize=7)
    ax.set_xticklabels([])

    # --- Row 3: H_spec[n] + threshold ---
    ax = axes[3]
    draw_dssp_ribbon(ax, dssp)
    valid = ~np.isnan(H_spec)
    ax.plot(x[valid], H_spec[valid], 'k-', linewidth=0.8)
    ax.axhline(HSPEC_THRESHOLD, color='blue', linewidth=1.0, linestyle='--',
               label=f'θ*={HSPEC_THRESHOLD:.3f}')
    # Mark cut positions
    cuts_H = np.where(H_spec > HSPEC_THRESHOLD)[0]
    if len(cuts_H) > 0:
        ax.plot(cuts_H, H_spec[cuts_H], 'b|', markersize=6, markeredgewidth=1.5)
    ax.set_ylabel(r'$H_{\rm spec}$', fontsize=8)
    rmsd_H_str = f'{rmsd_H:.2f}' if rmsd_H < 100 else f'{rmsd_H:.1f}'
    ax.text(0.98, 0.92, f'RMSD={rmsd_H_str} Å, {nseg_H} seg',
            transform=ax.transAxes, fontsize=7, ha='right', va='top',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
    ax.set_xlabel('Residue index (V_re frame)', fontsize=8)
    ax.set_xlim(-0.5, L - 0.5)
    ax.tick_params(labelsize=7)


# ============================================================
# Main
# ============================================================

def main():
    # Load segmented prediction results
    seg_df = pd.read_csv(os.path.join(DATA_DIR, 'segmented_prediction_results.csv'))

    fig, all_axes = plt.subplots(len(CASES) * 4, 1,
                                  figsize=(12, 4.0 * len(CASES)))
    fig.subplots_adjust(hspace=0.35)

    # DSSP legend patches
    legend_patches = [Patch(facecolor=SS_COLORS[k], alpha=0.4, label=SS_LABELS[k])
                      for k in ['H', 'E', 'C']]

    for ci, case in enumerate(CASES):
        tag = case['tag']
        print(f"\n{'='*60}")
        print(f"Case {ci+1}: {case['label']} — {case['note']}")
        print(f"{'='*60}")

        # Load data
        data = load_chain(tag)
        print(f"  N_ca={data['N_ca']}, L_Vre={data['L']}")
        print(f"  DSSP: H={np.sum(data['dssp']=='H')}, "
              f"E={np.sum(data['dssp']=='E')}, C={np.sum(data['dssp']=='C')}")

        # Segmented prediction results
        row = seg_df[seg_df.chain_tag == tag]
        if len(row) == 0:
            print(f"  WARNING: {tag} not in segmented_prediction_results.csv")
            continue
        row = row.iloc[0]
        print(f"  RMSD: baseline={row.rmsd_baseline:.2f}, "
              f"E={row.rmsd_E:.2f} ({int(row.nseg_E)} seg), "
              f"H_spec={row.rmsd_Hspec:.2f} ({int(row.nseg_Hspec)} seg)")
        delta = row.rmsd_E - row.rmsd_Hspec
        print(f"  Δ(E - H_spec) = {delta:+.2f} Å "
              f"({'H_spec better' if delta > 0 else 'E better' if delta < 0 else 'same'})")

        # Tau analysis
        tau = data['tau']
        sign_flips = np.sum(np.diff(np.sign(tau)) != 0)
        tau_std = np.nanstd(tau)
        print(f"  τ: mean={np.nanmean(tau):.3f}, std={tau_std:.3f}, "
              f"sign flips={sign_flips}")

        # E and H_spec statistics
        E = data['E']
        H = data['H_spec']
        n_E_cuts = np.sum(E > E_THRESHOLD)
        n_H_cuts = np.sum(H[~np.isnan(H)] > HSPEC_THRESHOLD) if np.any(~np.isnan(H)) else 0
        print(f"  E: mean={np.mean(E):.4f}, max={np.max(E):.4f}, "
              f">{E_THRESHOLD}: {n_E_cuts} residues")
        print(f"  H_spec: mean={np.nanmean(H):.4f}, max={np.nanmax(H):.4f}, "
              f">{HSPEC_THRESHOLD:.3f}: {n_H_cuts} residues")

        # Plot
        axes = all_axes[ci * 4:(ci + 1) * 4]
        plot_case(axes, data, case, row)

    # Add DSSP legend to top-left
    all_axes[0].legend(handles=legend_patches, loc='upper left', fontsize=7,
                       ncol=3, framealpha=0.8)

    out_path = os.path.join(FIG_DIR, 'case_study_panel.png')
    fig.savefig(out_path, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(f"\nSaved: {out_path}")


if __name__ == '__main__':
    main()
