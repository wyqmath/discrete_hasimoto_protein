#!/usr/bin/env python3
"""
figure7.py — Figure 7: Case study panel (5 proteins × 4 rows)
From 17_case_studies.py logic. Full computation from raw geometry + DSSP.
"""
import numpy as np
import pandas as pd
from scipy.signal import stft as scipy_stft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import os

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'data')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'mathtext.fontset': 'dejavusans',
})

SIGMA_STAR = 1.5; E_THR = 0.10; HSPEC_THR = 0.4204
SS_COLORS = {'H': '#e74c3c', 'E': '#3498db', 'C': '#95a5a6'}
CASES = [
    {'tag': '2MLT_A', 'label': 'Melittin (2MLT_A)'},
    {'tag': '2F4K_A', 'label': 'Villin HP35 (2F4K_A)'},
    {'tag': '1TQG_A', 'label': 'Coiled-coil (1TQG_A)'},
    {'tag': '2K6O_A', 'label': 'Antimicrobial (2K6O_A)'},
]

def compute_stft(V_re, sigma):
    nperseg = int(round(6 * sigma))
    if nperseg % 2 == 0: nperseg += 1
    if nperseg > len(V_re):
        nperseg = len(V_re) if len(V_re) % 2 == 1 else len(V_re) - 1
    if nperseg < 3: nperseg = 3
    noverlap = nperseg - 1
    freqs, times, Zxx = scipy_stft(V_re, fs=1.0, window=('gaussian', sigma),
                                    nperseg=nperseg, noverlap=noverlap, boundary=None, padded=False)
    return freqs, times, np.abs(Zxx) ** 2

def compute_spectral_entropy(Sxx):
    K, T = Sxx.shape; H = np.full(T, np.nan); lK = np.log(K)
    if lK == 0: return H
    for t in range(T):
        col = Sxx[:, t]; s = col.sum()
        if s <= 0: continue
        p = col / s; m = p > 0
        H[t] = -np.sum(p[m] * np.log(p[m])) / lK
    return H

def align_hspec(times, H_spec, L):
    a = np.full(L, np.nan)
    for i, tv in enumerate(times):
        idx = int(round(tv))
        if 0 <= idx < L: a[idx] = H_spec[i]
    v = ~np.isnan(a)
    if v.sum() >= 2:
        xp = np.where(v)[0]; a = np.interp(np.arange(L), xp, a[v])
    return a

def draw_dssp(ax, ss, alpha=0.25):
    for i, s in enumerate(ss):
        ax.axvspan(i-0.5, i+0.5, color=SS_COLORS.get(s, '#ccc'), alpha=alpha, lw=0)

def main():
    seg_df = pd.read_csv(os.path.join(DATA, 'segmented_prediction_results.csv'))
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

    n_cases = len(CASES)  # 4
    n_cols = 2; n_rows = 2
    fig = plt.figure(figsize=(14, 10))
    outer = GridSpec(n_rows, n_cols, figure=fig, hspace=0.28, wspace=0.20,
                     left=0.06, right=0.98, top=0.97, bottom=0.05)

    case_axes = []  # list of 4-element lists
    for ci in range(n_cases):
        r, c = divmod(ci, n_cols)
        inner = GridSpecFromSubplotSpec(4, 1, subplot_spec=outer[r, c], hspace=0.12)
        axes = [fig.add_subplot(inner[j]) for j in range(4)]
        case_axes.append(axes)

    for ci, case in enumerate(CASES):
        tag = case['tag']
        geom = np.load(os.path.join(DATA, 'geometry', f'{tag}.npz'))
        dssp_full = np.load(os.path.join(DATA, 'dssp', f'{tag}.npy'), allow_pickle=True)
        ca = geom['ca_coords']; V_re = geom['V_re']; E = geom['E']
        tau = geom['tau']; N_ca = len(ca); L = len(V_re)
        dssp = dssp_full[2:N_ca-2][:L]
        tau_al = tau[:L] if len(tau) >= L else np.pad(tau, (0, L-len(tau)), constant_values=np.nan)

        _, times, Sxx = compute_stft(V_re, SIGMA_STAR)
        H_spec = align_hspec(times, compute_spectral_entropy(Sxx), L)

        row = seg_df[seg_df.chain_tag == tag]
        if len(row) == 0:
            print(f"  WARNING: {tag}not in segmented_prediction_results.csv")
            continue
        row = row.iloc[0]

        # ── Terminal output per case ──
        print(f"\n{'='*60}")
        print(f"Case {ci+1}: {case['label']}")
        print(f"{'='*60}")
        print(f"  N_ca={N_ca}, L_Vre={L}")
        print(f"  DSSP: H={np.sum(dssp=='H')}, E={np.sum(dssp=='E')}, C={np.sum(dssp=='C')}")
        print(f"  RMSD: baseline={row.rmsd_baseline:.2f}, "
              f"E={row.rmsd_E:.2f} ({int(row.nseg_E)} seg), "
              f"H_spec={row.rmsd_Hspec:.2f}({int(row.nseg_Hspec)} seg)")
        delta = row.rmsd_E - row.rmsd_Hspec
        print(f"  Δ(E - H_spec) = {delta:+.2f} Å "
              f"({'H_spec better' if delta > 0 else 'E better' if delta < 0 else 'same'})")
        sign_flips = np.sum(np.diff(np.sign(tau_al)) != 0)
        print(f"  τ: mean={np.nanmean(tau_al):.3f}, std={np.nanstd(tau_al):.3f}, sign flips={sign_flips}")
        n_E_cuts = np.sum(E > E_THR)
        n_H_cuts = np.sum(H_spec[~np.isnan(H_spec)] > HSPEC_THR) if np.any(~np.isnan(H_spec)) else 0
        print(f"  E: mean={np.mean(E):.4f}, max={np.max(E):.4f}, >{E_THR}: {n_E_cuts} residues")
        print(f"  H_spec: mean={np.nanmean(H_spec):.4f}, max={np.nanmax(H_spec):.4f}, "
              f">{HSPEC_THR:.3f}: {n_H_cuts} residues")

        x = np.arange(L); axes = case_axes[ci]

        # Row 0: V_re + DSSP
        ax = axes[0]; draw_dssp(ax, dssp)
        ax.plot(x, V_re, 'k-', lw=0.8); ax.set_ylabel('$V_{re}$', fontsize=8)
        ax.set_title(f'{case["label"]}  (N={N_ca})', fontsize=9, fontweight='bold', loc='left')
        ax.set_xlim(-0.5, L-0.5); ax.tick_params(labelsize=6); ax.set_xticklabels([])

        # Row 1: τ + sign flips
        ax = axes[1]; draw_dssp(ax, dssp)
        ax.plot(x, tau_al, 'k-', lw=0.8); ax.axhline(0, color='gray', lw=0.5, ls='--')
        sc = np.where(np.diff(np.sign(tau_al)))[0]
        if len(sc) > 0: ax.plot(sc+0.5, np.zeros(len(sc)), 'rv', ms=3)
        ax.set_ylabel(r'$\tau[n]$', fontsize=8)
        ax.set_xlim(-0.5, L-0.5); ax.tick_params(labelsize=6); ax.set_xticklabels([])

        # Row 2: E + threshold
        ax = axes[2]; draw_dssp(ax, dssp)
        ax.plot(x, E, 'k-', lw=0.8)
        ax.axhline(E_THR, color='red', lw=1.0, ls='--', label=f'θ={E_THR}')
        cuts_E = np.where(E > E_THR)[0]
        if len(cuts_E) > 0: ax.plot(cuts_E, E[cuts_E], 'r|', ms=5, markeredgewidth=1.2)
        ax.set_ylabel('$E[n]$', fontsize=8)
        rmsd_E = row['rmsd_E']; nseg_E = int(row['nseg_E'])
        ax.text(0.97, 0.90, f'RMSD={rmsd_E:.2f}Å, {nseg_E} seg', transform=ax.transAxes,
                fontsize=6, ha='right', va='top', bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.8))
        ax.set_xlim(-0.5, L-0.5); ax.tick_params(labelsize=6); ax.set_xticklabels([])

        # Row 3: H_spec + threshold
        ax = axes[3]; draw_dssp(ax, dssp)
        v = ~np.isnan(H_spec); ax.plot(x[v], H_spec[v], 'k-', lw=0.8)
        ax.axhline(HSPEC_THR, color='blue', lw=1.0, ls='--', label=f'θ*={HSPEC_THR:.3f}')
        cuts_H = np.where(H_spec > HSPEC_THR)[0]
        if len(cuts_H) > 0: ax.plot(cuts_H, H_spec[cuts_H], 'b|', ms=5, markeredgewidth=1.2)
        ax.set_ylabel('$H_{spec}$', fontsize=8)
        rmsd_H = row['rmsd_Hspec']; nseg_H = int(row['nseg_Hspec'])
        ax.text(0.97, 0.90, f'RMSD={rmsd_H:.2f}Å, {nseg_H} seg', transform=ax.transAxes,
                fontsize=6, ha='right', va='top', bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.8))
        ax.set_xlabel('Residue index', fontsize=8)
        ax.set_xlim(-0.5, L-0.5); ax.tick_params(labelsize=6)

    # DSSP legend on first case's first axis
    case_axes[0][0].legend(handles=[Patch(facecolor=SS_COLORS[k], alpha=0.4, label=v)
                                    for k, v in [('H','Helix'),('E','Sheet'),('C','Coil')]],
                           loc='upper left', fontsize=6, ncol=3, framealpha=0.8)

    out = os.path.join(BASE, 'figures', 'figure7.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=600, bbox_inches='tight'); plt.close(fig)
    print(f'Saved: {out}')

if __name__ == '__main__':
    main()

