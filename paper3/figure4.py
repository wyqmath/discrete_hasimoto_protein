#!/usr/bin/env python3
"""
figure4.py — Figure 4: First-order geometric phase transition at helix-coil boundaries
Generates a 5-panel figure perfectly aligned with Section III.e.
Includes comprehensive terminal output to compare 'fc' vs 'hs' statistics.
"""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from scipy.optimize import curve_fit
from scipy.special import expit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'data')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'mathtext.fontset': 'dejavusans',
})
HALF_WIN = 10

def sigmoid(x, L, k, x0, b):
    return L * expit(k * (x - x0)) + b

def main():
    # ── Load data ──
    npz = np.load(os.path.join(DATA, 'phase_transition_sharpness.npz'), allow_pickle=True)
    profiles_HC_hs = npz['profiles_HC_hspec']
    df = pd.read_csv(os.path.join(DATA, 'phase_transition_sharpness.csv'))
    
    df_fc = df.dropna(subset=['fc_transition_width']).copy()
    df_hs = df.dropna(subset=['hs_transition_width']).copy()

    # =========================================================================
    # ── Terminal output: DIAGNOSTIC REPORT (To find where differences came from)
    # =========================================================================
    print("=" * 70)
    print("PHASE TRANSITION SHARPNESS: DATASET DIAGNOSTICS")
    print("=" * 70)
    print(f"Total boundaries: {len(df)}")
    print(f"Valid fc_transition_width: {len(df_fc)}")
    print(f"Valid hs_transition_width: {len(df_hs)}")

    for prefix, dfsub in [('fc', df_fc), ('hs', df_hs)]:
        print(f"\n=== {'Spectral Centroid (fc)' if prefix=='fc' else 'Spectral Entropy (hs)'} Sharpness ===")
        for col in [f'{prefix}_transition_width', f'{prefix}_max_grad', f'{prefix}_excursion']:
            if col in dfsub.columns:
                vals = dfsub[col].dropna()
                print(f"  {col:25s}: N={len(vals)}, median={vals.median():.4f}, mean={vals.mean():.4f}")

    print(f"\n{'='*70}")
    print("TAIL ANALYSIS COMPARISON (<=1, 1-3, >3)")
    print(f"{'='*70}")
    for prefix, dfsub in [('fc', df_fc), ('hs', df_hs)]:
        tw = dfsub[f'{prefix}_transition_width']
        n_total = len(tw)
        n_sharp = (tw <= 1).sum()
        n_mid = ((tw > 1) & (tw <= 3)).sum()
        n_tail = (tw > 3).sum()
        print(f"[{prefix.upper()}] Sharp (<=1): {n_sharp} ({n_sharp/n_total*100:.1f}%) | "
              f"Mid (1-3]: {n_mid} ({n_mid/n_total*100:.1f}%) | "
              f"Tail (>3): {n_tail} ({n_tail/n_total*100:.1f}%)")
        
    print(f"\n{'='*70}")
    print("DIRECTIONAL ASYMMETRY COMPARISON: H->C vs C->H")
    print(f"{'='*70}")
    for prefix, dfsub in [('fc', df_fc), ('hs', df_hs)]:
        hc_vals = dfsub[dfsub['bnd_dir']=='H->C'][f'{prefix}_transition_width'].dropna()
        ch_vals = dfsub[dfsub['bnd_dir']=='C->H'][f'{prefix}_transition_width'].dropna()
        U, p = mannwhitneyu(hc_vals, ch_vals, alternative='two-sided')
        print(f"[{prefix.upper()}] H->C med={hc_vals.median():.4f}, C->H med={ch_vals.median():.4f}, p={p:.2e}")

    print(f"\n{'='*70}")
    print("CORRELATION WITH HELIX LENGTH")
    print(f"{'='*70}")
    for prefix, dfsub in [('fc', df_fc), ('hs', df_hs)]:
        vc = dfsub.dropna(subset=[f'{prefix}_transition_width', 'helix_len'])
        rho, p = spearmanr(vc[f'{prefix}_transition_width'], vc['helix_len'])
        print(f"[{prefix.upper()}] vs helix_len: rho={rho:.4f}, p={p:.2e}")

    # =========================================================================
    # ── Figure Generation (Strictly using H_spec data, identical to before)
    # =========================================================================
    tw = df_hs['hs_transition_width']
    pct_sharp = (tw <= 1).sum() / len(tw) * 100

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 6, hspace=0.35, wspace=0.8)
    axA = fig.add_subplot(gs[0, 1:3])
    axB = fig.add_subplot(gs[0, 3:5])
    axC = fig.add_subplot(gs[1, 0:2])
    axD = fig.add_subplot(gs[1, 2:4])
    axE = fig.add_subplot(gs[1, 4:6])

    # ═══ (a) Representative sigmoid fit ═══
    x_pos = np.arange(2 * HALF_WIN + 1) - HALF_WIN
    arr_hs = np.array(profiles_HC_hs)
    m_hs = np.nanmean(arr_hs, axis=0)
    
    fit_mask = (x_pos >= -4) & (x_pos <= 4)
    popt, _ = curve_fit(
        sigmoid, x_pos[fit_mask], m_hs[fit_mask], 
        p0=[0.05, 10, 0, 0.45], 
        bounds=([0, 0.1, -2, 0.3], [0.3, 100, 2, 0.6])
    )
    L, k, x0, b = popt
    fit_w = 2 * np.log(4) / abs(k)
    
    axA.plot(x_pos, m_hs, 'ko', markersize=5, label='Mean $H_{spec}$')
    x_smooth = np.linspace(-HALF_WIN, HALF_WIN, 200)
    axA.plot(x_smooth, sigmoid(x_smooth, *popt), 'r-', lw=2.5, label=f'Sigmoid fit ($w \\approx {fit_w:.3f}$)')
    axA.axvline(0, color='gray', ls='--', lw=1)
    axA.set_xlabel('Residue offset from boundary')
    axA.set_ylabel('$H_{spec}$')
    axA.set_title('(a)', fontsize=12)
    axA.legend(fontsize=10)

    # ═══ (b) Transition width distribution ═══
    tw_hsc = np.clip(tw.values, 0, 10)
    n, bins, patches = axB.hist(tw_hsc, bins=40, color='lightgray', edgecolor='white')
    for c, p in zip(bins, patches):
        if c <= 1.0:
            p.set_facecolor('steelblue')
            p.set_alpha(0.8)
    
    axB.axvline(1.0, color='red', ls='--', lw=2, label=f'$w \\leq 1$ res ({pct_sharp:.1f}%)')
    axB.set_xlabel('Spectral entropy transition width w (residues)')
    axB.set_ylabel('Count')
    axB.set_title('(b)', fontsize=12)
    axB.legend(fontsize=10)

    # ═══ (c) Directional asymmetry (H->C vs C->H) ═══
    hc = df_hs[df_hs['bnd_dir']=='H->C']['hs_transition_width'].dropna()
    ch = df_hs[df_hs['bnd_dir']=='C->H']['hs_transition_width'].dropna()
    
    bp = axC.boxplot([hc[hc<5], ch[ch<5]], tick_labels=['Helix Exit\n(H→C)', 'Helix Entry\n(C→H)'], 
                     widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color='black', lw=2))
    bp['boxes'][0].set_facecolor('coral')
    bp['boxes'][1].set_facecolor('cornflowerblue')
    
    U, p_val = mannwhitneyu(hc, ch, alternative='two-sided')
    axC.text(0.5, 0.95, f"Mann-Whitney\n$p = {p_val:.1e}$", transform=axC.transAxes, ha='center', va='top',
            fontsize=10, bbox=dict(boxstyle='round', fc='white', alpha=0.8))
    axC.set_ylabel('Transition width w (residues)')
    axC.set_title('(c)', fontsize=12)

    # ═══ (d) Independence from Helix Length ═══
    vd = df_hs[['helix_len', 'hs_transition_width']].dropna()
    axD.scatter(vd['helix_len'], vd['hs_transition_width'].clip(upper=10), alpha=0.05, s=5, color='seagreen')
    
    rho_hl, p_hl = spearmanr(vd['hs_transition_width'], vd['helix_len'])
    bins_hl = [1, 5, 10, 15, 20, 30, 50, 100]
    bc, bm = [], []
    for i in range(len(bins_hl)-1):
        mk = (vd['helix_len']>=bins_hl[i]) & (vd['helix_len']<bins_hl[i+1])
        if mk.sum()>10:
            bc.append((bins_hl[i]+bins_hl[i+1])/2)
            bm.append(vd.loc[mk, 'hs_transition_width'].median())
    axD.plot(bc, bm, 'ro-', lw=2, ms=5, label='Binned median')
    
    axD.text(0.95, 0.95, f"Spearman $\\rho = {rho_hl:.3f}$", transform=axD.transAxes, ha='right', va='top',
            fontsize=10, bbox=dict(boxstyle='round', fc='white', alpha=0.8))
    axD.set_xlabel('Adjacent helix length (residues)')
    axD.set_ylabel('Transition width w (residues)')
    axD.set_title('(d)', fontsize=12)
    axD.legend(loc='lower right')

    # ═══ (e) The Physical Nature of the Tail (Excursion) ═══
    # 统一使用 hs_excursion (Spectral Entropy Excursion)
    df_exc = df_hs.dropna(subset=['hs_excursion'])
    sharp_exc = df_exc[df_exc['hs_transition_width'] <= 3]['hs_excursion']
    tail_exc = df_exc[df_exc['hs_transition_width'] > 3]['hs_excursion']
    
    med_sharp = sharp_exc.median()
    med_tail = tail_exc.median()
    ratio = med_tail / med_sharp if med_sharp != 0 else 0
    
    bp_e = axE.boxplot([sharp_exc, tail_exc], tick_labels=['Sharp\n($w \\leq 3$)', 'Tail\n($w > 3$)'],
                       widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color='black', lw=2))
    bp_e['boxes'][0].set_facecolor('lightgray')
    bp_e['boxes'][1].set_facecolor('tomato')
    
    axE.text(0.5, 0.95, f"$\\approx {ratio:.1f}\\times$ larger\n({med_tail:.3f} vs {med_sharp:.3f})", 
             transform=axE.transAxes, ha='center', va='top',
             fontsize=10, fontweight='bold', color='darkred')
    
    # 纵坐标标签改为 Spectral entropy excursion
    axE.set_ylabel('Spectral entropy excursion $|L|$') 
    axE.set_title('(e)', fontsize=12)

    # ── Save Figure ──
    out = os.path.join(BASE, 'figures', 'figure4.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=600, bbox_inches='tight')
    print(f'\nSUCCESS! Saved optimized figure to: {out}')

if __name__ == '__main__':
    main()