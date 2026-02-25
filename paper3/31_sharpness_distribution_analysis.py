#!/usr/bin/env python3
"""
31_sharpness_distribution_analysis.py
======================================
Task L3.2a: Deep statistical analysis of phase-transition sharpness at
helix/non-helix boundaries.

Analyses:
  (1) Transition-width distribution & tail characterisation (tw > 3 residues)
  (2) H→C vs C→H directional asymmetry (Mann-Whitney U + effect size)
  (3) Correlation of sharpness metrics with mean E[n] at boundary
  (4) 4-panel summary figure

Input:
  - 3.0/data/phase_transition_sharpness.csv  (21107 boundaries from L3.1)

Output:
  - 3.0/data/sharpness_distribution_analysis.csv  (summary statistics table)
  - 3.0/figures/sharpness_distribution_analysis.png
"""

import numpy as np
import pandas as pd
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, spearmanr

# ── Paths ──
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'data')
FIG  = os.path.join(BASE, 'figures')
os.makedirs(FIG, exist_ok=True)

# ── Load data ──
df = pd.read_csv(os.path.join(DATA, 'phase_transition_sharpness.csv'))
print(f"Loaded {len(df)} boundaries")

# We use fc (spectral centroid) as primary metric; hs (spectral entropy) as secondary
# Drop rows where sigmoid fit failed (NaN transition_width)
df_fc = df.dropna(subset=['fc_transition_width']).copy()
df_hs = df.dropna(subset=['hs_transition_width']).copy()
print(f"Valid fc_transition_width: {len(df_fc)}, hs: {len(df_hs)}")

# ================================================================
# (1) Tail analysis: what are the ~5% boundaries with tw > 3?
# ================================================================
print("\n" + "="*60)
print("(1) TAIL ANALYSIS: fc_transition_width > 3 residues")
print("="*60)

tw = df_fc['fc_transition_width']
tail_mask = tw > 3
sharp_mask = tw <= 1
mid_mask = (tw > 1) & (tw <= 3)

n_total = len(df_fc)
n_sharp = sharp_mask.sum()
n_mid = mid_mask.sum()
n_tail = tail_mask.sum()
print(f"Sharp (≤1): {n_sharp} ({n_sharp/n_total*100:.1f}%)")
print(f"Intermediate (1-3]: {n_mid} ({n_mid/n_total*100:.1f}%)")
print(f"Tail (>3): {n_tail} ({n_tail/n_total*100:.1f}%)")

# Compare characteristics of tail vs sharp boundaries
tail_df = df_fc[tail_mask]
sharp_df = df_fc[sharp_mask]

compare_cols = ['helix_len', 'mean_E_bnd', 'fc_excursion', 'fc_max_grad']
print(f"\n{'Metric':<20} {'Sharp(≤1) median':>18} {'Tail(>3) median':>18} {'Ratio':>8}")
print("-"*68)
tail_stats = {}
for col in compare_cols:
    s_med = sharp_df[col].median()
    t_med = tail_df[col].median()
    ratio = t_med / s_med if s_med != 0 else np.nan
    print(f"{col:<20} {s_med:>18.4f} {t_med:>18.4f} {ratio:>8.2f}")
    tail_stats[col] = {'sharp_median': s_med, 'tail_median': t_med, 'ratio': ratio}

# Tail boundary direction breakdown
tail_dir = tail_df['bnd_dir'].value_counts()
print(f"\nTail direction: H->C = {tail_dir.get('H->C', 0)}, C->H = {tail_dir.get('C->H', 0)}")

# ================================================================
# (2) H→C vs C→H asymmetry
# ================================================================
print("\n" + "="*60)
print("(2) DIRECTIONAL ASYMMETRY: H->C vs C->H")
print("="*60)

hc = df_fc[df_fc['bnd_dir'] == 'H->C']
ch = df_fc[df_fc['bnd_dir'] == 'C->H']

metrics = ['fc_transition_width', 'fc_max_grad', 'fc_excursion', 'fc_sigmoid_k']
asym_results = []

print(f"\n{'Metric':<25} {'H->C med':>10} {'C->H med':>10} {'U-stat':>12} {'p-value':>12} {'rank-biserial':>14}")
print("-"*87)

for m in metrics:
    hc_vals = hc[m].dropna()
    ch_vals = ch[m].dropna()
    U, p = mannwhitneyu(hc_vals, ch_vals, alternative='two-sided')
    # rank-biserial correlation as effect size: r = 1 - 2U/(n1*n2)
    n1, n2 = len(hc_vals), len(ch_vals)
    r_rb = 1 - 2 * U / (n1 * n2)
    print(f"{m:<25} {hc_vals.median():>10.4f} {ch_vals.median():>10.4f} {U:>12.0f} {p:>12.2e} {r_rb:>14.4f}")
    asym_results.append({
        'metric': m, 'HC_median': hc_vals.median(), 'CH_median': ch_vals.median(),
        'U_stat': U, 'p_value': p, 'rank_biserial_r': r_rb
    })

# Also check with hs metrics
print("\n(Secondary: hs metrics)")
hs_hc = df_hs[df_hs['bnd_dir'] == 'H->C']
hs_ch = df_hs[df_hs['bnd_dir'] == 'C->H']
for m in ['hs_transition_width', 'hs_max_grad', 'hs_excursion']:
    hc_vals = hs_hc[m].dropna()
    ch_vals = hs_ch[m].dropna()
    U, p = mannwhitneyu(hc_vals, ch_vals, alternative='two-sided')
    n1, n2 = len(hc_vals), len(ch_vals)
    r_rb = 1 - 2 * U / (n1 * n2)
    print(f"{m:<25} {hc_vals.median():>10.4f} {ch_vals.median():>10.4f} {U:>12.0f} {p:>12.2e} {r_rb:>14.4f}")
    asym_results.append({
        'metric': m, 'HC_median': hc_vals.median(), 'CH_median': ch_vals.median(),
        'U_stat': U, 'p_value': p, 'rank_biserial_r': r_rb
    })

# ================================================================
# (3) Correlation with mean_E_bnd
# ================================================================
print("\n" + "="*60)
print("(3) CORRELATION: sharpness vs mean_E_bnd")
print("="*60)

corr_results = []
corr_metrics = ['fc_transition_width', 'fc_max_grad', 'fc_excursion',
                'hs_transition_width', 'hs_max_grad', 'hs_excursion', 'helix_len']

print(f"\n{'Metric':<25} {'ρ vs mean_E':>12} {'p-value':>12} {'N':>8}")
print("-"*60)

for m in corr_metrics:
    valid = df.dropna(subset=[m, 'mean_E_bnd'])
    rho, p = spearmanr(valid[m], valid['mean_E_bnd'])
    print(f"{m:<25} {rho:>12.4f} {p:>12.2e} {len(valid):>8}")
    corr_results.append({'metric': m, 'spearman_rho': rho, 'p_value': p, 'N': len(valid)})

# Also: transition_width vs helix_len
valid = df_fc.dropna(subset=['fc_transition_width', 'helix_len'])
rho_hl, p_hl = spearmanr(valid['fc_transition_width'], valid['helix_len'])
print(f"\nfc_tw vs helix_len: ρ={rho_hl:.4f}, p={p_hl:.2e}")

# ================================================================
# (4) 4-panel figure
# ================================================================
print("\n" + "="*60)
print("(4) Generating 4-panel figure...")
print("="*60)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Panel (a): Transition width distribution with tail highlighted
ax = axes[0, 0]
bins = np.concatenate([np.arange(0, 5, 0.25), [5, 7, 10, 20, 50]])
tw_vals = df_fc['fc_transition_width'].values
tw_clipped = np.clip(tw_vals, 0, 10)  # clip for visualization

# Histogram with two colors
ax.hist(tw_clipped[tw_vals <= 3], bins=np.arange(0, 10.5, 0.25),
        color='steelblue', alpha=0.8, label=f'Sharp (≤3 res): {(tw_vals<=3).sum()} ({(tw_vals<=3).mean()*100:.1f}%)')
ax.hist(tw_clipped[tw_vals > 3], bins=np.arange(0, 10.5, 0.25),
        color='tomato', alpha=0.8, label=f'Tail (>3 res): {(tw_vals>3).sum()} ({(tw_vals>3).mean()*100:.1f}%)')
ax.axvline(1.0, color='k', ls='--', lw=0.8, alpha=0.5)
ax.axvline(3.0, color='k', ls='--', lw=0.8, alpha=0.5)
ax.set_xlabel('Spectral centroid transition width (residues)')
ax.set_ylabel('Count')
ax.set_title('(a) Transition width distribution')
ax.legend(fontsize=8)
ax.set_xlim(0, 10)
ax.text(1.0, ax.get_ylim()[1]*0.9, '84.6%\n≤1 res', fontsize=7, ha='center', color='gray')

# Panel (b): H→C vs C→H box plots
ax = axes[0, 1]
hc_tw = hc['fc_transition_width'].values
ch_tw = ch['fc_transition_width'].values
# Use log scale for better visualization
bp = ax.boxplot([hc_tw[hc_tw < 50], ch_tw[ch_tw < 50]],
                labels=['H→C', 'C→H'], widths=0.5, patch_artist=True,
                showfliers=False, medianprops=dict(color='black', lw=2))
bp['boxes'][0].set_facecolor('coral')
bp['boxes'][1].set_facecolor('cornflowerblue')
ax.set_ylabel('Transition width (residues)')
ax.set_title('(b) Directional asymmetry')
# Add stats annotation
rho_asym = [r for r in asym_results if r['metric'] == 'fc_transition_width'][0]
sig_str = f"p={rho_asym['p_value']:.1e}" if rho_asym['p_value'] < 0.05 else "n.s."
ax.text(0.5, 0.95, f"Mann-Whitney {sig_str}\nr_rb={rho_asym['rank_biserial_r']:.3f}",
        transform=ax.transAxes, ha='center', va='top', fontsize=9,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Also show excursion comparison
ax2_inset = ax.inset_axes([0.55, 0.35, 0.4, 0.35])
hc_exc = hc['fc_excursion'].values
ch_exc = ch['fc_excursion'].values
bp2 = ax2_inset.boxplot([hc_exc, ch_exc], labels=['H→C', 'C→H'],
                         widths=0.5, patch_artist=True, showfliers=False,
                         medianprops=dict(color='black', lw=1.5))
bp2['boxes'][0].set_facecolor('coral')
bp2['boxes'][1].set_facecolor('cornflowerblue')
ax2_inset.set_ylabel('Excursion', fontsize=7)
ax2_inset.tick_params(labelsize=6)
ax2_inset.set_title('Excursion', fontsize=7)

# Panel (c): transition_width vs mean_E_bnd scatter
ax = axes[1, 0]
valid_c = df_fc.dropna(subset=['fc_transition_width', 'mean_E_bnd'])
x_e = valid_c['mean_E_bnd'].values
y_tw = valid_c['fc_transition_width'].values
# Clip for visualization
y_tw_clip = np.clip(y_tw, 0, 10)
ax.scatter(x_e, y_tw_clip, s=1, alpha=0.1, c='steelblue', rasterized=True)
# Binned median
e_bins = np.percentile(x_e, np.arange(0, 101, 10))
e_centers = 0.5 * (e_bins[:-1] + e_bins[1:])
tw_medians = []
for i in range(len(e_bins)-1):
    mask = (x_e >= e_bins[i]) & (x_e < e_bins[i+1])
    tw_medians.append(np.median(y_tw[mask]))
ax.plot(e_centers, tw_medians, 'ro-', lw=2, ms=5, label='Binned median')
rho_etc = [r for r in corr_results if r['metric'] == 'fc_transition_width'][0]
ax.text(0.95, 0.95, f"ρ={rho_etc['spearman_rho']:.3f}\np={rho_etc['p_value']:.1e}",
        transform=ax.transAxes, ha='right', va='top', fontsize=9,
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
ax.set_xlabel('mean E[n] at boundary')
ax.set_ylabel('Transition width (residues, clipped at 10)')
ax.set_title('(c) Transition width vs E[n]')
ax.legend(fontsize=8)

# Panel (d): max_grad vs mean_E_bnd scatter
ax = axes[1, 1]
valid_d = df_fc.dropna(subset=['fc_max_grad', 'mean_E_bnd'])
x_e2 = valid_d['mean_E_bnd'].values
y_mg = valid_d['fc_max_grad'].values
ax.scatter(x_e2, y_mg, s=1, alpha=0.1, c='darkgreen', rasterized=True)
# Binned median
e_bins2 = np.percentile(x_e2, np.arange(0, 101, 10))
e_centers2 = 0.5 * (e_bins2[:-1] + e_bins2[1:])
mg_medians = []
for i in range(len(e_bins2)-1):
    mask = (x_e2 >= e_bins2[i]) & (x_e2 < e_bins2[i+1])
    mg_medians.append(np.median(y_mg[mask]))
ax.plot(e_centers2, mg_medians, 'ro-', lw=2, ms=5, label='Binned median')
rho_mg = [r for r in corr_results if r['metric'] == 'fc_max_grad'][0]
ax.text(0.95, 0.95, f"ρ={rho_mg['spearman_rho']:.3f}\np={rho_mg['p_value']:.1e}",
        transform=ax.transAxes, ha='right', va='top', fontsize=9,
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
ax.set_xlabel('mean E[n] at boundary')
ax.set_ylabel('Spectral centroid max gradient')
ax.set_title('(d) Max gradient vs E[n]')
ax.legend(fontsize=8)

plt.tight_layout()
fig_path = os.path.join(FIG, 'sharpness_distribution_analysis.png')
plt.savefig(fig_path, dpi=600, bbox_inches='tight')
plt.close()
print(f"Saved figure: {fig_path}")

# ================================================================
# Save summary CSV
# ================================================================
rows = []

# Tail stats
for col, vals in tail_stats.items():
    rows.append({'category': 'tail_vs_sharp', 'metric': col, **vals})

# Asymmetry stats
for r in asym_results:
    rows.append({'category': 'asymmetry', **r})

# Correlation stats
for r in corr_results:
    rows.append({'category': 'correlation_with_E', **r})

# Distribution summary
rows.append({'category': 'distribution', 'metric': 'fc_tw_leq1_pct', 'value': n_sharp/n_total*100})
rows.append({'category': 'distribution', 'metric': 'fc_tw_1to3_pct', 'value': n_mid/n_total*100})
rows.append({'category': 'distribution', 'metric': 'fc_tw_gt3_pct', 'value': n_tail/n_total*100})
rows.append({'category': 'distribution', 'metric': 'fc_tw_median', 'value': tw.median()})
rows.append({'category': 'distribution', 'metric': 'fc_tw_mean', 'value': tw.mean()})
rows.append({'category': 'distribution', 'metric': 'fc_tw_vs_helix_len_rho', 'value': rho_hl})

out_csv = os.path.join(DATA, 'sharpness_distribution_analysis.csv')
pd.DataFrame(rows).to_csv(out_csv, index=False)
print(f"Saved summary: {out_csv}")

print("\n" + "="*60)
print("DONE. Key findings summary:")
print("="*60)
print(f"  - {n_sharp/n_total*100:.1f}% boundaries are sharp (≤1 residue)")
print(f"  - {n_tail/n_total*100:.1f}% are in the tail (>3 residues)")
print(f"  - Tail boundaries have median helix_len={tail_stats['helix_len']['tail_median']:.1f} "
      f"vs sharp={tail_stats['helix_len']['sharp_median']:.1f}")
print(f"  - Tail boundaries have median mean_E={tail_stats['mean_E_bnd']['tail_median']:.4f} "
      f"vs sharp={tail_stats['mean_E_bnd']['sharp_median']:.4f}")
tw_asym = [r for r in asym_results if r['metric'] == 'fc_transition_width'][0]
print(f"  - H→C vs C→H asymmetry: p={tw_asym['p_value']:.2e}, r_rb={tw_asym['rank_biserial_r']:.4f}")
print(f"  - fc_tw vs mean_E: ρ={rho_etc['spearman_rho']:.4f}")
print(f"  - fc_tw vs helix_len: ρ={rho_hl:.4f}")
