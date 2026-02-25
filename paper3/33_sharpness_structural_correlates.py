#!/usr/bin/env python3
"""
33_sharpness_structural_correlates.py
======================================
Task L3.3b: Correlate phase-transition sharpness with structural features
using DSSP 8-class annotations.

Analyses:
  (1) Helix type: α-helix (H) vs 3₁₀-helix (G) vs π-helix (I)
      — compare fc_transition_width distributions
  (2) Adjacent non-helix SS: sheet (E/B) vs coil (T/S/C)
      — compare sharpness at H↔sheet vs H↔coil boundaries
  (3) Helix length strata: short(3-4) / medium(5-10) / long(11-20) / extra-long(>20)
      — transition_width distributions + Mann-Whitney tests
  (4) 4-panel summary figure

Input:
  - 3.0/data/phase_transition_sharpness.csv  (21107 boundaries)
  - 3.0/data/dssp8/{chain_id}.npy            (8-class DSSP per chain)

Output:
  - 3.0/data/sharpness_structural_correlates.csv
  - 3.0/figures/sharpness_structural_correlates.png
"""

import numpy as np
import pandas as pd
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, kruskal, spearmanr

# ── Paths ──
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'data')
DSSP8_DIR = os.path.join(DATA, 'dssp8')
FIG = os.path.join(BASE, 'figures')
os.makedirs(FIG, exist_ok=True)

# ── Load boundary data ──
df = pd.read_csv(os.path.join(DATA, 'phase_transition_sharpness.csv'))
print(f"Loaded {len(df)} boundaries")

# Drop rows with NaN transition_width
df = df.dropna(subset=['fc_transition_width']).copy()
print(f"Valid fc_transition_width: {len(df)}")

# ================================================================
# Annotate each boundary with dssp8 structural features
# ================================================================
print("\n" + "=" * 60)
print("Annotating boundaries with DSSP 8-class features...")
print("=" * 60)

helix_types = []    # dominant helix type: H, G, or I
adj_ss_types = []   # adjacent non-helix SS: 'sheet' or 'coil'
adj_ss_raw = []     # raw dssp8 label of adjacent non-helix residue

DSSP8_OFFSET = 2  # dssp8 index = bnd_pos + 2 (V_re frame offset)

n_missing = 0
drop_idx = []

for idx, row in df.iterrows():
    chain_id = row['chain_id']
    bnd_pos = int(row['bnd_pos'])
    bnd_dir = row['bnd_dir']
    helix_len = int(row['helix_len'])

    dssp8_path = os.path.join(DSSP8_DIR, f"{chain_id}.npy")
    if not os.path.exists(dssp8_path):
        n_missing += 1
        drop_idx.append(idx)
        continue

    d8 = np.load(dssp8_path)
    N = len(d8)

    # --- Determine helix residue range in dssp8 frame ---
    if bnd_dir == 'H->C':
        # Helix ends at bnd_pos (V_re frame) → dssp8 index = bnd_pos + DSSP8_OFFSET
        # Helix spans [bnd_pos - helix_len + 1, bnd_pos] in V_re frame
        h_end_d8 = bnd_pos + DSSP8_OFFSET
        h_start_d8 = h_end_d8 - helix_len + 1
        # Non-helix side: bnd_pos + 1 in V_re → dssp8 index = bnd_pos + DSSP8_OFFSET + 1
        adj_d8 = bnd_pos + DSSP8_OFFSET + 1
    else:  # C->H
        # Helix starts at bnd_pos + 1 (V_re frame) → dssp8 index = bnd_pos + DSSP8_OFFSET + 1
        h_start_d8 = bnd_pos + DSSP8_OFFSET + 1
        h_end_d8 = h_start_d8 + helix_len - 1
        # Non-helix side: bnd_pos in V_re → dssp8 index = bnd_pos + DSSP8_OFFSET
        adj_d8 = bnd_pos + DSSP8_OFFSET

    # Clamp to valid range
    h_start_d8 = max(0, h_start_d8)
    h_end_d8 = min(N - 1, h_end_d8)
    adj_d8 = max(0, min(N - 1, adj_d8))

    # --- Helix type: dominant among H/G/I in the helix segment ---
    helix_seg = d8[h_start_d8:h_end_d8 + 1]
    counts = {'H': 0, 'G': 0, 'I': 0}
    for r in helix_seg:
        if r in counts:
            counts[r] += 1
    dominant = max(counts, key=counts.get)
    # If no H/G/I found (shouldn't happen but safety), mark as 'H'
    if counts[dominant] == 0:
        dominant = 'H'
    helix_types.append(dominant)

    # --- Adjacent non-helix SS type ---
    adj_label = d8[adj_d8]
    adj_ss_raw.append(adj_label)
    if adj_label in ('E', 'B'):
        adj_ss_types.append('sheet')
    else:
        adj_ss_types.append('coil')  # T, S, C, or even H/G/I at boundary

# Drop boundaries with missing dssp8
if drop_idx:
    df = df.drop(drop_idx).reset_index(drop=True)
    print(f"Dropped {n_missing} boundaries (missing dssp8)")

df['helix_type'] = helix_types
df['adj_ss'] = adj_ss_types
df['adj_ss_raw'] = adj_ss_raw

print(f"\nHelix type distribution:")
for ht in ['H', 'G', 'I']:
    n = (df['helix_type'] == ht).sum()
    print(f"  {ht}: {n} ({n/len(df)*100:.1f}%)")

print(f"\nAdjacent SS distribution:")
for ss in ['sheet', 'coil']:
    n = (df['adj_ss'] == ss).sum()
    print(f"  {ss}: {n} ({n/len(df)*100:.1f}%)")
print(f"Adjacent SS raw labels:")
for lab in sorted(df['adj_ss_raw'].unique()):
    n = (df['adj_ss_raw'] == lab).sum()
    print(f"  {lab}: {n} ({n/len(df)*100:.1f}%)")

# ── Helix length strata ──
def helix_len_stratum(h):
    if h <= 4:
        return 'short (3-4)'
    elif h <= 10:
        return 'medium (5-10)'
    elif h <= 20:
        return 'long (11-20)'
    else:
        return 'x-long (>20)'

df['helix_len_stratum'] = df['helix_len'].apply(helix_len_stratum)

tw = df['fc_transition_width']

# ================================================================
# (1) Helix type analysis: α (H) vs 3₁₀ (G) vs π (I)
# ================================================================
print("\n" + "=" * 60)
print("(1) HELIX TYPE: α (H) vs 3₁₀ (G) vs π (I)")
print("=" * 60)

for ht in ['H', 'G', 'I']:
    sub = df[df['helix_type'] == ht]['fc_transition_width']
    print(f"  {ht}: N={len(sub)}, median={sub.median():.4f}, "
          f"mean={sub.mean():.4f}, IQR=[{sub.quantile(0.25):.4f}, {sub.quantile(0.75):.4f}]")

# H vs G comparison (main comparison; I is too rare)
tw_H = df[df['helix_type'] == 'H']['fc_transition_width']
tw_G = df[df['helix_type'] == 'G']['fc_transition_width']
if len(tw_G) >= 10:
    stat_HG, p_HG = mannwhitneyu(tw_H, tw_G, alternative='two-sided')
    # rank-biserial effect size
    r_HG = 1 - 2 * stat_HG / (len(tw_H) * len(tw_G))
    print(f"\n  H vs G: Mann-Whitney U={stat_HG:.0f}, p={p_HG:.2e}, rank-biserial r={r_HG:.4f}")

# Kruskal-Wallis across all 3 (if I has enough)
tw_I = df[df['helix_type'] == 'I']['fc_transition_width']
groups_ht = [tw_H.values, tw_G.values]
labels_ht = ['H', 'G']
if len(tw_I) >= 5:
    groups_ht.append(tw_I.values)
    labels_ht.append('I')
    stat_kw, p_kw = kruskal(*groups_ht)
    print(f"  Kruskal-Wallis (H/G/I): H={stat_kw:.2f}, p={p_kw:.2e}")

# ================================================================
# (2) Adjacent SS: sheet vs coil
# ================================================================
print("\n" + "=" * 60)
print("(2) ADJACENT SS: sheet (E/B) vs coil (T/S/C)")
print("=" * 60)

tw_sheet = df[df['adj_ss'] == 'sheet']['fc_transition_width']
tw_coil = df[df['adj_ss'] == 'coil']['fc_transition_width']

for label, sub in [('sheet', tw_sheet), ('coil', tw_coil)]:
    print(f"  {label}: N={len(sub)}, median={sub.median():.4f}, "
          f"mean={sub.mean():.4f}, IQR=[{sub.quantile(0.25):.4f}, {sub.quantile(0.75):.4f}]")

stat_sc, p_sc = mannwhitneyu(tw_sheet, tw_coil, alternative='two-sided')
r_sc = 1 - 2 * stat_sc / (len(tw_sheet) * len(tw_coil))
print(f"\n  sheet vs coil: Mann-Whitney U={stat_sc:.0f}, p={p_sc:.2e}, rank-biserial r={r_sc:.4f}")

# Also break down by raw adjacent label
print("\n  By raw adjacent label:")
for lab in sorted(df['adj_ss_raw'].unique()):
    sub = df[df['adj_ss_raw'] == lab]['fc_transition_width']
    if len(sub) >= 10:
        print(f"    {lab}: N={len(sub)}, median={sub.median():.4f}, mean={sub.mean():.4f}")

# ================================================================
# (3) Helix length strata
# ================================================================
print("\n" + "=" * 60)
print("(3) HELIX LENGTH STRATA")
print("=" * 60)

strata_order = ['short (3-4)', 'medium (5-10)', 'long (11-20)', 'x-long (>20)']
strata_data = {}
for s in strata_order:
    sub = df[df['helix_len_stratum'] == s]['fc_transition_width']
    strata_data[s] = sub
    print(f"  {s}: N={len(sub)}, median={sub.median():.4f}, "
          f"mean={sub.mean():.4f}, IQR=[{sub.quantile(0.25):.4f}, {sub.quantile(0.75):.4f}]")

# Pairwise Mann-Whitney between adjacent strata
print("\n  Pairwise Mann-Whitney (adjacent strata):")
for i in range(len(strata_order) - 1):
    s1, s2 = strata_order[i], strata_order[i + 1]
    d1, d2 = strata_data[s1], strata_data[s2]
    stat, p = mannwhitneyu(d1, d2, alternative='two-sided')
    r = 1 - 2 * stat / (len(d1) * len(d2))
    print(f"    {s1} vs {s2}: U={stat:.0f}, p={p:.2e}, r={r:.4f}")

# Kruskal-Wallis across all strata
stat_kw_len, p_kw_len = kruskal(*[strata_data[s].values for s in strata_order])
print(f"\n  Kruskal-Wallis (all strata): H={stat_kw_len:.2f}, p={p_kw_len:.2e}")

# Spearman correlation: helix_len vs transition_width
rho_len, p_len = spearmanr(df['helix_len'], df['fc_transition_width'])
print(f"  Spearman ρ(helix_len, tw): {rho_len:.4f}, p={p_len:.2e}")

# ================================================================
# (4) Interaction: helix type × direction
# ================================================================
print("\n" + "=" * 60)
print("(4) INTERACTION: helix type × direction")
print("=" * 60)

for ht in ['H', 'G']:
    for d in ['H->C', 'C->H']:
        sub = df[(df['helix_type'] == ht) & (df['bnd_dir'] == d)]['fc_transition_width']
        print(f"  {ht} / {d}: N={len(sub)}, median={sub.median():.4f}, mean={sub.mean():.4f}")

# ================================================================
# Save summary CSV
# ================================================================
print("\n" + "=" * 60)
print("Saving results...")
print("=" * 60)

summary_rows = []

# Helix type summary
for ht in ['H', 'G', 'I']:
    sub = df[df['helix_type'] == ht]['fc_transition_width']
    if len(sub) > 0:
        summary_rows.append({
            'category': 'helix_type', 'group': ht,
            'N': len(sub), 'median_tw': sub.median(), 'mean_tw': sub.mean(),
            'q25_tw': sub.quantile(0.25), 'q75_tw': sub.quantile(0.75),
            'pct_le1': (sub <= 1).mean() * 100, 'pct_le2': (sub <= 2).mean() * 100
        })

# Adjacent SS summary
for ss in ['sheet', 'coil']:
    sub = df[df['adj_ss'] == ss]['fc_transition_width']
    summary_rows.append({
        'category': 'adj_ss', 'group': ss,
        'N': len(sub), 'median_tw': sub.median(), 'mean_tw': sub.mean(),
        'q25_tw': sub.quantile(0.25), 'q75_tw': sub.quantile(0.75),
        'pct_le1': (sub <= 1).mean() * 100, 'pct_le2': (sub <= 2).mean() * 100
    })

# Helix length strata summary
for s in strata_order:
    sub = strata_data[s]
    summary_rows.append({
        'category': 'helix_len', 'group': s,
        'N': len(sub), 'median_tw': sub.median(), 'mean_tw': sub.mean(),
        'q25_tw': sub.quantile(0.25), 'q75_tw': sub.quantile(0.75),
        'pct_le1': (sub <= 1).mean() * 100, 'pct_le2': (sub <= 2).mean() * 100
    })

# Direction × helix type
for ht in ['H', 'G']:
    for d in ['H->C', 'C->H']:
        sub = df[(df['helix_type'] == ht) & (df['bnd_dir'] == d)]['fc_transition_width']
        summary_rows.append({
            'category': f'type_x_dir', 'group': f'{ht}/{d}',
            'N': len(sub), 'median_tw': sub.median(), 'mean_tw': sub.mean(),
            'q25_tw': sub.quantile(0.25), 'q75_tw': sub.quantile(0.75),
            'pct_le1': (sub <= 1).mean() * 100, 'pct_le2': (sub <= 2).mean() * 100
        })

df_summary = pd.DataFrame(summary_rows)
csv_path = os.path.join(DATA, 'sharpness_structural_correlates.csv')
df_summary.to_csv(csv_path, index=False)
print(f"Saved: {csv_path} ({len(df_summary)} rows)")

# ================================================================
# (5) 4-panel figure
# ================================================================
print("\nGenerating figure...")

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Phase-transition sharpness vs structural features', fontsize=14, y=0.98)

# --- Panel A: Helix type violin plot ---
ax = axes[0, 0]
ht_labels = ['H (α)', 'G (3₁₀)']
ht_data = [tw_H.values, tw_G.values]
if len(tw_I) >= 5:
    ht_labels.append('I (π)')
    ht_data.append(tw_I.values)

parts = ax.violinplot(ht_data, positions=range(len(ht_labels)),
                      showmedians=True, showextrema=False)
for pc in parts['bodies']:
    pc.set_alpha(0.6)
# Overlay box plots
bp = ax.boxplot(ht_data, positions=range(len(ht_labels)),
                widths=0.15, showfliers=False, patch_artist=True,
                boxprops=dict(facecolor='white', alpha=0.8),
                medianprops=dict(color='red', linewidth=2))
ax.set_xticks(range(len(ht_labels)))
ax.set_xticklabels(ht_labels)
ax.set_ylabel('Transition width (residues)')
ax.set_title('(A) By helix type')
# Add N counts
for i, (lab, d) in enumerate(zip(ht_labels, ht_data)):
    ax.text(i, ax.get_ylim()[1] * 0.92, f'N={len(d)}', ha='center', fontsize=9, color='gray')

# --- Panel B: Adjacent SS violin plot ---
ax = axes[0, 1]
adj_labels = ['H↔sheet', 'H↔coil']
adj_data = [tw_sheet.values, tw_coil.values]

parts = ax.violinplot(adj_data, positions=range(2),
                      showmedians=True, showextrema=False)
for pc in parts['bodies']:
    pc.set_alpha(0.6)
bp = ax.boxplot(adj_data, positions=range(2),
                widths=0.15, showfliers=False, patch_artist=True,
                boxprops=dict(facecolor='white', alpha=0.8),
                medianprops=dict(color='red', linewidth=2))
ax.set_xticks(range(2))
ax.set_xticklabels(adj_labels)
ax.set_ylabel('Transition width (residues)')
ax.set_title('(B) By adjacent SS type')
# p-value annotation
y_max = max(tw_sheet.quantile(0.95), tw_coil.quantile(0.95))
ax.text(0.5, y_max * 1.05, f'p={p_sc:.1e}\nr={r_sc:.3f}',
        ha='center', fontsize=9, color='darkred')
for i, (lab, d) in enumerate(zip(adj_labels, adj_data)):
    ax.text(i, ax.get_ylim()[1] * 0.92, f'N={len(d)}', ha='center', fontsize=9, color='gray')

# --- Panel C: Helix length strata violin plot ---
ax = axes[1, 0]
len_labels_short = ['3-4', '5-10', '11-20', '>20']
len_data = [strata_data[s].values for s in strata_order]

parts = ax.violinplot(len_data, positions=range(4),
                      showmedians=True, showextrema=False)
for pc in parts['bodies']:
    pc.set_alpha(0.6)
bp = ax.boxplot(len_data, positions=range(4),
                widths=0.15, showfliers=False, patch_artist=True,
                boxprops=dict(facecolor='white', alpha=0.8),
                medianprops=dict(color='red', linewidth=2))
ax.set_xticks(range(4))
ax.set_xticklabels(len_labels_short)
ax.set_xlabel('Helix length (residues)')
ax.set_ylabel('Transition width (residues)')
ax.set_title('(C) By helix length')
for i, d in enumerate(len_data):
    ax.text(i, ax.get_ylim()[1] * 0.92, f'N={len(d)}', ha='center', fontsize=9, color='gray')

# --- Panel D: CDF comparison (helix type + adj SS) ---
ax = axes[1, 1]
tw_max = 5.0  # truncate CDF at 5 residues for clarity
x_cdf = np.linspace(0, tw_max, 500)

# Helix type CDFs
for ht, lab, ls in [('H', 'α-helix', '-'), ('G', '3₁₀-helix', '--')]:
    sub = df[df['helix_type'] == ht]['fc_transition_width'].values
    cdf = np.array([np.mean(sub <= x) for x in x_cdf])
    ax.plot(x_cdf, cdf, ls=ls, lw=2, label=lab)

# Adjacent SS CDFs
for ss, lab, ls in [('sheet', 'H↔sheet', ':'), ('coil', 'H↔coil', '-.')]:
    sub = df[df['adj_ss'] == ss]['fc_transition_width'].values
    cdf = np.array([np.mean(sub <= x) for x in x_cdf])
    ax.plot(x_cdf, cdf, ls=ls, lw=2, label=lab)

ax.axhline(0.9, color='gray', ls=':', lw=0.8, alpha=0.5)
ax.axvline(1.0, color='gray', ls=':', lw=0.8, alpha=0.5)
ax.axvline(2.0, color='gray', ls=':', lw=0.8, alpha=0.5)
ax.set_xlabel('Transition width (residues)')
ax.set_ylabel('Cumulative fraction')
ax.set_title('(D) CDF comparison')
ax.legend(fontsize=9, loc='lower right')
ax.set_xlim(0, tw_max)
ax.set_ylim(0, 1.02)

plt.tight_layout(rect=[0, 0, 1, 0.96])
fig_path = os.path.join(FIG, 'sharpness_structural_correlates.png')
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved: {fig_path}")

print("\nDone.")
