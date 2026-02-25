#!/usr/bin/env python3
"""
23_piecewise_stationary_model.py
================================
Task L1.1: Build a piecewise-stationary signal model for V_re[n].

Model:
    V_re[n] = μ_s + ε_s[n],   s ∈ {helix, sheet, coil}
    where ε_s ~ N(0, σ²_s)

Input:
    3.0/data/dataset_index.csv          — chain list
    3.0/data/geometry/{tag}.npz         — per-chain V_re, E, kappa, tau
    3.0/data/hspec_sigma1.5.npz         — DSSP labels (aligned)

Output:
    3.0/data/piecewise_stationary_model.npz  — fitted parameters + pooled V_re
    3.0/figures/piecewise_stationary_model.png — distribution comparison figure
"""

import numpy as np
import pandas as pd
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

# ── Paths ──
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'data')
FIG  = os.path.join(BASE, 'figures')

# ── Load aligned labels and chain IDs from hspec file ──
print("Loading aligned data...")
hspec_data = np.load(os.path.join(DATA, 'hspec_sigma1.5.npz'), allow_pickle=True)
labels_all = hspec_data['labels_all']   # 'H', 'E', 'C'
E_all      = hspec_data['E_all']
chain_ids  = hspec_data['chain_ids']

# ── Load V_re for all chains (aligned to match hspec data) ──
print("Loading V_re from geometry files...")
index = pd.read_csv(os.path.join(DATA, 'dataset_index.csv'))

# Build V_re array aligned to hspec_all
Vre_all = np.full(len(labels_all), np.nan)
pos = 0
unique_chains = []
seen = set()
for cid in chain_ids:
    if cid not in seen:
        seen.add(cid)
        unique_chains.append(cid)

for chain_tag in unique_chains:
    # Find geometry file
    # chain_tag format: '5D8V_A'
    geom_path = os.path.join(DATA, 'geometry', f'{chain_tag}.npz')
    if not os.path.exists(geom_path):
        # Try alternate naming
        parts = chain_tag.split('_')
        if len(parts) == 2:
            geom_path = os.path.join(DATA, 'geometry', f'{parts[0]}_{parts[1]}.npz')

    mask = chain_ids == chain_tag
    n_res = mask.sum()

    if os.path.exists(geom_path):
        geom = np.load(geom_path)
        Vre = geom['V_re']
        # V_re should have same length as aligned residues for this chain
        if len(Vre) == n_res:
            Vre_all[mask] = Vre
        else:
            # Possible trimming mismatch — skip
            pass

valid = ~np.isnan(Vre_all)
print(f"Total residues: {len(Vre_all)}, with valid V_re: {valid.sum()}")

Vre_valid   = Vre_all[valid]
labels_valid = labels_all[valid]
E_valid     = E_all[valid]

# ── Partition by secondary structure ──
mask_H = labels_valid == 'H'
mask_E = labels_valid == 'E'
mask_C = labels_valid == 'C'

Vre_H = Vre_valid[mask_H]
Vre_E = Vre_valid[mask_E]
Vre_C = Vre_valid[mask_C]

print(f"\nResidue counts:")
print(f"  Helix (H): {len(Vre_H)}")
print(f"  Sheet (E): {len(Vre_E)}")
print(f"  Coil  (C): {len(Vre_C)}")

# ── Fit model parameters ──
params = {}
for name, data in [('helix', Vre_H), ('sheet', Vre_E), ('coil', Vre_C)]:
    mu = np.mean(data)
    sigma2 = np.var(data)
    sigma = np.std(data)
    median = np.median(data)
    skew = stats.skew(data)
    kurt = stats.kurtosis(data)  # excess kurtosis
    params[name] = {
        'mu': mu, 'sigma2': sigma2, 'sigma': sigma,
        'median': median, 'skew': skew, 'kurtosis': kurt,
        'n': len(data)
    }
    print(f"\n{name}:")
    print(f"  μ = {mu:.6f}")
    print(f"  σ² = {sigma2:.6f}")
    print(f"  σ = {sigma:.6f}")
    print(f"  median = {median:.6f}")
    print(f"  skewness = {skew:.4f}")
    print(f"  excess kurtosis = {kurt:.4f}")

# ── Fisher discriminant ratio d² between helix and non-helix ──
# Binary: helix vs non-helix
Vre_nonH = Vre_valid[~mask_H]
mu_H = params['helix']['mu']
mu_nonH = np.mean(Vre_nonH)
var_H = params['helix']['sigma2']
var_nonH = np.var(Vre_nonH)
d2_binary = (mu_nonH - mu_H)**2 / (var_H + var_nonH)
print(f"\n── Fisher discriminant (helix vs non-helix) ──")
print(f"  μ_H = {mu_H:.6f}, μ_nonH = {mu_nonH:.6f}")
print(f"  σ²_H = {var_H:.6f}, σ²_nonH = {var_nonH:.6f}")
print(f"  d² = {d2_binary:.6f}")
print(f"  d  = {np.sqrt(d2_binary):.6f}")

# ── Normality test (Anderson-Darling on subsamples) ──
print(f"\n── Normality tests (Anderson-Darling, subsample n=5000) ──")
rng = np.random.default_rng(42)
for name, data in [('helix', Vre_H), ('sheet', Vre_E), ('coil', Vre_C)]:
    sub = rng.choice(data, size=min(5000, len(data)), replace=False)
    result = stats.anderson(sub, dist='norm')
    sig = 'REJECT' if result.statistic > result.critical_values[2] else 'PASS'
    print(f"  {name}: A² = {result.statistic:.4f}, "
          f"5% critical = {result.critical_values[2]:.4f} → {sig}")

# ── Kolmogorov-Smirnov test against fitted Gaussian ──
print(f"\n── KS test against fitted Gaussian ──")
for name, data in [('helix', Vre_H), ('sheet', Vre_E), ('coil', Vre_C)]:
    mu = params[name]['mu']
    sigma = params[name]['sigma']
    ks_stat, ks_p = stats.kstest(data, 'norm', args=(mu, sigma))
    print(f"  {name}: KS = {ks_stat:.6f}, p = {ks_p:.2e}")

# ── Autocorrelation analysis (to check independence assumption) ──
print(f"\n── Autocorrelation at lag 1 (per-chain, then averaged) ──")
for name, ss_label in [('helix', 'H'), ('coil', 'C')]:
    autocorrs = []
    for chain_tag in unique_chains:
        mask_chain = chain_ids[valid] == chain_tag
        if mask_chain.sum() < 10:
            continue
        Vre_chain = Vre_valid[mask_chain]
        lab_chain = labels_valid[mask_chain]
        # Find contiguous runs of this SS type
        ss_mask = lab_chain == ss_label
        if ss_mask.sum() < 5:
            continue
        # Simple lag-1 autocorrelation of V_re within this SS type
        vals = Vre_chain[ss_mask]
        if len(vals) < 5:
            continue
        # Note: these may not be contiguous, so this is approximate
        r = np.corrcoef(vals[:-1], vals[1:])[0, 1]
        if not np.isnan(r):
            autocorrs.append(r)
    if autocorrs:
        print(f"  {name}: mean lag-1 autocorr = {np.mean(autocorrs):.4f} "
              f"(median = {np.median(autocorrs):.4f}, n_chains = {len(autocorrs)})")

# ── Save results ──
np.savez(os.path.join(DATA, 'piecewise_stationary_model.npz'),
         Vre_helix=Vre_H, Vre_sheet=Vre_E, Vre_coil=Vre_C,
         mu_H=params['helix']['mu'], sigma2_H=params['helix']['sigma2'],
         mu_E=params['sheet']['mu'], sigma2_E=params['sheet']['sigma2'],
         mu_C=params['coil']['mu'], sigma2_C=params['coil']['sigma2'],
         mu_nonH=mu_nonH, var_nonH=var_nonH,
         d2_binary=d2_binary)
print(f"\nSaved: {os.path.join(DATA, 'piecewise_stationary_model.npz')}")

# ── Figure ──
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Panel (a): Histograms of V_re by SS type
ax = axes[0, 0]
bins = np.linspace(-6, 6, 200)
for data, label, color in [(Vre_H, 'Helix', '#2196F3'),
                            (Vre_E, 'Sheet', '#FF9800'),
                            (Vre_C, 'Coil', '#4CAF50')]:
    ax.hist(data, bins=bins, density=True, alpha=0.5, color=color, label=label)
    # Overlay Gaussian fit
    mu = np.mean(data)
    sigma = np.std(data)
    x = np.linspace(-6, 6, 500)
    ax.plot(x, stats.norm.pdf(x, mu, sigma), color=color, lw=2, ls='--')
ax.set_xlabel(r'$V_{\rm re}$ (Å$^{-2}$)')
ax.set_ylabel('Probability density')
ax.set_title('(a) V_re distributions by secondary structure')
ax.legend()
ax.set_xlim(-6, 6)

# Panel (b): Q-Q plots
ax = axes[0, 1]
for data, label, color in [(Vre_H, 'Helix', '#2196F3'),
                            (Vre_C, 'Coil', '#4CAF50')]:
    mu = np.mean(data)
    sigma = np.std(data)
    # Subsample for Q-Q
    sub = rng.choice(data, size=min(2000, len(data)), replace=False)
    sub_sorted = np.sort(sub)
    n = len(sub_sorted)
    theoretical = stats.norm.ppf(np.linspace(0.001, 0.999, n), mu, sigma)
    ax.scatter(theoretical, sub_sorted, s=1, alpha=0.3, color=color, label=label)
# Diagonal
lims = [-6, 6]
ax.plot(lims, lims, 'k--', lw=1)
ax.set_xlabel('Theoretical quantiles (Gaussian)')
ax.set_ylabel('Empirical quantiles')
ax.set_title('(b) Q-Q plot: V_re vs Gaussian fit')
ax.legend()
ax.set_xlim(lims)
ax.set_ylim(lims)

# Panel (c): Helix vs non-helix with model overlay
ax = axes[1, 0]
bins2 = np.linspace(-6, 6, 200)
ax.hist(Vre_H, bins=bins2, density=True, alpha=0.5, color='#2196F3', label='Helix')
ax.hist(Vre_nonH, bins=bins2, density=True, alpha=0.5, color='#E91E63', label='Non-helix')
x = np.linspace(-6, 6, 500)
ax.plot(x, stats.norm.pdf(x, mu_H, np.sqrt(var_H)), '#2196F3', lw=2, ls='--',
        label=f'N({mu_H:.2f}, {var_H:.2f})')
ax.plot(x, stats.norm.pdf(x, mu_nonH, np.sqrt(var_nonH)), '#E91E63', lw=2, ls='--',
        label=f'N({mu_nonH:.2f}, {var_nonH:.2f})')
ax.set_xlabel(r'$V_{\rm re}$ (Å$^{-2}$)')
ax.set_ylabel('Probability density')
ax.set_title(f'(c) Binary model: d = {np.sqrt(d2_binary):.3f}')
ax.legend(fontsize=8)
ax.set_xlim(-6, 6)

# Panel (d): Summary table as text
ax = axes[1, 1]
ax.axis('off')
table_data = [
    ['', 'μ', 'σ', 'σ²', 'skew', 'kurt', 'N'],
    ['Helix', f"{params['helix']['mu']:.4f}", f"{params['helix']['sigma']:.4f}",
     f"{params['helix']['sigma2']:.4f}", f"{params['helix']['skew']:.3f}",
     f"{params['helix']['kurtosis']:.3f}", f"{params['helix']['n']}"],
    ['Sheet', f"{params['sheet']['mu']:.4f}", f"{params['sheet']['sigma']:.4f}",
     f"{params['sheet']['sigma2']:.4f}", f"{params['sheet']['skew']:.3f}",
     f"{params['sheet']['kurtosis']:.3f}", f"{params['sheet']['n']}"],
    ['Coil', f"{params['coil']['mu']:.4f}", f"{params['coil']['sigma']:.4f}",
     f"{params['coil']['sigma2']:.4f}", f"{params['coil']['skew']:.3f}",
     f"{params['coil']['kurtosis']:.3f}", f"{params['coil']['n']}"],
    ['Non-H', f"{mu_nonH:.4f}", f"{np.sqrt(var_nonH):.4f}",
     f"{var_nonH:.4f}", '', '', f"{len(Vre_nonH)}"],
]
table = ax.table(cellText=table_data, loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.5)
ax.set_title('(d) Fitted model parameters')

plt.tight_layout()
plt.savefig(os.path.join(FIG, 'piecewise_stationary_model.png'), dpi=150,
            bbox_inches='tight')
print(f"Saved: {os.path.join(FIG, 'piecewise_stationary_model.png')}")

print("\n── Done ──")
