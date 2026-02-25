#!/usr/bin/env python3
"""
29_soliton_distance_analysis.py
================================
Task L2.4a: Fine-grained analysis of soliton time-frequency distance vs
integrability error E[n], validating that JSD carries unique information
beyond E[n] and characterising its performance as a helix detector.

Analyses:
  1. Scatter + Spearman: JSD vs mean_E, JSD vs H_spec, JSD vs DC_frac
  2. Partial correlation: JSD vs mean_E controlling for H_spec (and vice versa)
  3. Stratified AUC: segment-level JSD AUC by segment length, helix fraction
  4. Residual analysis: segments where JSD and E[n] disagree most
  5. JSD as RMSD predictor for helical peptides (if RMSD data available)

Input:
    3.0/data/soliton_distance_segments.csv  — per-segment stats from L2.3a
    3.0/data/segmented_prediction_results.csv — helical peptide RMSD data
    3.0/data/helical_peptide_hspec.csv       — helical peptide H_spec data
Output:
    3.0/data/soliton_distance_analysis.csv   — summary statistics
    3.0/figures/soliton_distance_analysis.png — multi-panel figure
"""

import numpy as np
import os
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score

# ── Paths ──
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'data')
FIG  = os.path.join(BASE, 'figures')
os.makedirs(FIG, exist_ok=True)

# ============================================================
# 1. Load segment data
# ============================================================
def load_segments(path):
    """Load soliton_distance_segments.csv into dict of arrays."""
    rows = []
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    data = {}
    for key in ['JSD', 'delta_DC', 'DC_frac', 'H_spec', 'SF', 'mean_E', 'seg_len']:
        data[key] = np.array([float(r[key]) for r in rows])
    data['chain'] = [r['chain'] for r in rows]
    data['seg_start'] = np.array([int(r['seg_start']) for r in rows])
    data['seg_end'] = np.array([int(r['seg_end']) for r in rows])
    return data, rows

def load_nonhelix_from_script28():
    """Re-derive non-helix segment stats by re-running the relevant part.
    Instead, we load the comparison figure data from the CSV which only has
    helix segments. We need to recompute non-helix for stratified analysis.
    For now, use the helix-only data for correlation analysis, and the
    segment-level AUC from L2.3a as reference."""
    pass

# ============================================================
# 2. Partial correlation
# ============================================================
def partial_corr(x, y, z):
    """Partial Spearman correlation between x and y, controlling for z."""
    # Rank-transform first
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rz = stats.rankdata(z)
    # Residualise x and y on z
    slope_xz = np.polyfit(rz, rx, 1)
    slope_yz = np.polyfit(rz, ry, 1)
    res_x = rx - np.polyval(slope_xz, rz)
    res_y = ry - np.polyval(slope_yz, rz)
    r, p = stats.pearsonr(res_x, res_y)
    return r, p

# ============================================================
# 3. Main
# ============================================================
def main():
    seg_path = os.path.join(DATA, 'soliton_distance_segments.csv')
    seg, seg_rows = load_segments(seg_path)
    N = len(seg['JSD'])
    print(f"Loaded {N} helix segments")

    # ── 3.1 Pairwise Spearman correlations ──
    print("\n" + "=" * 60)
    print("Pairwise Spearman correlations (helix segments only):")
    pairs = [
        ('JSD', 'mean_E'),
        ('JSD', 'H_spec'),
        ('JSD', 'DC_frac'),
        ('JSD', 'SF'),
        ('JSD', 'seg_len'),
        ('mean_E', 'H_spec'),
        ('mean_E', 'DC_frac'),
        ('H_spec', 'DC_frac'),
        ('H_spec', 'SF'),
    ]
    corr_results = {}
    for a, b in pairs:
        rho, p = stats.spearmanr(seg[a], seg[b])
        corr_results[f'{a}_vs_{b}'] = (rho, p)
        print(f"  {a:10s} vs {b:10s}: ρ = {rho:+.4f}  (p = {p:.2e})")

    # ── 3.2 Partial correlations ──
    print("\n" + "=" * 60)
    print("Partial Spearman correlations:")
    # JSD vs mean_E, controlling for H_spec
    r1, p1 = partial_corr(seg['JSD'], seg['mean_E'], seg['H_spec'])
    print(f"  JSD vs mean_E | H_spec:  r = {r1:+.4f}  (p = {p1:.2e})")
    # JSD vs H_spec, controlling for mean_E
    r2, p2 = partial_corr(seg['JSD'], seg['H_spec'], seg['mean_E'])
    print(f"  JSD vs H_spec | mean_E:  r = {r2:+.4f}  (p = {p2:.2e})")
    # mean_E vs H_spec, controlling for JSD
    r3, p3 = partial_corr(seg['mean_E'], seg['H_spec'], seg['JSD'])
    print(f"  mean_E vs H_spec | JSD:  r = {r3:+.4f}  (p = {p3:.2e})")

    # ── 3.3 Stratified analysis by segment length ──
    print("\n" + "=" * 60)
    print("Stratified analysis by segment length:")
    len_bins = [(10, 15), (15, 25), (25, 50), (50, 999)]
    len_labels = ['10-14', '15-24', '25-49', '50+']
    strat_results = []
    for (lo, hi), label in zip(len_bins, len_labels):
        mask = (seg['seg_len'] >= lo) & (seg['seg_len'] < hi)
        n_seg = mask.sum()
        if n_seg < 10:
            print(f"  {label}: n={n_seg} (too few)")
            continue
        jsd_sub = seg['JSD'][mask]
        me_sub = seg['mean_E'][mask]
        hs_sub = seg['H_spec'][mask]
        rho_je, p_je = stats.spearmanr(jsd_sub, me_sub)
        rho_jh, p_jh = stats.spearmanr(jsd_sub, hs_sub)
        print(f"  {label} (n={n_seg}): JSD vs E ρ={rho_je:+.3f}, JSD vs H ρ={rho_jh:+.3f}, "
              f"median JSD={np.median(jsd_sub):.4f}, median E={np.median(me_sub):.4f}")
        strat_results.append({
            'len_bin': label, 'n': n_seg,
            'rho_JSD_E': rho_je, 'rho_JSD_H': rho_jh,
            'median_JSD': np.median(jsd_sub), 'median_E': np.median(me_sub),
            'median_H': np.median(hs_sub)
        })

    # ── 3.4 Disagreement analysis: where JSD and E[n] diverge ──
    print("\n" + "=" * 60)
    print("Disagreement analysis (JSD vs E[n] rank discrepancy):")
    rank_jsd = stats.rankdata(seg['JSD'])
    rank_E = stats.rankdata(seg['mean_E'])
    rank_diff = rank_jsd - rank_E  # positive = JSD ranks higher (worse) than E
    # Segments where JSD says "far from soliton" but E says "low error"
    top_disagree_jsd_high = np.argsort(-rank_diff)[:20]
    # Segments where E says "high error" but JSD says "close to soliton"
    top_disagree_E_high = np.argsort(rank_diff)[:20]

    print("\n  Top 10 segments: JSD high-rank but E low-rank (JSD detects anomaly E misses):")
    print(f"  {'chain':12s} {'start':>5s} {'end':>5s} {'len':>4s} {'JSD':>8s} {'mean_E':>8s} {'H_spec':>8s} {'DC_frac':>8s}")
    for i in top_disagree_jsd_high[:10]:
        print(f"  {seg['chain'][i]:12s} {seg['seg_start'][i]:5d} {seg['seg_end'][i]:5d} "
              f"{int(seg['seg_len'][i]):4d} {seg['JSD'][i]:8.5f} {seg['mean_E'][i]:8.5f} "
              f"{seg['H_spec'][i]:8.4f} {seg['DC_frac'][i]:8.4f}")

    print("\n  Top 10 segments: E high-rank but JSD low-rank (E detects anomaly JSD misses):")
    print(f"  {'chain':12s} {'start':>5s} {'end':>5s} {'len':>4s} {'JSD':>8s} {'mean_E':>8s} {'H_spec':>8s} {'DC_frac':>8s}")
    for i in top_disagree_E_high[:10]:
        print(f"  {seg['chain'][i]:12s} {seg['seg_start'][i]:5d} {seg['seg_end'][i]:5d} "
              f"{int(seg['seg_len'][i]):4d} {seg['JSD'][i]:8.5f} {seg['mean_E'][i]:8.5f} "
              f"{seg['H_spec'][i]:8.4f} {seg['DC_frac'][i]:8.4f}")

    # Characterise disagreement segments
    # For JSD-high/E-low: these are segments with low point-wise E but broadband STFT
    jsd_high_E_low = top_disagree_jsd_high[:100]
    jsd_low_E_high = top_disagree_E_high[:100]
    print(f"\n  JSD-high/E-low (top 100): median seg_len={np.median(seg['seg_len'][jsd_high_E_low]):.0f}, "
          f"median SF={np.median(seg['SF'][jsd_high_E_low]):.4f}, median DC={np.median(seg['DC_frac'][jsd_high_E_low]):.4f}")
    print(f"  JSD-low/E-high (top 100): median seg_len={np.median(seg['seg_len'][jsd_low_E_high]):.0f}, "
          f"median SF={np.median(seg['SF'][jsd_low_E_high]):.4f}, median DC={np.median(seg['DC_frac'][jsd_low_E_high]):.4f}")

    # ── 3.5 JSD as RMSD predictor for helical peptides ──
    print("\n" + "=" * 60)
    print("JSD as RMSD predictor for helical peptides:")
    rmsd_path = os.path.join(DATA, 'segmented_prediction_results.csv')
    hpep_path = os.path.join(DATA, 'helical_peptide_hspec.csv')
    rmsd_data = {}
    if os.path.exists(rmsd_path):
        with open(rmsd_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                rmsd_data[row['chain_tag']] = row

    # For each helical peptide, compute chain-level mean JSD
    chain_jsd = {}
    chain_meanE = {}
    chain_Hspec = {}
    for i in range(N):
        c = seg['chain'][i]
        if c not in chain_jsd:
            chain_jsd[c] = []
            chain_meanE[c] = []
            chain_Hspec[c] = []
        chain_jsd[c].append(seg['JSD'][i])
        chain_meanE[c].append(seg['mean_E'][i])
        chain_Hspec[c].append(seg['H_spec'][i])

    # Match with RMSD data
    matched_chains = []
    matched_jsd = []
    matched_rmsd_base = []
    matched_rmsd_E = []
    matched_rmsd_H = []
    matched_meanE = []
    for chain_tag, rdata in rmsd_data.items():
        if chain_tag in chain_jsd:
            mean_jsd = np.mean(chain_jsd[chain_tag])
            matched_chains.append(chain_tag)
            matched_jsd.append(mean_jsd)
            matched_rmsd_base.append(float(rdata['rmsd_baseline']))
            matched_rmsd_E.append(float(rdata['rmsd_E']))
            matched_rmsd_H.append(float(rdata['rmsd_Hspec']))
            matched_meanE.append(float(rdata['mean_E']))

    matched_jsd = np.array(matched_jsd)
    matched_rmsd_base = np.array(matched_rmsd_base)
    matched_rmsd_E = np.array(matched_rmsd_E)
    matched_rmsd_H = np.array(matched_rmsd_H)
    matched_meanE = np.array(matched_meanE)

    if len(matched_jsd) > 10:
        rho_jsd_rmsd_base, p_jsd_rmsd_base = stats.spearmanr(matched_jsd, matched_rmsd_base)
        rho_jsd_rmsd_E, p_jsd_rmsd_E = stats.spearmanr(matched_jsd, matched_rmsd_E)
        rho_E_rmsd_base, p_E_rmsd_base = stats.spearmanr(matched_meanE, matched_rmsd_base)
        rho_E_rmsd_E, p_E_rmsd_E = stats.spearmanr(matched_meanE, matched_rmsd_E)
        print(f"  Matched {len(matched_jsd)} helical peptides with RMSD data")
        print(f"  JSD vs RMSD_baseline:  ρ = {rho_jsd_rmsd_base:+.4f}  (p = {p_jsd_rmsd_base:.2e})")
        print(f"  JSD vs RMSD_E_seg:     ρ = {rho_jsd_rmsd_E:+.4f}  (p = {p_jsd_rmsd_E:.2e})")
        print(f"  E   vs RMSD_baseline:  ρ = {rho_E_rmsd_base:+.4f}  (p = {p_E_rmsd_base:.2e})")
        print(f"  E   vs RMSD_E_seg:     ρ = {rho_E_rmsd_E:+.4f}  (p = {p_E_rmsd_E:.2e})")

        # RMSD improvement: E-segmented vs baseline
        rmsd_improve = matched_rmsd_base - matched_rmsd_E
        rho_jsd_improve, p_jsd_improve = stats.spearmanr(matched_jsd, rmsd_improve)
        rho_E_improve, p_E_improve = stats.spearmanr(matched_meanE, rmsd_improve)
        print(f"  JSD vs ΔRMSD (base-E): ρ = {rho_jsd_improve:+.4f}  (p = {p_jsd_improve:.2e})")
        print(f"  E   vs ΔRMSD (base-E): ρ = {rho_E_improve:+.4f}  (p = {p_E_improve:.2e})")
    else:
        print(f"  Only {len(matched_jsd)} matched chains — insufficient for analysis")

    # ── 3.6 Unique information: JSD residual after regressing out E[n] ──
    print("\n" + "=" * 60)
    print("Unique information in JSD beyond E[n]:")
    # Regress JSD on mean_E, check if residual still correlates with H_spec
    log_jsd = np.log10(seg['JSD'] + 1e-12)
    log_E = np.log10(seg['mean_E'] + 1e-12)
    slope, intercept, r_val, p_val, se = stats.linregress(log_E, log_jsd)
    jsd_residual = log_jsd - (slope * log_E + intercept)
    rho_res_H, p_res_H = stats.spearmanr(jsd_residual, seg['H_spec'])
    rho_res_SF, p_res_SF = stats.spearmanr(jsd_residual, seg['SF'])
    rho_res_DC, p_res_DC = stats.spearmanr(jsd_residual, seg['DC_frac'])
    rho_res_len, p_res_len = stats.spearmanr(jsd_residual, seg['seg_len'])
    print(f"  log(JSD) = {slope:.3f} * log(E) + {intercept:.3f}  (R² = {r_val**2:.3f})")
    print(f"  JSD residual vs H_spec:  ρ = {rho_res_H:+.4f}  (p = {p_res_H:.2e})")
    print(f"  JSD residual vs SF:      ρ = {rho_res_SF:+.4f}  (p = {p_res_SF:.2e})")
    print(f"  JSD residual vs DC_frac: ρ = {rho_res_DC:+.4f}  (p = {p_res_DC:.2e})")
    print(f"  JSD residual vs seg_len: ρ = {rho_res_len:+.4f}  (p = {p_res_len:.2e})")

    # ── 4. Figure ──
    print("\n" + "=" * 60)
    print("Generating figure...")
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    # Panel A: JSD vs mean_E scatter
    ax = axes[0, 0]
    ax.scatter(seg['mean_E'], seg['JSD'], s=4, alpha=0.3, c='steelblue')
    rho_je = corr_results['JSD_vs_mean_E'][0]
    ax.set_xlabel('mean E[n] (integrability error)')
    ax.set_ylabel('JSD from soliton')
    ax.set_title(f'(A) JSD vs mean E[n]  (ρ={rho_je:+.3f})')
    ax.set_xlim(0, ax.get_xlim()[1])
    ax.set_ylim(0, ax.get_ylim()[1])

    # Panel B: JSD vs H_spec scatter
    ax = axes[0, 1]
    ax.scatter(seg['H_spec'], seg['JSD'], s=4, alpha=0.3, c='darkorange')
    rho_jh = corr_results['JSD_vs_H_spec'][0]
    ax.set_xlabel('mean H_spec')
    ax.set_ylabel('JSD from soliton')
    ax.set_title(f'(B) JSD vs H_spec  (ρ={rho_jh:+.3f})')

    # Panel C: JSD vs DC_frac scatter
    ax = axes[0, 2]
    ax.scatter(seg['DC_frac'], seg['JSD'], s=4, alpha=0.3, c='forestgreen')
    rho_jd = corr_results['JSD_vs_DC_frac'][0]
    ax.set_xlabel('DC energy fraction')
    ax.set_ylabel('JSD from soliton')
    ax.set_title(f'(C) JSD vs DC fraction  (ρ={rho_jd:+.3f})')

    # Panel D: Partial correlation bar chart
    ax = axes[1, 0]
    labels_pc = ['JSD vs E\n| H_spec', 'JSD vs H\n| E', 'E vs H\n| JSD']
    vals_pc = [r1, r2, r3]
    colors_pc = ['steelblue', 'darkorange', 'forestgreen']
    bars = ax.bar(labels_pc, vals_pc, color=colors_pc, alpha=0.7, edgecolor='black')
    for bar, v in zip(bars, vals_pc):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{v:+.3f}', ha='center', va='bottom', fontsize=10)
    ax.set_ylabel('Partial Spearman r')
    ax.set_title('(D) Partial correlations')
    ax.axhline(0, color='gray', ls='--', lw=0.8)
    ax.set_ylim(-0.1, max(vals_pc) + 0.15)

    # Panel E: Stratified median JSD by segment length
    ax = axes[1, 1]
    if strat_results:
        x_pos = range(len(strat_results))
        ax.bar(x_pos, [s['median_JSD'] for s in strat_results],
               color='steelblue', alpha=0.7, label='median JSD')
        ax.set_xticks(x_pos)
        ax.set_xticklabels([s['len_bin'] for s in strat_results])
        ax.set_xlabel('Segment length bin')
        ax.set_ylabel('Median JSD')
        ax.set_title('(E) Median JSD by segment length')
        # Add count labels
        for i, s in enumerate(strat_results):
            ax.text(i, s['median_JSD'] + 0.0001, f"n={s['n']}", ha='center', fontsize=8)

    # Panel F: JSD vs RMSD for helical peptides
    ax = axes[1, 2]
    if len(matched_jsd) > 10:
        ax.scatter(matched_jsd, matched_rmsd_base, s=15, alpha=0.5, c='steelblue',
                   label=f'baseline (ρ={rho_jsd_rmsd_base:+.3f})')
        ax.scatter(matched_jsd, matched_rmsd_E, s=15, alpha=0.5, c='coral',
                   label=f'E-segmented (ρ={rho_jsd_rmsd_E:+.3f})')
        ax.set_xlabel('Chain-mean JSD from soliton')
        ax.set_ylabel('RMSD (Å)')
        ax.set_title(f'(F) JSD vs RMSD ({len(matched_jsd)} helical peptides)')
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center',
                transform=ax.transAxes)
        ax.set_title('(F) JSD vs RMSD')

    plt.tight_layout()
    out_fig = os.path.join(FIG, 'soliton_distance_analysis.png')
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_fig}")

    # ── 5. Save summary CSV ──
    out_csv = os.path.join(DATA, 'soliton_distance_analysis.csv')
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['metric', 'value'])
        w.writerow(['n_helix_segments', N])
        for key, (rho, p) in corr_results.items():
            w.writerow([f'spearman_{key}', f'{rho:.6f}'])
            w.writerow([f'pvalue_{key}', f'{p:.2e}'])
        w.writerow(['partial_JSD_E_given_H', f'{r1:.6f}'])
        w.writerow(['partial_JSD_H_given_E', f'{r2:.6f}'])
        w.writerow(['partial_E_H_given_JSD', f'{r3:.6f}'])
        w.writerow(['log_regression_slope', f'{slope:.6f}'])
        w.writerow(['log_regression_R2', f'{r_val**2:.6f}'])
        w.writerow(['residual_vs_Hspec_rho', f'{rho_res_H:.6f}'])
        w.writerow(['residual_vs_SF_rho', f'{rho_res_SF:.6f}'])
        if len(matched_jsd) > 10:
            w.writerow(['n_matched_peptides', len(matched_jsd)])
            w.writerow(['JSD_vs_RMSD_baseline_rho', f'{rho_jsd_rmsd_base:.6f}'])
            w.writerow(['JSD_vs_RMSD_E_seg_rho', f'{rho_jsd_rmsd_E:.6f}'])
            w.writerow(['E_vs_RMSD_baseline_rho', f'{rho_E_rmsd_base:.6f}'])
            w.writerow(['JSD_vs_deltaRMSD_rho', f'{rho_jsd_improve:.6f}'])
        for s in strat_results:
            w.writerow([f"strat_{s['len_bin']}_n", s['n']])
            w.writerow([f"strat_{s['len_bin']}_rho_JSD_E", f"{s['rho_JSD_E']:.6f}"])
            w.writerow([f"strat_{s['len_bin']}_median_JSD", f"{s['median_JSD']:.6f}"])
    print(f"Saved: {out_csv}")

    print("\n" + "=" * 60)
    print("Done.")


if __name__ == '__main__':
    main()
