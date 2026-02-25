#!/usr/bin/env python3
"""
20_adaptive_segmentation.py
============================
Adaptive segmentation strategy: route each helical peptide chain to either
E[n]>0.10 or H_spec>θ* segmentation based on torsion variability std(τ).

Hypothesis: chains with high τ variability benefit more from H_spec (frequency-
domain) segmentation, while low-variability chains are better served by E[n]
(time-domain) segmentation.

Strategy:
  - For each chain, compute std(τ) from geometry data
  - Scan threshold θ_τ: if std(τ) > θ_τ → use H_spec segmentation; else → use E[n]
  - Compute overall success rate (RMSD < 2 Å) for each θ_τ
  - Find optimal θ_τ* that maximizes success rate

Input:
  - 3.0/data/helical_peptides_index.csv
  - 3.0/data/geometry/{tag}.npz  (for τ)
  - 3.0/data/segmented_prediction_results.csv  (pre-computed RMSDs)

Output:
  - 3.0/data/adaptive_segmentation_results.csv
  - 3.0/figures/adaptive_segmentation.png
  - Console summary
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, 'data')
FIG_DIR = os.path.join(BASE, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

RMSD_THRESHOLD = 2.0  # Å, success criterion


def load_tau_stats(index_df):
    """Load τ from geometry files and compute per-chain statistics."""
    records = []
    for _, row in index_df.iterrows():
        tag = row['chain_tag']
        geo_path = os.path.join(DATA_DIR, 'geometry', f'{tag}.npz')
        if not os.path.exists(geo_path):
            continue
        d = np.load(geo_path)
        tau = d['tau']
        if len(tau) < 3:
            continue
        records.append({
            'chain_tag': tag,
            'tau_std': np.std(tau),
            'tau_mean': np.mean(tau),
            'tau_range': np.ptp(tau),
            'n_tau': len(tau),
        })
    return pd.DataFrame(records)


def scan_threshold(merged_df, theta_values):
    """Scan θ_τ thresholds and compute success rates for adaptive strategy."""
    rmsd_E = merged_df['rmsd_E'].values
    rmsd_Hspec = merged_df['rmsd_Hspec'].values
    tau_std = merged_df['tau_std'].values
    N = len(merged_df)

    # Baseline success rates (fixed strategy)
    sr_E_only = np.mean(rmsd_E < RMSD_THRESHOLD)
    sr_H_only = np.mean(rmsd_Hspec < RMSD_THRESHOLD)

    results = []
    for theta in theta_values:
        use_hspec = tau_std > theta
        n_hspec = np.sum(use_hspec)
        n_E = N - n_hspec

        # Adaptive RMSD: pick H_spec for high-variability, E for the rest
        rmsd_adaptive = np.where(use_hspec, rmsd_Hspec, rmsd_E)
        sr_adaptive = np.mean(rmsd_adaptive < RMSD_THRESHOLD)

        # Per-group success rates
        if n_hspec > 0:
            sr_hspec_group = np.mean(rmsd_Hspec[use_hspec] < RMSD_THRESHOLD)
            sr_E_on_hspec_group = np.mean(rmsd_E[use_hspec] < RMSD_THRESHOLD)
        else:
            sr_hspec_group = np.nan
            sr_E_on_hspec_group = np.nan

        if n_E > 0:
            sr_E_group = np.mean(rmsd_E[~use_hspec] < RMSD_THRESHOLD)
            sr_hspec_on_E_group = np.mean(rmsd_Hspec[~use_hspec] < RMSD_THRESHOLD)
        else:
            sr_E_group = np.nan
            sr_hspec_on_E_group = np.nan

        results.append({
            'theta_tau': theta,
            'n_hspec_route': int(n_hspec),
            'n_E_route': int(n_E),
            'success_rate_adaptive': sr_adaptive,
            'success_rate_E_only': sr_E_only,
            'success_rate_H_only': sr_H_only,
            'delta_vs_E': sr_adaptive - sr_E_only,
            'sr_hspec_group': sr_hspec_group,
            'sr_E_on_hspec_group': sr_E_on_hspec_group,
            'sr_E_group': sr_E_group,
            'sr_hspec_on_E_group': sr_hspec_on_E_group,
        })

    return pd.DataFrame(results)


def oracle_analysis(merged_df):
    """Oracle: always pick the method with lower RMSD per chain."""
    rmsd_E = merged_df['rmsd_E'].values
    rmsd_Hspec = merged_df['rmsd_Hspec'].values
    rmsd_oracle = np.minimum(rmsd_E, rmsd_Hspec)
    sr_oracle = np.mean(rmsd_oracle < RMSD_THRESHOLD)
    n_hspec_wins = np.sum(rmsd_Hspec < rmsd_E)
    n_E_wins = np.sum(rmsd_E < rmsd_Hspec)
    n_tie = np.sum(rmsd_E == rmsd_Hspec)
    return sr_oracle, n_hspec_wins, n_E_wins, n_tie


def plot_results(scan_df, merged_df, theta_star, sr_star):
    """Generate adaptive segmentation figure."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) Success rate vs θ_τ
    ax = axes[0, 0]
    ax.plot(scan_df.theta_tau, scan_df.success_rate_adaptive * 100,
            'b-', lw=2, label='Adaptive')
    ax.axhline(scan_df.success_rate_E_only.iloc[0] * 100,
               color='r', ls='--', lw=1.5, label='E[n] only')
    ax.axhline(scan_df.success_rate_H_only.iloc[0] * 100,
               color='#3498db', ls=':', lw=1.5, label='H_spec only')
    ax.axvline(theta_star, color='green', ls='--', lw=1, alpha=0.7,
               label=f'θ*={theta_star:.3f}')
    ax.scatter([theta_star], [sr_star * 100], color='green', s=80, zorder=5)
    ax.set_xlabel('θ_τ (std(τ) threshold)', fontsize=11)
    ax.set_ylabel('Success rate (%)', fontsize=11)
    ax.set_title('(a) Adaptive success rate vs θ_τ threshold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (b) Number of chains routed to each method
    ax = axes[0, 1]
    ax.plot(scan_df.theta_tau, scan_df.n_hspec_route, 'b-', lw=1.5,
            label='→ H_spec')
    ax.plot(scan_df.theta_tau, scan_df.n_E_route, 'r-', lw=1.5,
            label='→ E[n]')
    ax.axvline(theta_star, color='green', ls='--', lw=1, alpha=0.7)
    ax.set_xlabel('θ_τ', fontsize=11)
    ax.set_ylabel('Number of chains', fontsize=11)
    ax.set_title('(b) Routing: chains per method')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (c) Scatter: std(τ) vs RMSD improvement (H_spec - E)
    ax = axes[1, 0]
    tau_std = merged_df['tau_std'].values
    delta_rmsd = merged_df['rmsd_E'].values - merged_df['rmsd_Hspec'].values
    colors = np.where(delta_rmsd > 0, '#3498db', '#e74c3c')
    ax.scatter(tau_std, delta_rmsd, c=colors, s=20, alpha=0.6, edgecolors='none')
    ax.axhline(0, color='gray', ls='-', lw=0.8)
    ax.axvline(theta_star, color='green', ls='--', lw=1, alpha=0.7,
               label=f'θ*={theta_star:.3f}')
    ax.set_xlabel('std(τ)', fontsize=11)
    ax.set_ylabel('ΔRMSD = E − H_spec (Å)', fontsize=11)
    ax.set_title('(c) RMSD improvement vs τ variability\n(>0 = H_spec better)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (d) Per-group success rates at θ*
    ax = axes[1, 1]
    opt_row = scan_df.loc[(scan_df.theta_tau - theta_star).abs().idxmin()]
    labels = ['E-only\n(all)', 'H_spec-only\n(all)', f'Adaptive\n(θ*={theta_star:.3f})',
              f'E on low-τ\n(n={int(opt_row.n_E_route)})',
              f'H_spec on high-τ\n(n={int(opt_row.n_hspec_route)})']
    vals = [opt_row.success_rate_E_only * 100,
            opt_row.success_rate_H_only * 100,
            opt_row.success_rate_adaptive * 100,
            (opt_row.sr_E_group if not np.isnan(opt_row.sr_E_group) else 0) * 100,
            (opt_row.sr_hspec_group if not np.isnan(opt_row.sr_hspec_group) else 0) * 100]
    bar_colors = ['#e74c3c', '#3498db', '#2ecc71', '#c0392b', '#2980b9']
    bars = ax.bar(labels, vals, color=bar_colors, alpha=0.8, edgecolor='white')
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f'{v:.1f}%', ha='center', va='bottom', fontsize=9)
    ax.set_ylabel('Success rate (%)', fontsize=11)
    ax.set_title('(d) Success rate breakdown at optimal θ*')
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, 'adaptive_segmentation.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nFigure saved: {fig_path}")


def main():
    print("=" * 70)
    print("Adaptive Segmentation: std(τ)-based routing")
    print("=" * 70)

    # Load data
    index_df = pd.read_csv(os.path.join(DATA_DIR, 'helical_peptides_index.csv'))
    seg_df = pd.read_csv(os.path.join(DATA_DIR, 'segmented_prediction_results.csv'))
    print(f"Helical peptides index: {len(index_df)} chains")
    print(f"Segmentation results:   {len(seg_df)} chains")

    # Compute τ statistics
    tau_df = load_tau_stats(index_df)
    print(f"τ statistics computed:   {len(tau_df)} chains")

    # Merge
    merged = seg_df.merge(tau_df, on='chain_tag', how='inner')
    print(f"Merged dataset:          {len(merged)} chains")
    print(f"\nstd(τ) distribution:")
    print(f"  min={merged.tau_std.min():.4f}  median={merged.tau_std.median():.4f}"
          f"  mean={merged.tau_std.mean():.4f}  max={merged.tau_std.max():.4f}")

    # Baseline success rates
    sr_E = np.mean(merged.rmsd_E < RMSD_THRESHOLD)
    sr_H = np.mean(merged.rmsd_Hspec < RMSD_THRESHOLD)
    print(f"\nBaseline success rates (RMSD < {RMSD_THRESHOLD} Å):")
    print(f"  E[n]>0.10 only:  {sr_E:.4f} ({sr_E*100:.1f}%)")
    print(f"  H_spec>θ* only:  {sr_H:.4f} ({sr_H*100:.1f}%)")

    # Oracle analysis
    sr_oracle, n_hw, n_ew, n_tie = oracle_analysis(merged)
    print(f"\nOracle (per-chain best):")
    print(f"  Success rate: {sr_oracle:.4f} ({sr_oracle*100:.1f}%)")
    print(f"  H_spec wins: {n_hw}, E wins: {n_ew}, ties: {n_tie}")

    # Scan θ_τ thresholds
    theta_values = np.linspace(merged.tau_std.min(), merged.tau_std.max(), 500)
    scan_df = scan_threshold(merged, theta_values)

    # Find optimal θ*
    best_idx = scan_df.success_rate_adaptive.idxmax()
    theta_star = scan_df.loc[best_idx, 'theta_tau']
    sr_star = scan_df.loc[best_idx, 'success_rate_adaptive']
    n_hspec_star = scan_df.loc[best_idx, 'n_hspec_route']
    n_E_star = scan_df.loc[best_idx, 'n_E_route']

    print(f"\nOptimal adaptive strategy:")
    print(f"  θ*_τ = {theta_star:.4f}")
    print(f"  Success rate: {sr_star:.4f} ({sr_star*100:.1f}%)")
    print(f"  Δ vs E-only:  {sr_star - sr_E:+.4f} ({(sr_star-sr_E)*100:+.1f}%)")
    print(f"  Routing: {n_E_star} chains → E[n], {n_hspec_star} chains → H_spec")

    # Check if improvement is meaningful
    if sr_star > sr_E:
        # Count how many chains flipped from fail→success
        use_hspec = merged.tau_std > theta_star
        rmsd_adaptive = np.where(use_hspec, merged.rmsd_Hspec, merged.rmsd_E)
        flipped_to_success = np.sum((rmsd_adaptive < RMSD_THRESHOLD) &
                                     (merged.rmsd_E >= RMSD_THRESHOLD))
        flipped_to_fail = np.sum((rmsd_adaptive >= RMSD_THRESHOLD) &
                                  (merged.rmsd_E < RMSD_THRESHOLD))
        print(f"  Chains flipped fail→success: {flipped_to_success}")
        print(f"  Chains flipped success→fail: {flipped_to_fail}")
        print(f"  Net gain: {flipped_to_success - flipped_to_fail}")

    # Detailed analysis at θ*: which chains benefit?
    use_hspec = merged.tau_std > theta_star
    hspec_group = merged[use_hspec]
    E_group = merged[~use_hspec]

    if len(hspec_group) > 0:
        print(f"\nHigh-τ group (→ H_spec, n={len(hspec_group)}):")
        print(f"  E success rate:     {(hspec_group.rmsd_E < RMSD_THRESHOLD).mean():.4f}")
        print(f"  H_spec success rate: {(hspec_group.rmsd_Hspec < RMSD_THRESHOLD).mean():.4f}")
        print(f"  Median RMSD E:      {hspec_group.rmsd_E.median():.3f} Å")
        print(f"  Median RMSD H_spec: {hspec_group.rmsd_Hspec.median():.3f} Å")

    if len(E_group) > 0:
        print(f"\nLow-τ group (→ E[n], n={len(E_group)}):")
        print(f"  E success rate:     {(E_group.rmsd_E < RMSD_THRESHOLD).mean():.4f}")
        print(f"  H_spec success rate: {(E_group.rmsd_Hspec < RMSD_THRESHOLD).mean():.4f}")
        print(f"  Median RMSD E:      {E_group.rmsd_E.median():.3f} Å")
        print(f"  Median RMSD H_spec: {E_group.rmsd_Hspec.median():.3f} Å")

    # Save results
    # Per-chain results with adaptive assignment
    merged_out = merged.copy()
    merged_out['tau_std_threshold'] = theta_star
    merged_out['route'] = np.where(merged_out.tau_std > theta_star, 'H_spec', 'E')
    merged_out['rmsd_adaptive'] = np.where(
        merged_out.tau_std > theta_star, merged_out.rmsd_Hspec, merged_out.rmsd_E)
    merged_out['success_adaptive'] = (merged_out.rmsd_adaptive < RMSD_THRESHOLD).astype(int)
    merged_out['success_E'] = (merged_out.rmsd_E < RMSD_THRESHOLD).astype(int)
    merged_out['success_Hspec'] = (merged_out.rmsd_Hspec < RMSD_THRESHOLD).astype(int)

    out_path = os.path.join(DATA_DIR, 'adaptive_segmentation_results.csv')
    merged_out.to_csv(out_path, index=False)
    print(f"\nPer-chain results saved: {out_path}")

    # Save scan results
    scan_path = os.path.join(DATA_DIR, 'adaptive_segmentation_scan.csv')
    scan_df.to_csv(scan_path, index=False)
    print(f"Threshold scan saved:    {scan_path}")

    # Plot
    plot_results(scan_df, merged, theta_star, sr_star)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"E[n]-only success rate:      {sr_E*100:.1f}%")
    print(f"H_spec-only success rate:    {sr_H*100:.1f}%")
    print(f"Adaptive (θ*={theta_star:.4f}): {sr_star*100:.1f}%")
    print(f"Oracle (per-chain best):     {sr_oracle*100:.1f}%")
    print(f"Δ(Adaptive - E-only):        {(sr_star-sr_E)*100:+.1f}%")
    exceeded = sr_star > 0.729  # Paper 2 baseline: 72.9%
    print(f"Exceeds Paper2 baseline 72.9%: {'YES' if exceeded else 'NO'}")


if __name__ == '__main__':
    main()
