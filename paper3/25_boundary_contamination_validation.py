#!/usr/bin/env python3
"""
25_boundary_contamination_validation.py
========================================
Task L1.3a: Validate the boundary contamination theory from L1.2 on real data.

Strategy:
  For each residue, compute d_bnd = distance to nearest helix/non-helix boundary.
  Stratify residues into layers by d_bnd, then compute ROC AUC(σ) per layer.

  L1.2 prediction:
    - Interior residues (large d_bnd): AUC should increase or plateau with σ
    - Boundary residues (small d_bnd): AUC should decrease sharply with σ
    - Overall AUC decrease is driven by boundary contamination

Input:
  - 3.0/data/dataset_index.csv
  - 3.0/data/geometry/{pdb}_{chain}.npz  (keys: V_re, E)
  - 3.0/data/dssp/{pdb}_{chain}.npy
  - 3.0/data/hspec_sigma{σ}.npz  (keys: hspec_all, labels_all, chain_ids)

Output:
  - 3.0/data/boundary_contamination_validation.npz
  - 3.0/data/boundary_contamination_validation.csv
  - 3.0/figures/boundary_contamination_validation.png
"""

import numpy as np
import pandas as pd
import os
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import stft as scipy_stft
from sklearn.metrics import roc_auc_score

# ── Paths ──
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'data')
FIG  = os.path.join(BASE, 'figures')
os.makedirs(FIG, exist_ok=True)

# ── Parameters ──
SIGMAS = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0]
# Boundary distance layers: [0], [1], [2], [3,4], [5,6,7], [8+]
LAYER_DEFS = [
    ('d=0',   0, 0),
    ('d=1',   1, 1),
    ('d=2',   2, 2),
    ('d=3-4', 3, 4),
    ('d=5-7', 5, 7),
    ('d≥8',   8, 999),
]

# ============================================================
# STFT / spectral entropy (self-contained)
# ============================================================

def compute_stft(V_re, sigma):
    """Compute STFT of V_re using a Gaussian window."""
    nperseg = int(round(6 * sigma))
    if nperseg % 2 == 0:
        nperseg += 1
    if nperseg > len(V_re):
        nperseg = len(V_re) if len(V_re) % 2 == 1 else len(V_re) - 1
    if nperseg < 3:
        nperseg = 3
    noverlap = nperseg - 1
    freqs, times, Zxx = scipy_stft(
        V_re, fs=1.0,
        window=('gaussian', sigma),
        nperseg=nperseg, noverlap=noverlap,
        boundary=None, padded=False
    )
    Sxx = np.abs(Zxx) ** 2
    return freqs, times, Sxx


def compute_spectral_entropy(Sxx):
    """Normalized Shannon entropy of power spectrum, per time bin."""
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
        H_spec[t] = -np.sum(p[mask] * np.log(p[mask])) / log_K
    return H_spec


# ============================================================
# Boundary distance computation
# ============================================================

def compute_boundary_distance(ss_aligned):
    """
    For each residue, compute distance to nearest H/nonH boundary.

    ss_aligned: array of 'H', 'E', 'C' labels (aligned to V_re indices).
    Returns: d_bnd array of same length, where d_bnd[i] = min distance
             to a position where is_helix changes.
    """
    N = len(ss_aligned)
    is_H = (ss_aligned == 'H')
    d_bnd = np.full(N, N, dtype=int)  # initialize to large value

    # Find boundary positions: where is_H[i] != is_H[i+1]
    # A boundary is between i and i+1; both i and i+1 have d_bnd=0
    for i in range(N - 1):
        if is_H[i] != is_H[i + 1]:
            d_bnd[i] = 0
            d_bnd[i + 1] = 0

    # Forward pass: propagate minimum distance from left
    for i in range(1, N):
        d_bnd[i] = min(d_bnd[i], d_bnd[i - 1] + 1)

    # Backward pass: propagate minimum distance from right
    for i in range(N - 2, -1, -1):
        d_bnd[i] = min(d_bnd[i], d_bnd[i + 1] + 1)

    return d_bnd


# ============================================================
# Main
# ============================================================

def main():
    t0 = time.time()

    # Load dataset index
    idx = pd.read_csv(os.path.join(DATA, 'dataset_index.csv'))
    print(f"Dataset: {len(idx)} chains")

    # ── Step 1: Compute boundary distances for all residues ──
    print("\n=== Step 1: Computing boundary distances ===")

    # We need per-chain data. Collect everything chain by chain.
    all_hspec = {sigma: [] for sigma in SIGMAS}
    all_labels = []
    all_dbnd = []
    all_E = []

    # For each sigma, we need to compute hspec on the fly (since the npz
    # stores flattened arrays without per-chain boundary info).
    # Actually, let's compute hspec per chain per sigma.

    n_chains = 0
    n_residues = 0

    for _, row in idx.iterrows():
        chain_id = f"{row['pdb_id']}_{row['chain_id']}"

        # Load geometry
        geom_path = os.path.join(DATA, 'geometry', f'{chain_id}.npz')
        if not os.path.exists(geom_path):
            continue
        geom = np.load(geom_path)
        V_re = geom['V_re']
        E = geom['E']
        N_vr = len(V_re)

        # Load DSSP
        dssp_path = os.path.join(DATA, 'dssp', f'{chain_id}.npy')
        if not os.path.exists(dssp_path):
            continue
        ss_full = np.load(dssp_path, allow_pickle=True)

        # Align: ss[2:N-2] where N = len(ss_full), should match V_re length
        ss_aligned = ss_full[2:2 + N_vr]
        if len(ss_aligned) != N_vr:
            # Try truncation
            min_len = min(len(ss_aligned), N_vr)
            ss_aligned = ss_aligned[:min_len]
            V_re = V_re[:min_len]
            E = E[:min_len]

        if len(ss_aligned) < 5:
            continue

        # Compute boundary distance
        d_bnd = compute_boundary_distance(ss_aligned)

        # Compute hspec for each sigma
        for sigma in SIGMAS:
            freqs, times, Sxx = compute_stft(V_re, sigma)
            hspec = compute_spectral_entropy(Sxx)

            # Align hspec to V_re indices
            # STFT with boundary=None, padded=False: output length may differ
            n_hspec = len(hspec)
            half_win = int(round(6 * sigma)) // 2

            # The STFT output corresponds to centered positions
            # With noverlap = nperseg-1, we get one output per valid position
            # First output at index half_win, last at N_vr - 1 - half_win
            if n_hspec < len(V_re):
                # Pad with NaN to align
                hspec_aligned = np.full(len(V_re), np.nan)
                start = half_win
                end = start + n_hspec
                if end <= len(V_re):
                    hspec_aligned[start:end] = hspec
                else:
                    hspec_aligned[start:start + min(n_hspec, len(V_re) - start)] = hspec[:len(V_re) - start]
            else:
                hspec_aligned = hspec[:len(V_re)]

            all_hspec[sigma].append(hspec_aligned[:len(ss_aligned)])

        all_labels.append(ss_aligned)
        all_dbnd.append(d_bnd)
        all_E.append(E[:len(ss_aligned)])
        n_chains += 1
        n_residues += len(ss_aligned)

    print(f"Processed {n_chains} chains, {n_residues} residues")

    # Concatenate
    labels_all = np.concatenate(all_labels)
    dbnd_all = np.concatenate(all_dbnd)
    E_all = np.concatenate(all_E)
    hspec_all = {}
    for sigma in SIGMAS:
        hspec_all[sigma] = np.concatenate(all_hspec[sigma])

    is_helix = (labels_all == 'H')
    print(f"Helix: {is_helix.sum()} ({100*is_helix.mean():.1f}%), "
          f"Non-helix: {(~is_helix).sum()} ({100*(~is_helix).mean():.1f}%)")
    print(f"d_bnd distribution: min={dbnd_all.min()}, max={dbnd_all.max()}, "
          f"mean={dbnd_all.mean():.1f}, median={np.median(dbnd_all):.0f}")

    # ── Step 2: Compute AUC per (sigma, layer) ──
    print("\n=== Step 2: AUC per (sigma, layer) ===")

    results = []

    for layer_name, d_lo, d_hi in LAYER_DEFS:
        mask_layer = (dbnd_all >= d_lo) & (dbnd_all <= d_hi)
        n_layer = mask_layer.sum()
        n_H_layer = (is_helix & mask_layer).sum()
        n_nonH_layer = (~is_helix & mask_layer).sum()

        print(f"\n  Layer {layer_name}: {n_layer} residues "
              f"(H={n_H_layer}, nonH={n_nonH_layer})")

        if n_H_layer < 10 or n_nonH_layer < 10:
            print(f"    Skipping: too few samples")
            for sigma in SIGMAS:
                results.append({
                    'layer': layer_name, 'd_lo': d_lo, 'd_hi': d_hi,
                    'sigma': sigma, 'n_total': n_layer,
                    'n_helix': n_H_layer, 'n_nonhelix': n_nonH_layer,
                    'auc_hspec': np.nan, 'auc_E': np.nan
                })
            continue

        # E[n] AUC for this layer (sigma-independent)
        valid_E = ~np.isnan(E_all[mask_layer])
        if valid_E.sum() > 10:
            auc_E = roc_auc_score(
                is_helix[mask_layer][valid_E],
                -E_all[mask_layer][valid_E]  # lower E → more helix
            )
        else:
            auc_E = np.nan

        for sigma in SIGMAS:
            h = hspec_all[sigma][mask_layer]
            valid = ~np.isnan(h)
            if valid.sum() < 20 or is_helix[mask_layer][valid].sum() < 5:
                auc_h = np.nan
            else:
                auc_h = roc_auc_score(
                    is_helix[mask_layer][valid],
                    -h[valid]  # lower H_spec → more helix
                )

            results.append({
                'layer': layer_name, 'd_lo': d_lo, 'd_hi': d_hi,
                'sigma': sigma, 'n_total': n_layer,
                'n_helix': n_H_layer, 'n_nonhelix': n_nonH_layer,
                'auc_hspec': auc_h, 'auc_E': auc_E
            })

            print(f"    σ={sigma:.1f}: AUC_hspec={auc_h:.4f}" if not np.isnan(auc_h)
                  else f"    σ={sigma:.1f}: AUC_hspec=NaN")

    # Also compute overall AUC per sigma
    print("\n  Overall (all residues):")
    for sigma in SIGMAS:
        h = hspec_all[sigma]
        valid = ~np.isnan(h)
        if valid.sum() > 20:
            auc_h = roc_auc_score(is_helix[valid], -h[valid])
        else:
            auc_h = np.nan

        valid_E_all = ~np.isnan(E_all)
        auc_E_overall = roc_auc_score(is_helix[valid_E_all], -E_all[valid_E_all])

        results.append({
            'layer': 'all', 'd_lo': 0, 'd_hi': 999,
            'sigma': sigma, 'n_total': len(labels_all),
            'n_helix': is_helix.sum(), 'n_nonhelix': (~is_helix).sum(),
            'auc_hspec': auc_h, 'auc_E': auc_E_overall
        })
        print(f"    σ={sigma:.1f}: AUC_hspec={auc_h:.4f}" if not np.isnan(auc_h)
              else f"    σ={sigma:.1f}: AUC_hspec=NaN")

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(DATA, 'boundary_contamination_validation.csv'), index=False)
    print(f"\nSaved results to boundary_contamination_validation.csv")

    # ── Step 3: Compute layer statistics ──
    print("\n=== Step 3: Layer statistics ===")
    layer_stats = []
    for layer_name, d_lo, d_hi in LAYER_DEFS:
        mask = (dbnd_all >= d_lo) & (dbnd_all <= d_hi)
        n = mask.sum()
        frac = n / len(dbnd_all)
        h_frac = is_helix[mask].mean() if n > 0 else 0
        layer_stats.append({
            'layer': layer_name, 'n': n, 'frac': frac, 'helix_frac': h_frac
        })
        print(f"  {layer_name}: n={n} ({100*frac:.1f}%), helix={100*h_frac:.1f}%")

    # Effective contamination radius for each sigma
    print("\n  Effective contamination radius (3σ rule):")
    for sigma in SIGMAS:
        r_contam = int(round(3 * sigma))
        n_contam = (dbnd_all <= r_contam).sum()
        f_contam = n_contam / len(dbnd_all)
        print(f"    σ={sigma:.1f}: r_contam={r_contam}, "
              f"f_contam={100*f_contam:.1f}% ({n_contam} residues)")

    # ── Step 4: Save npz ──
    np.savez_compressed(
        os.path.join(DATA, 'boundary_contamination_validation.npz'),
        dbnd_all=dbnd_all,
        labels_all=labels_all,
        E_all=E_all,
        **{f'hspec_sigma{s}': hspec_all[s] for s in SIGMAS}
    )

    # ── Step 5: Plot ──
    print("\n=== Step 5: Plotting ===")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel A: AUC(σ) per layer — line plot
    ax = axes[0, 0]
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(LAYER_DEFS)))
    for i, (layer_name, _, _) in enumerate(LAYER_DEFS):
        sub = df[(df['layer'] == layer_name)]
        ax.plot(sub['sigma'], sub['auc_hspec'], 'o-', color=colors[i],
                label=layer_name, linewidth=1.5, markersize=4)
    # Overall
    sub_all = df[df['layer'] == 'all']
    ax.plot(sub_all['sigma'], sub_all['auc_hspec'], 'k--', linewidth=2,
            label='all', markersize=5)
    ax.axhline(0.5, color='gray', linestyle=':', alpha=0.5)
    ax.set_xlabel('σ (window width parameter)')
    ax.set_ylabel('ROC AUC (H_spec)')
    ax.set_title('A) AUC(σ) stratified by boundary distance')
    ax.legend(fontsize=8, loc='best')
    ax.set_ylim(0.4, 0.9)
    ax.grid(True, alpha=0.3)

    # Panel B: AUC heatmap (layer × σ)
    ax = axes[0, 1]
    layer_names = [ld[0] for ld in LAYER_DEFS]
    auc_matrix = np.full((len(LAYER_DEFS), len(SIGMAS)), np.nan)
    for i, (layer_name, _, _) in enumerate(LAYER_DEFS):
        for j, sigma in enumerate(SIGMAS):
            row = df[(df['layer'] == layer_name) & (df['sigma'] == sigma)]
            if len(row) > 0:
                auc_matrix[i, j] = row['auc_hspec'].values[0]

    im = ax.imshow(auc_matrix, aspect='auto', cmap='RdYlGn',
                   vmin=0.45, vmax=0.85)
    ax.set_xticks(range(len(SIGMAS)))
    ax.set_xticklabels([f'{s:.1f}' for s in SIGMAS], fontsize=8)
    ax.set_yticks(range(len(LAYER_DEFS)))
    ax.set_yticklabels(layer_names, fontsize=9)
    ax.set_xlabel('σ')
    ax.set_ylabel('Boundary distance layer')
    ax.set_title('B) AUC heatmap: layer × σ')
    plt.colorbar(im, ax=ax, label='AUC')
    # Annotate cells
    for i in range(auc_matrix.shape[0]):
        for j in range(auc_matrix.shape[1]):
            v = auc_matrix[i, j]
            if not np.isnan(v):
                ax.text(j, i, f'{v:.3f}', ha='center', va='center',
                        fontsize=6, color='black' if 0.55 < v < 0.75 else 'white')

    # Panel C: d_bnd distribution histogram
    ax = axes[1, 0]
    max_d = min(dbnd_all.max(), 30)
    bins = np.arange(0, max_d + 2) - 0.5
    ax.hist(dbnd_all[is_helix], bins=bins, alpha=0.6, label='Helix',
            color='tab:red', density=True)
    ax.hist(dbnd_all[~is_helix], bins=bins, alpha=0.6, label='Non-helix',
            color='tab:blue', density=True)
    ax.set_xlabel('d_bnd (distance to nearest H/nonH boundary)')
    ax.set_ylabel('Density')
    ax.set_title('C) Boundary distance distribution')
    ax.legend()
    ax.set_xlim(-0.5, 25.5)
    ax.grid(True, alpha=0.3)

    # Panel D: ΔAUC = AUC(interior) - AUC(boundary) vs σ
    ax = axes[1, 1]
    # Interior = d≥8, boundary = d=0
    interior_aucs = []
    boundary_aucs = []
    for sigma in SIGMAS:
        row_int = df[(df['layer'] == 'd≥8') & (df['sigma'] == sigma)]
        row_bnd = df[(df['layer'] == 'd=0') & (df['sigma'] == sigma)]
        interior_aucs.append(row_int['auc_hspec'].values[0] if len(row_int) > 0 else np.nan)
        boundary_aucs.append(row_bnd['auc_hspec'].values[0] if len(row_bnd) > 0 else np.nan)

    interior_aucs = np.array(interior_aucs)
    boundary_aucs = np.array(boundary_aucs)

    ax.plot(SIGMAS, interior_aucs, 'go-', label='Interior (d≥8)', linewidth=2)
    ax.plot(SIGMAS, boundary_aucs, 'rs-', label='Boundary (d=0)', linewidth=2)
    ax.plot(SIGMAS, sub_all['auc_hspec'].values, 'k^--', label='Overall', linewidth=1.5)

    # E[n] baseline
    auc_E_val = df[(df['layer'] == 'all') & (df['sigma'] == SIGMAS[0])]['auc_E'].values[0]
    ax.axhline(auc_E_val, color='orange', linestyle=':', linewidth=1.5,
               label=f'E[n] baseline ({auc_E_val:.3f})')
    ax.axhline(0.5, color='gray', linestyle=':', alpha=0.5)
    ax.set_xlabel('σ')
    ax.set_ylabel('ROC AUC')
    ax.set_title('D) Interior vs boundary AUC(σ)')
    ax.legend(fontsize=8)
    ax.set_ylim(0.4, 0.9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(FIG, 'boundary_contamination_validation.png')
    plt.savefig(fig_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"Saved figure to {fig_path}")

    # ── Summary ──
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"\nL1.2 prediction: Interior AUC increases with σ, boundary AUC decreases.")
    print(f"\nInterior (d≥8) AUC trend: {interior_aucs[0]:.4f} (σ=1.5) → {interior_aucs[-1]:.4f} (σ=8.0)")
    print(f"Boundary (d=0)  AUC trend: {boundary_aucs[0]:.4f} (σ=1.5) → {boundary_aucs[-1]:.4f} (σ=8.0)")
    print(f"Overall         AUC trend: {sub_all['auc_hspec'].values[0]:.4f} (σ=1.5) → {sub_all['auc_hspec'].values[-1]:.4f} (σ=8.0)")

    # Check monotonicity
    int_diff = np.diff(interior_aucs[~np.isnan(interior_aucs)])
    bnd_diff = np.diff(boundary_aucs[~np.isnan(boundary_aucs)])
    print(f"\nInterior AUC monotonically increasing? {np.all(int_diff >= -0.005)}")
    print(f"Boundary AUC monotonically decreasing? {np.all(bnd_diff <= 0.005)}")

    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed:.1f}s")


if __name__ == '__main__':
    main()
