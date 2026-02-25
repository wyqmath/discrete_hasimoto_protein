#!/usr/bin/env python3
"""
16_segmented_prediction.py
===========================
Segmented prediction comparison: E[n]>0.10 (Paper 2) vs H_spec[n;σ*]>θ*

For each chain in the extended helical peptide set (251 chains):
  - Method A: segment at E[n] > 0.10 (Paper 2 baseline)
  - Method B: segment at H_spec[n;σ*] > θ* (spectral entropy)
  - Baseline: whole-chain average prediction (no segmentation)
Each segment is independently predicted using (κ_avg, τ_avg, bl_avg).

Input:
  - 3.0/data/helical_peptides_index.csv
  - 3.0/data/geometry/{tag}.npz  (ca_coords, kappa, tau, bond_lengths, E)
  - 3.0/data/hspec_sigma1.5.npz  (for CullPDB chains in main dataset)

Output:
  - 3.0/data/segmented_prediction_results.csv
  - 3.0/figures/segmentation_comparison.png
  - Console summary
"""

import numpy as np
import pandas as pd
from scipy.signal import stft as scipy_stft
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, sys

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, 'data')
FIG_DIR = os.path.join(BASE, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

SIGMA_STAR = 1.5
E_THRESHOLD = 0.10

# ============================================================
# Self-contained math functions (from 2.0/00_core_math.py)
# ============================================================

def compute_geometry(coords):
    """Discrete Frenet geometry from Cα coordinates.
    Returns: kappa [N-2], tau [N-3], bond_lengths [N-1]
    """
    dr = np.diff(coords, axis=0)
    bl = np.linalg.norm(dr, axis=1)
    t = dr / bl[:, None]
    cos_k = np.clip(np.sum(t[:-1] * t[1:], axis=1), -1, 1)
    kappa = np.arccos(cos_k)
    b = np.cross(t[:-1], t[1:])
    bn = np.linalg.norm(b, axis=1, keepdims=True)
    bh = b / np.where(bn < 1e-10, 1e-10, bn)
    ct = np.clip(np.sum(bh[:-1] * bh[1:], axis=1), -1, 1)
    st = np.sum(np.cross(bh[:-1], bh[1:]) * t[1:-1], axis=1)
    tau = np.arctan2(st, ct)
    return kappa, tau, bl


def reconstruct_3d(kappa, tau, bond_lengths, r0=None, t0=None, n0=None):
    """Reconstruct 3D Cα coordinates from (κ, τ, bl)."""
    N = len(bond_lengths) + 1
    if r0 is None: r0 = np.array([0., 0., 0.])
    if t0 is None: t0 = np.array([1., 0., 0.])
    if n0 is None: n0 = np.array([0., 1., 0.])
    t0 = t0 / np.linalg.norm(t0)
    n0 = n0 / np.linalg.norm(n0)
    b0 = np.cross(t0, n0); b0 /= np.linalg.norm(b0)
    n0 = np.cross(b0, t0)
    coords = np.zeros((N, 3))
    coords[0] = r0
    tv, nv, bv = t0.copy(), n0.copy(), b0.copy()
    for i in range(N - 1):
        coords[i+1] = coords[i] + bond_lengths[i] * tv
        if i < len(kappa):
            ck, sk = np.cos(kappa[i]), np.sin(kappa[i])
            tn = ck * tv + sk * nv
            nn = -sk * tv + ck * nv
            tv = tn / np.linalg.norm(tn)
            nv = nn / np.linalg.norm(nn)
            bv = np.cross(tv, nv); bv /= np.linalg.norm(bv)
        if i < len(tau):
            ct, st_ = np.cos(tau[i]), np.sin(tau[i])
            nn = ct * nv + st_ * bv
            bn = -st_ * nv + ct * bv
            nv = nn / np.linalg.norm(nn)
            bv = bn / np.linalg.norm(bn)
    return coords


def kabsch_rmsd(P, Q):
    """RMSD after Kabsch alignment."""
    p0 = P - P.mean(0)
    q0 = Q - Q.mean(0)
    H = p0.T @ q0
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1, 1, np.sign(d)]) @ U.T
    return np.sqrt(np.mean(np.sum((p0 @ R.T - q0) ** 2, axis=1)))


def get_initial_frame(coords):
    """Extract initial Frenet frame from experimental structure."""
    dr0 = coords[1] - coords[0]
    t0v = dr0 / np.linalg.norm(dr0)
    dr1 = coords[2] - coords[1]
    t1v = dr1 / np.linalg.norm(dr1)
    n0v = t1v - np.dot(t1v, t0v) * t0v
    n0_norm = np.linalg.norm(n0v)
    if n0_norm < 1e-10:
        n0v = np.array([0., 1., 0.])
    else:
        n0v = n0v / n0_norm
    return t0v, n0v


# ============================================================
# STFT / spectral entropy (self-contained, from 15_*)
# ============================================================

def compute_stft(V_re, sigma):
    nperseg = int(round(6 * sigma))
    if nperseg % 2 == 0: nperseg += 1
    if nperseg > len(V_re):
        nperseg = len(V_re) if len(V_re) % 2 == 1 else len(V_re) - 1
    if nperseg < 3: nperseg = 3
    noverlap = nperseg - 1
    freqs, times, Zxx = scipy_stft(
        V_re, fs=1.0, window=('gaussian', sigma),
        nperseg=nperseg, noverlap=noverlap,
        boundary=None, padded=False
    )
    return freqs, times, np.abs(Zxx) ** 2


def compute_spectral_entropy(Sxx):
    K, T = Sxx.shape
    H_spec = np.full(T, np.nan)
    log_K = np.log(K)
    if log_K == 0: return H_spec
    for t in range(T):
        col = Sxx[:, t]
        total = col.sum()
        if total <= 0: continue
        p = col / total
        mask = p > 0
        H = -np.sum(p[mask] * np.log(p[mask]))
        H_spec[t] = H / log_K
    return H_spec


def align_hspec_to_signal(times, H_spec, L):
    """Align H_spec (from STFT time bins) to V_re indices [0..L-1]."""
    aligned = np.full(L, np.nan)
    for i, tv in enumerate(times):
        idx = int(round(tv))
        if 0 <= idx < L:
            aligned[idx] = H_spec[i]
    # Interpolate NaN gaps
    valid = ~np.isnan(aligned)
    if valid.sum() >= 2:
        xp = np.where(valid)[0]
        fp = aligned[valid]
        all_x = np.arange(L)
        aligned = np.interp(all_x, xp, fp)
    return aligned


def compute_hspec_for_chain(V_re, sigma):
    """Compute H_spec aligned to V_re indices."""
    if len(V_re) < 5:
        return np.full(len(V_re), np.nan)
    freqs, times, Sxx = compute_stft(V_re, sigma)
    H_raw = compute_spectral_entropy(Sxx)
    return align_hspec_to_signal(times, H_raw, len(V_re))


# ============================================================
# Segmented prediction core
# ============================================================

def predict_whole_chain(coords, kappa, tau, bl):
    """Baseline: whole-chain average prediction."""
    N = len(coords)
    if len(kappa) < 2 or len(tau) < 1:
        return np.nan
    k_avg, t_avg, bl_avg = np.mean(kappa), np.mean(tau), np.mean(bl)
    kp = np.full(N - 2, k_avg)
    tp = np.full(N - 3, t_avg)
    blp = np.full(N - 1, bl_avg)
    t0v, n0v = get_initial_frame(coords)
    pred = reconstruct_3d(kp, tp, blp, r0=coords[0], t0=t0v, n0=n0v)
    return kabsch_rmsd(pred, coords)


def find_segments(indicator, threshold, N_ca):
    """Find segments by cutting at positions where indicator > threshold.

    indicator: array of length L (aligned to V_re indices, which correspond
               to Cα indices [2..N-3] approximately).
    threshold: scalar
    N_ca: total number of Cα atoms

    Returns: list of (start, end) tuples in Cα index space.
    """
    if len(indicator) == 0:
        return [(0, N_ca)]

    # indicator[i] corresponds to V_re[i], which maps to ~Cα index i+2
    cut_indices = np.where(indicator > threshold)[0]

    if len(cut_indices) == 0:
        return [(0, N_ca)]

    # Map to Cα space: V_re index i -> Cα index i+2
    cut_ca = np.unique(cut_indices + 2)
    cut_ca = cut_ca[(cut_ca > 2) & (cut_ca < N_ca - 2)]

    if len(cut_ca) == 0:
        return [(0, N_ca)]

    boundaries = [0] + cut_ca.tolist() + [N_ca]
    segments = []
    for i in range(len(boundaries) - 1):
        s, e = boundaries[i], boundaries[i + 1]
        if e - s >= 4:  # need at least 4 Cα for κ/τ
            segments.append((s, e))
    return segments if segments else [(0, N_ca)]


def predict_segmented(coords, kappa_full, tau_full, bl_full, segments):
    """Segmented prediction: each segment uses its own (κ_avg, τ_avg, bl_avg).

    Returns: overall RMSD, list of per-segment RMSDs, coverage, n_segments
    """
    N = len(coords)
    all_pred = np.full_like(coords, np.nan)
    seg_rmsds = []

    for s, e in segments:
        seg_coords = coords[s:e]
        seg_kappa, seg_tau, seg_bl = compute_geometry(seg_coords)

        if len(seg_kappa) < 2 or len(seg_tau) < 1:
            all_pred[s:e] = seg_coords
            seg_rmsds.append(0.0)
            continue

        seg_N = e - s
        k_avg = np.mean(seg_kappa)
        t_avg = np.mean(seg_tau)
        bl_avg = np.mean(seg_bl)

        kp = np.full(seg_N - 2, k_avg)
        tp = np.full(seg_N - 3, t_avg)
        blp = np.full(seg_N - 1, bl_avg)

        t0v, n0v = get_initial_frame(seg_coords)
        seg_pred = reconstruct_3d(kp, tp, blp, r0=seg_coords[0], t0=t0v, n0=n0v)
        all_pred[s:e] = seg_pred
        seg_rmsds.append(kabsch_rmsd(seg_pred, seg_coords))

    valid = ~np.isnan(all_pred[:, 0])
    n_valid = np.sum(valid)
    if n_valid >= 4:
        rmsd = kabsch_rmsd(all_pred[valid], coords[valid])
    else:
        rmsd = np.nan

    return rmsd, seg_rmsds, n_valid / N, len(segments)


# ============================================================
# Optimal θ* for H_spec via Youden's J on the full dataset
# ============================================================

def find_optimal_hspec_threshold():
    """Find θ* that maximizes Youden's J for H_spec as helix detector.

    Uses the main dataset (hspec_sigma1.5.npz) with DSSP labels.
    """
    npz = np.load(os.path.join(DATA_DIR, f'hspec_sigma{SIGMA_STAR}.npz'), allow_pickle=True)
    hspec = npz['hspec_all']
    labels_raw = npz['labels_all']  # 'H'=helix, 'E'=sheet, 'C'=coil

    # Convert to binary: helix=1, non-helix=0
    is_helix = (labels_raw == 'H').astype(int)

    # Remove NaN
    valid = ~np.isnan(hspec)
    hspec = hspec[valid]
    is_helix = is_helix[valid]

    print(f"  Label distribution: H={np.sum(is_helix==1)}, non-H={np.sum(is_helix==0)}")

    # For H_spec: helix has LOWER entropy, so we predict helix when H_spec < θ
    # Equivalently, predict non-helix (= cut point) when H_spec > θ
    # Scan thresholds
    thresholds = np.linspace(np.nanpercentile(hspec, 5),
                             np.nanpercentile(hspec, 95), 200)
    best_J, best_theta = -1, 0.4
    for theta in thresholds:
        pred_helix = hspec < theta  # helix = low entropy
        TP = np.sum(pred_helix & (is_helix == 1))
        FN = np.sum(~pred_helix & (is_helix == 1))
        TN = np.sum(~pred_helix & (is_helix == 0))
        FP = np.sum(pred_helix & (is_helix == 0))
        sens = TP / (TP + FN) if (TP + FN) > 0 else 0
        spec = TN / (TN + FP) if (TN + FP) > 0 else 0
        J = sens + spec - 1
        if J > best_J:
            best_J = J
            best_theta = theta

    print(f"  Optimal H_spec threshold θ* = {best_theta:.4f} (Youden's J = {best_J:.4f})")
    return best_theta


# ============================================================
# Main pipeline
# ============================================================

def main():
    print("=" * 70)
    print("16_segmented_prediction.py — Segmented Prediction Comparison")
    print("=" * 70)

    # Load helical peptide index
    hp = pd.read_csv(os.path.join(DATA_DIR, 'helical_peptides_index.csv'))
    print(f"\nLoaded {len(hp)} helical peptide chains")
    print(f"  Paper2 subset: {hp.is_in_paper2_50.sum()}")
    print(f"  CullPDB subset: {(hp.source == 'cullpdb').sum()}")

    # Find optimal θ*
    print("\nFinding optimal H_spec threshold...")
    theta_star = find_optimal_hspec_threshold()

    # Process each chain
    results = []
    n_ok, n_fail = 0, 0

    for _, row in hp.iterrows():
        tag = row['chain_tag']
        geom_path = os.path.join(DATA_DIR, row['geometry_file'])

        if not os.path.exists(geom_path):
            n_fail += 1
            continue

        g = np.load(geom_path)
        coords = g['ca_coords']
        kappa = g['kappa']
        tau = g['tau']
        bl = g['bond_lengths']
        E = g['E']
        V_re = g['V_re']
        N = len(coords)

        if len(kappa) < 3 or len(tau) < 2 or len(E) < 3:
            n_fail += 1
            continue

        # Compute H_spec
        H_spec = compute_hspec_for_chain(V_re, SIGMA_STAR)

        # Baseline: whole-chain average
        rmsd_baseline = predict_whole_chain(coords, kappa, tau, bl)

        # Method A: E[n] > 0.10
        segs_A = find_segments(E, E_THRESHOLD, N)
        rmsd_A, seg_rmsds_A, cov_A, nseg_A = predict_segmented(
            coords, kappa, tau, bl, segs_A)

        # Method B: H_spec > θ*
        # Use only non-NaN portion of H_spec for segmentation
        H_for_seg = H_spec.copy()
        H_for_seg[np.isnan(H_for_seg)] = 0.0  # NaN → 0 (won't trigger cut)
        segs_B = find_segments(H_for_seg, theta_star, N)
        rmsd_B, seg_rmsds_B, cov_B, nseg_B = predict_segmented(
            coords, kappa, tau, bl, segs_B)

        results.append({
            'chain_tag': tag,
            'length': N,
            'helix_fraction': row['helix_fraction'],
            'is_in_paper2_50': row['is_in_paper2_50'],
            'source': row['source'],
            'rmsd_baseline': rmsd_baseline,
            'rmsd_E': rmsd_A,
            'nseg_E': nseg_A,
            'coverage_E': cov_A,
            'rmsd_Hspec': rmsd_B,
            'nseg_Hspec': nseg_B,
            'coverage_Hspec': cov_B,
            'mean_E': np.mean(E),
            'mean_Hspec': np.nanmean(H_spec),
        })
        n_ok += 1

    print(f"\nProcessed: {n_ok} OK, {n_fail} failed")

    df = pd.DataFrame(results)
    csv_path = os.path.join(DATA_DIR, 'segmented_prediction_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    # ── Summary statistics ──
    print_summary(df, theta_star)

    # ── Plot ──
    plot_comparison(df, theta_star)


def print_summary(df, theta_star):
    """Print comparison summary."""
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)

    for label, subset in [("ALL chains", df),
                          ("Paper2 subset", df[df.is_in_paper2_50 == 1]),
                          ("CullPDB subset", df[df.source == 'cullpdb'])]:
        if len(subset) == 0:
            continue
        print(f"\n  {label} (n={len(subset)}):")

        for method, col in [("Baseline (whole-chain)", 'rmsd_baseline'),
                            ("Method A: E>0.10", 'rmsd_E'),
                            (f"Method B: H_spec>θ*={theta_star:.3f}", 'rmsd_Hspec')]:
            vals = subset[col].dropna()
            if len(vals) == 0:
                continue
            med = np.median(vals)
            mean = np.mean(vals)
            lt1 = 100 * np.mean(vals < 1.0)
            lt2 = 100 * np.mean(vals < 2.0)
            print(f"    {method}:")
            print(f"      median={med:.3f}Å, mean={mean:.3f}Å, "
                  f"<1Å: {lt1:.1f}%, <2Å: {lt2:.1f}%")

        # Wilcoxon signed-rank test: E vs H_spec
        both_valid = subset[['rmsd_E', 'rmsd_Hspec']].dropna()
        if len(both_valid) >= 10:
            diff = both_valid['rmsd_E'] - both_valid['rmsd_Hspec']
            if np.any(diff != 0):
                stat, pval = wilcoxon(diff)
                better_hspec = np.sum(diff > 0)
                better_E = np.sum(diff < 0)
                tied = np.sum(diff == 0)
                print(f"    Wilcoxon E vs H_spec: p={pval:.4g}, "
                      f"H_spec better: {better_hspec}, E better: {better_E}, tied: {tied}")

    # Segment count statistics
    print(f"\n  Segment counts (all chains):")
    print(f"    E>0.10:  mean={df.nseg_E.mean():.1f}, "
          f"median={df.nseg_E.median():.0f}, max={df.nseg_E.max():.0f}")
    print(f"    H_spec>θ*: mean={df.nseg_Hspec.mean():.1f}, "
          f"median={df.nseg_Hspec.median():.0f}, max={df.nseg_Hspec.max():.0f}")


def plot_comparison(df, theta_star):
    """6-panel comparison figure."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    # (a) RMSD distribution: baseline vs E vs H_spec (box plot)
    ax = axes[0, 0]
    data_box = [df.rmsd_baseline.dropna(), df.rmsd_E.dropna(), df.rmsd_Hspec.dropna()]
    labels_box = ['Baseline', 'E>0.10', f'H_spec>θ*']
    bp = ax.boxplot(data_box, tick_labels=labels_box, patch_artist=True,
                    showfliers=True, flierprops=dict(markersize=3, alpha=0.5))
    colors = ['#95a5a6', '#e74c3c', '#3498db']
    for patch, c in zip(bp['boxes'], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    ax.set_ylabel('RMSD (Å)')
    ax.set_title('(a) RMSD distribution — all chains')
    ax.axhline(2.0, color='gray', ls='--', lw=0.8, alpha=0.5)

    # (b) Paired scatter: RMSD_E vs RMSD_Hspec
    ax = axes[0, 1]
    both = df[['rmsd_E', 'rmsd_Hspec', 'is_in_paper2_50']].dropna()
    p2 = both[both.is_in_paper2_50 == 1]
    cp = both[both.is_in_paper2_50 == 0]
    ax.scatter(cp.rmsd_E, cp.rmsd_Hspec, c='#3498db', s=20, alpha=0.6,
               label=f'CullPDB (n={len(cp)})', edgecolors='none')
    ax.scatter(p2.rmsd_E, p2.rmsd_Hspec, c='#e74c3c', s=30, alpha=0.8,
               label=f'Paper2 (n={len(p2)})', edgecolors='none')
    lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, lim], [0, lim], 'k--', lw=0.8, alpha=0.5)
    ax.set_xlabel('RMSD — E>0.10 (Å)')
    ax.set_ylabel('RMSD — H_spec>θ* (Å)')
    ax.set_title('(b) Paired RMSD comparison')
    ax.legend(fontsize=8)

    # (c) Success rate (<2Å) bar chart: all / Paper2 / CullPDB
    ax = axes[0, 2]
    groups = ['All', 'Paper2', 'CullPDB']
    subsets = [df, df[df.is_in_paper2_50 == 1], df[df.source == 'cullpdb']]
    x = np.arange(len(groups))
    w = 0.25
    for i, (col, label, color) in enumerate([
        ('rmsd_baseline', 'Baseline', '#95a5a6'),
        ('rmsd_E', 'E>0.10', '#e74c3c'),
        ('rmsd_Hspec', 'H_spec>θ*', '#3498db')
    ]):
        rates = []
        for sub in subsets:
            vals = sub[col].dropna()
            rates.append(100 * np.mean(vals < 2.0) if len(vals) > 0 else 0)
        ax.bar(x + (i - 1) * w, rates, w, label=label, color=color, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel('Success rate (RMSD < 2Å) %')
    ax.set_title('(c) Success rate comparison')
    ax.legend(fontsize=8)
    ax.set_ylim(0, 105)

    # (d) RMSD improvement (E - H_spec) histogram
    ax = axes[1, 0]
    diff = df.rmsd_E - df.rmsd_Hspec
    diff_valid = diff.dropna()
    ax.hist(diff_valid, bins=40, color='#2ecc71', alpha=0.7, edgecolor='white')
    ax.axvline(0, color='k', ls='--', lw=1)
    ax.axvline(diff_valid.median(), color='red', ls='-', lw=1.5,
               label=f'median={diff_valid.median():.3f}Å')
    ax.set_xlabel('ΔRMSD = RMSD(E) − RMSD(H_spec) (Å)')
    ax.set_ylabel('Count')
    ax.set_title('(d) RMSD improvement (>0 = H_spec better)')
    ax.legend(fontsize=8)

    # (e) Paper2 subset: paired bar chart per chain (sorted by baseline RMSD)
    ax = axes[1, 1]
    p2_df = df[df.is_in_paper2_50 == 1].sort_values('rmsd_baseline', ascending=False).head(20)
    if len(p2_df) > 0:
        y = np.arange(len(p2_df))
        ax.barh(y + 0.2, p2_df.rmsd_baseline, 0.25, label='Baseline', color='#95a5a6', alpha=0.7)
        ax.barh(y, p2_df.rmsd_E, 0.25, label='E>0.10', color='#e74c3c', alpha=0.7)
        ax.barh(y - 0.2, p2_df.rmsd_Hspec, 0.25, label='H_spec>θ*', color='#3498db', alpha=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels(p2_df.chain_tag, fontsize=6)
        ax.axvline(2.0, color='gray', ls='--', lw=0.8)
        ax.set_xlabel('RMSD (Å)')
        ax.set_title('(e) Paper2 top-20 chains (by baseline RMSD)')
        ax.legend(fontsize=7, loc='lower right')

    # (f) Number of segments comparison
    ax = axes[1, 2]
    ax.scatter(df.nseg_E, df.nseg_Hspec, c=df.helix_fraction, cmap='RdYlBu_r',
               s=20, alpha=0.6, edgecolors='none')
    lim = max(df.nseg_E.max(), df.nseg_Hspec.max()) + 1
    ax.plot([0, lim], [0, lim], 'k--', lw=0.8, alpha=0.5)
    ax.set_xlabel('# segments (E>0.10)')
    ax.set_ylabel('# segments (H_spec>θ*)')
    ax.set_title('(f) Segment count comparison')
    cb = plt.colorbar(ax.collections[0], ax=ax)
    cb.set_label('Helix fraction')

    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, 'segmentation_comparison.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nFigure saved: {fig_path}")


if __name__ == '__main__':
    main()
