#!/usr/bin/env python3
"""
21_lowfreq_ratio.py
====================
Low-frequency energy ratio R_LF[n] as a helix detector.

Idea: In alpha-helix regions V_re[n] is a near-constant (DC) plateau, so most
STFT energy concentrates at low frequencies => R_LF is high.  In coil/sheet
regions V_re has broadband fluctuations => R_LF is lower.

Input:
  - 3.0/data/geometry/{pdb}_{chain}.npz  (key: V_re)
  - 3.0/data/dssp/{pdb}_{chain}.npy
  - 3.0/data/dataset_index.csv
  - 3.0/data/hspec_sigma1.5.npz  (for comparison: E_all, hspec_all, labels_all)

Output:
  - 3.0/data/lowfreq_ratio_results.csv   — sweep over sigma and freq cutoff
  - 3.0/figures/lowfreq_ratio.png         — AUC comparison plot
  - Console: best R_LF AUC vs E[n] and H_spec baselines
"""

import numpy as np
import pandas as pd
from scipy.signal import stft as scipy_stft
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import time

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, 'data')
GEO_DIR = os.path.join(DATA_DIR, 'geometry')
DSSP_DIR = os.path.join(DATA_DIR, 'dssp')
FIG_DIR = os.path.join(BASE, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)


# ============================================================
# Core STFT functions (self-contained, from 07/08)
# ============================================================

def compute_stft(V_re, sigma):
    """Compute STFT of V_re using a Gaussian window."""
    nperseg = int(round(6 * sigma))
    if nperseg % 2 == 0:
        nperseg += 1
    if nperseg > len(V_re):
        nperseg = len(V_re) if len(V_re) % 2 == 1 else len(V_re) - 1

    noverlap = nperseg - 1

    freqs, times, Zxx = scipy_stft(
        V_re,
        fs=1.0,
        window=('gaussian', sigma),
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,
        padded=False
    )

    Sxx = np.abs(Zxx) ** 2
    return freqs, times, Sxx


def compute_lowfreq_ratio(Sxx, freqs, f_cutoff):
    """
    Compute low-frequency energy ratio R_LF[t] for each time frame.

    R_LF[t] = sum(Sxx[k,t] for f[k] <= f_cutoff) / sum(Sxx[:,t])

    Returns 1D array of length T.
    """
    K, T = Sxx.shape
    low_mask = freqs <= f_cutoff + 1e-12  # small eps for float comparison
    R_LF = np.full(T, np.nan)
    for t in range(T):
        total = Sxx[:, t].sum()
        if total <= 0:
            continue
        R_LF[t] = Sxx[low_mask, t].sum() / total
    return R_LF


def align_to_signal(times, values, L):
    """Align STFT-frame values to original signal indices [0, L-1]."""
    aligned = np.full(L, np.nan)
    times_int = np.round(times).astype(int)
    for i, ti in enumerate(times_int):
        if 0 <= ti < L:
            aligned[ti] = values[i]
    # Fill NaN gaps by nearest neighbor
    valid = ~np.isnan(aligned)
    if valid.sum() == 0:
        return aligned
    valid_idx = np.where(valid)[0]
    for i in range(L):
        if np.isnan(aligned[i]):
            nearest = valid_idx[np.argmin(np.abs(valid_idx - i))]
            aligned[i] = aligned[nearest]
    return aligned


# ============================================================
# DeLong test (copied from 19_combo_score.py)
# ============================================================

def delong_test(y_true, scores1, scores2):
    """Two-sided DeLong test for AUC difference. Returns z, p."""
    from scipy.stats import norm

    def _auc_and_placements(y, s):
        pos = s[y == 1]
        neg = s[y == 0]
        m, n = len(pos), len(neg)
        # V10[i] = fraction of negatives that positive i beats
        V10 = np.array([(neg < pi).sum() + 0.5 * (neg == pi).sum()
                        for pi in pos]) / n
        V01 = np.array([(pos > nj).sum() + 0.5 * (pos == nj).sum()
                        for nj in neg]) / m
        auc = V10.mean()
        return auc, V10, V01

    auc1, V10_1, V01_1 = _auc_and_placements(y_true, scores1)
    auc2, V10_2, V01_2 = _auc_and_placements(y_true, scores2)

    m = (y_true == 1).sum()
    n = (y_true == 0).sum()

    S10 = np.cov(V10_1, V10_2)  # 2x2
    S01 = np.cov(V01_1, V01_2)  # 2x2

    var = S10[0, 0] / m + S01[0, 0] / n + S10[1, 1] / m + S01[1, 1] / n \
          - 2 * S10[0, 1] / m - 2 * S01[0, 1] / n

    if var <= 0:
        return 0.0, 1.0

    z = (auc1 - auc2) / np.sqrt(var)
    p = 2 * norm.sf(abs(z))
    return z, p


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 65)
    print("21_lowfreq_ratio.py — Low-frequency energy ratio R_LF[n]")
    print("=" * 65)

    # Load dataset index
    index = pd.read_csv(os.path.join(DATA_DIR, 'dataset_index.csv'))
    chains = list(zip(index['pdb_id'], index['chain_id']))
    print(f"Dataset: {len(chains)} chains")

    # Load reference data for comparison
    ref = np.load(os.path.join(DATA_DIR, 'hspec_sigma1.5.npz'), allow_pickle=True)
    ref_E = ref['E_all']
    ref_H = ref['hspec_all']
    ref_labels = ref['labels_all']

    # Binary labels: H=1, else=0
    ref_y = (ref_labels == 'H').astype(int)
    valid_ref = ~np.isnan(ref_H) & ~np.isnan(ref_E)
    auc_E = roc_auc_score(ref_y[valid_ref], -ref_E[valid_ref])  # low E = helix
    auc_H = roc_auc_score(ref_y[valid_ref], -ref_H[valid_ref])  # low H = helix
    print(f"\nBaseline AUCs (from hspec_sigma1.5.npz):")
    print(f"  E[n] (negated):    {auc_E:.4f}")
    print(f"  H_spec (negated):  {auc_H:.4f}")

    # --- Sweep sigma and f_cutoff ---
    sigmas = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0]
    results = []

    for sigma in sigmas:
        t0 = time.time()
        print(f"\n--- sigma = {sigma} ---")

        # Compute R_LF for all chains at multiple cutoffs
        # First pass: determine frequency bins
        nperseg_test = int(round(6 * sigma))
        if nperseg_test % 2 == 0:
            nperseg_test += 1
        nfreqs = nperseg_test // 2 + 1
        test_freqs = np.arange(nfreqs) / nperseg_test
        print(f"  nperseg={nperseg_test}, freq bins: {np.round(test_freqs, 4)}")

        # Define cutoff candidates: each freq bin boundary
        # R_LF with cutoff at freq[k] means we include bins 0..k
        cutoff_candidates = test_freqs[:-1]  # exclude Nyquist (that would be R_LF=1)
        if len(cutoff_candidates) == 0:
            print("  Skipping: only 1 freq bin")
            continue

        # For each cutoff, collect R_LF across all chains
        rlf_by_cutoff = {fc: [] for fc in cutoff_candidates}
        labels_collected = []
        first_chain = True

        skipped = 0
        for pdb, ch in chains:
            tag = f"{pdb}_{ch}"
            geo_path = os.path.join(GEO_DIR, f"{tag}.npz")
            dssp_path = os.path.join(DSSP_DIR, f"{tag}.npy")
            if not os.path.exists(geo_path) or not os.path.exists(dssp_path):
                skipped += 1
                continue

            geo = np.load(geo_path)
            V_re = geo['V_re']
            dssp = np.load(dssp_path, allow_pickle=True)

            L_vr = len(V_re)
            if L_vr < nperseg_test:
                skipped += 1
                continue

            # DSSP alignment: V_re starts at residue index 2 (0-based)
            # V_re[n] is defined for n in [2, N_ca-3] where N_ca = len(ca_coords)
            # dssp has length N_ca
            dssp_aligned = dssp[2:2 + L_vr]
            if len(dssp_aligned) != L_vr:
                dssp_aligned = dssp[2:2 + L_vr] if len(dssp) > 2 + L_vr else dssp[:L_vr]

            # Compute STFT once
            freqs, times, Sxx = compute_stft(V_re, sigma)

            # For each cutoff, compute R_LF and align
            for fc in cutoff_candidates:
                rlf = compute_lowfreq_ratio(Sxx, freqs, fc)
                rlf_aligned = align_to_signal(times, rlf, L_vr)
                rlf_by_cutoff[fc].append(rlf_aligned)

            if first_chain:
                labels_collected.append(dssp_aligned)
                first_chain = False
            else:
                labels_collected.append(dssp_aligned)

        if skipped > 0:
            print(f"  Skipped {skipped} chains (missing files or too short)")

        # Concatenate
        all_labels = np.concatenate(labels_collected)
        y = (all_labels == 'H').astype(int)

        for fc in cutoff_candidates:
            all_rlf = np.concatenate(rlf_by_cutoff[fc])
            valid = ~np.isnan(all_rlf)
            n_valid = valid.sum()

            if n_valid < 100:
                print(f"  f_cutoff={fc:.4f}: too few valid ({n_valid}), skip")
                continue

            # R_LF is HIGH for helix (DC-dominated), so use directly as score
            auc_rlf = roc_auc_score(y[valid], all_rlf[valid])

            results.append({
                'sigma': sigma,
                'f_cutoff': round(fc, 6),
                'n_low_bins': int((test_freqs <= fc + 1e-12).sum()),
                'n_total_bins': nfreqs,
                'auc_rlf': round(auc_rlf, 4),
                'auc_E_neg': round(auc_E, 4),
                'auc_H_neg': round(auc_H, 4),
                'n_valid': n_valid,
            })
            print(f"  f_cutoff={fc:.4f} ({(test_freqs <= fc+1e-12).sum()}/{nfreqs} bins): "
                  f"AUC(R_LF)={auc_rlf:.4f}")

        elapsed = time.time() - t0
        print(f"  Time: {elapsed:.1f}s")

    # Save results
    df = pd.DataFrame(results)
    csv_path = os.path.join(DATA_DIR, 'lowfreq_ratio_results.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")

    if len(df) == 0:
        print("No valid results. Exiting.")
        return

    # Find best configuration
    best_idx = df['auc_rlf'].idxmax()
    best = df.loc[best_idx]
    print(f"\n{'='*65}")
    print("BEST R_LF CONFIGURATION:")
    print(f"  sigma={best['sigma']}, f_cutoff={best['f_cutoff']:.4f} "
          f"({int(best['n_low_bins'])}/{int(best['n_total_bins'])} bins)")
    print(f"  AUC(R_LF)  = {best['auc_rlf']:.4f}")
    print(f"  AUC(-E[n]) = {best['auc_E_neg']:.4f}")
    print(f"  AUC(-H)    = {best['auc_H_neg']:.4f}")
    delta_E = best['auc_rlf'] - best['auc_E_neg']
    delta_H = best['auc_rlf'] - best['auc_H_neg']
    print(f"  ΔAUC vs E[n]:  {delta_E:+.4f}")
    print(f"  ΔAUC vs H_spec: {delta_H:+.4f}")

    # --- DeLong test for best R_LF vs E[n] ---
    # Recompute best R_LF for DeLong
    best_sigma = best['sigma']
    best_fc = best['f_cutoff']
    print(f"\nRecomputing best config (sigma={best_sigma}, fc={best_fc:.4f}) for DeLong test...")

    nperseg_best = int(round(6 * best_sigma))
    if nperseg_best % 2 == 0:
        nperseg_best += 1

    all_rlf_best = []
    all_E_best = []
    all_labels_best = []

    for pdb, ch in chains:
        tag = f"{pdb}_{ch}"
        geo_path = os.path.join(GEO_DIR, f"{tag}.npz")
        dssp_path = os.path.join(DSSP_DIR, f"{tag}.npy")
        if not os.path.exists(geo_path) or not os.path.exists(dssp_path):
            continue

        geo = np.load(geo_path)
        V_re = geo['V_re']
        E = geo['E']
        dssp = np.load(dssp_path, allow_pickle=True)

        L_vr = len(V_re)
        if L_vr < nperseg_best:
            continue

        dssp_aligned = dssp[2:2 + L_vr]
        if len(dssp_aligned) != L_vr:
            dssp_aligned = dssp[2:2 + L_vr] if len(dssp) > 2 + L_vr else dssp[:L_vr]

        freqs, times, Sxx = compute_stft(V_re, best_sigma)
        rlf = compute_lowfreq_ratio(Sxx, freqs, best_fc)
        rlf_aligned = align_to_signal(times, rlf, L_vr)

        # E alignment: E has same length as V_re
        all_rlf_best.append(rlf_aligned)
        all_E_best.append(E)
        all_labels_best.append(dssp_aligned)

    all_rlf_best = np.concatenate(all_rlf_best)
    all_E_best = np.concatenate(all_E_best)
    all_labels_best = np.concatenate(all_labels_best)
    y_best = (all_labels_best == 'H').astype(int)
    valid_best = ~np.isnan(all_rlf_best)

    auc_rlf_final = roc_auc_score(y_best[valid_best], all_rlf_best[valid_best])
    auc_E_final = roc_auc_score(y_best[valid_best], -all_E_best[valid_best])

    # DeLong (subsample if too large for pairwise DeLong)
    n_test = valid_best.sum()
    if n_test > 50000:
        print(f"  Subsampling {n_test} -> 50000 for DeLong test")
        rng = np.random.RandomState(42)
        sub_idx = rng.choice(n_test, 50000, replace=False)
        y_sub = y_best[valid_best][sub_idx]
        rlf_sub = all_rlf_best[valid_best][sub_idx]
        e_sub = -all_E_best[valid_best][sub_idx]
    else:
        y_sub = y_best[valid_best]
        rlf_sub = all_rlf_best[valid_best]
        e_sub = -all_E_best[valid_best]

    z_val, p_val = delong_test(y_sub, rlf_sub, e_sub)
    print(f"  DeLong test (R_LF vs -E): z={z_val:.2f}, p={p_val:.2e}")

    # --- Combo: alpha*R_LF + (1-alpha)*(-E) ---
    # z-score normalize
    rlf_z = (all_rlf_best[valid_best] - np.nanmean(all_rlf_best[valid_best])) / (np.nanstd(all_rlf_best[valid_best]) + 1e-15)
    e_z = (-all_E_best[valid_best] - np.mean(-all_E_best[valid_best])) / (np.std(-all_E_best[valid_best]) + 1e-15)
    y_v = y_best[valid_best]

    alphas = np.arange(0, 1.01, 0.01)
    combo_aucs = []
    for a in alphas:
        S = a * e_z + (1 - a) * rlf_z
        combo_aucs.append(roc_auc_score(y_v, S))
    combo_aucs = np.array(combo_aucs)
    best_alpha = alphas[np.argmax(combo_aucs)]
    best_combo_auc = combo_aucs.max()
    print(f"\n  Combo S = α*(-E_z) + (1-α)*R_LF_z:")
    print(f"  Best α={best_alpha:.2f}, AUC={best_combo_auc:.4f}")
    print(f"  vs E-only AUC={auc_E_final:.4f}, ΔAUC={best_combo_auc - auc_E_final:+.4f}")

    # --- Figure ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # (A) AUC vs f_cutoff for each sigma
    ax = axes[0]
    for sig in df['sigma'].unique():
        sub = df[df['sigma'] == sig]
        ax.plot(sub['f_cutoff'], sub['auc_rlf'], 'o-', markersize=4,
                label=f'σ={sig}')
    ax.axhline(auc_E, color='gray', ls='--', lw=1.5, label=f'-E[n] AUC={auc_E:.4f}')
    ax.axhline(auc_H, color='green', ls=':', lw=1.5, label=f'-H_spec AUC={auc_H:.4f}')
    ax.set_xlabel('Frequency cutoff (cycles/residue)')
    ax.set_ylabel('ROC AUC')
    ax.set_title('(A) R_LF AUC vs frequency cutoff')
    ax.legend(fontsize=7, loc='best')
    ax.set_ylim(0.5, 0.85)

    # (B) ROC curves: best R_LF vs E vs H_spec
    ax = axes[1]
    fpr_rlf, tpr_rlf, _ = roc_curve(y_v, all_rlf_best[valid_best])
    fpr_e, tpr_e, _ = roc_curve(y_v, -all_E_best[valid_best])
    # Load H_spec for ROC
    ref_valid = ~np.isnan(ref_H)
    fpr_h, tpr_h, _ = roc_curve(ref_y[ref_valid], -ref_H[ref_valid])

    ax.plot(fpr_e, tpr_e, 'gray', ls='--', lw=1.5, label=f'-E[n] (AUC={auc_E_final:.4f})')
    ax.plot(fpr_h, tpr_h, 'green', ls=':', lw=1.5, label=f'-H_spec (AUC={auc_H:.4f})')
    ax.plot(fpr_rlf, tpr_rlf, 'blue', lw=2, label=f'R_LF (AUC={auc_rlf_final:.4f})')
    ax.plot([0, 1], [0, 1], 'k:', alpha=0.3)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'(B) ROC — σ={best_sigma}, fc={best_fc:.3f}')
    ax.legend(fontsize=8, loc='lower right')
    ax.set_aspect('equal')

    # (C) Combo AUC sweep
    ax = axes[2]
    ax.plot(alphas, combo_aucs, 'b-', lw=2)
    ax.axvline(best_alpha, color='red', ls='--', lw=1, label=f'α*={best_alpha:.2f}')
    ax.axhline(auc_E_final, color='gray', ls='--', lw=1, label=f'-E only={auc_E_final:.4f}')
    ax.axhline(auc_rlf_final, color='blue', ls=':', lw=1, label=f'R_LF only={auc_rlf_final:.4f}')
    ax.set_xlabel('α (weight on -E[n])')
    ax.set_ylabel('ROC AUC')
    ax.set_title(f'(C) Combo AUC — best={best_combo_auc:.4f}')
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig_path = os.path.join(FIG_DIR, 'lowfreq_ratio.png')
    fig.savefig(fig_path, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(f"\nSaved: {fig_path}")

    # Final summary
    print(f"\n{'='*65}")
    print("FINAL SUMMARY")
    print(f"{'='*65}")
    print(f"Best R_LF:  sigma={best_sigma}, f_cutoff={best_fc:.4f}, AUC={auc_rlf_final:.4f}")
    print(f"Baseline:   -E[n] AUC={auc_E_final:.4f}, -H_spec AUC={auc_H:.4f}")
    print(f"DeLong:     z={z_val:.2f}, p={p_val:.2e}")
    print(f"Combo:      α*={best_alpha:.2f}, AUC={best_combo_auc:.4f} (ΔAUC vs E: {best_combo_auc-auc_E_final:+.4f})")

    if auc_rlf_final > auc_E:
        print(">>> R_LF ALONE outperforms E[n] <<<")
    elif best_combo_auc > auc_E_final + 0.005:
        print(">>> R_LF provides complementary value in combo <<<")
    else:
        print(">>> R_LF does not significantly improve over E[n] <<<")


if __name__ == '__main__':
    main()
