#!/usr/bin/env python3
"""
figure6.py — Figure 6: Low-frequency energy ratio R_LF analysis
Three panels: (A) AUC vs f_cutoff, (B) ROC curves, (C) Combo AUC sweep
From 21_lowfreq_ratio.py logic. AUC sweep from CSV, ROC from raw data.
"""
import numpy as np
import pandas as pd
from scipy.signal import stft as scipy_stft
from sklearn.metrics import roc_auc_score, roc_curve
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

def compute_stft(V_re, sigma):
    nperseg = int(round(6 * sigma))
    if nperseg % 2 == 0: nperseg += 1
    if nperseg > len(V_re):
        nperseg = len(V_re) if len(V_re) % 2 == 1 else len(V_re) - 1
    noverlap = nperseg - 1
    freqs, times, Zxx = scipy_stft(V_re, fs=1.0, window=('gaussian', sigma),
                                    nperseg=nperseg, noverlap=noverlap, boundary=None, padded=False)
    return freqs, times, np.abs(Zxx) ** 2

def compute_lowfreq_ratio(Sxx, freqs, f_cutoff):
    K, T = Sxx.shape; low_mask = freqs <= f_cutoff + 1e-12
    R_LF = np.full(T, np.nan)
    for t in range(T):
        total = Sxx[:, t].sum()
        if total > 0: R_LF[t] = Sxx[low_mask, t].sum() / total
    return R_LF

def align_to_signal(times, values, L):
    aligned = np.full(L, np.nan); ti = np.round(times).astype(int)
    for i, t in enumerate(ti):
        if 0 <= t < L: aligned[t] = values[i]
    valid = ~np.isnan(aligned)
    if valid.sum() == 0: return aligned
    vi = np.where(valid)[0]
    for i in range(L):
        if np.isnan(aligned[i]):
            aligned[i] = aligned[vi[np.argmin(np.abs(vi - i))]]
    return aligned

def main():
    df = pd.read_csv(os.path.join(DATA, 'lowfreq_ratio_results.csv'))
    ref = np.load(os.path.join(DATA, 'hspec_sigma1.5.npz'), allow_pickle=True)
    ref_E = ref['E_all']; ref_H = ref['hspec_all']; ref_labels = ref['labels_all']
    ref_y = (ref_labels == 'H').astype(int)
    valid_ref = ~np.isnan(ref_H) & ~np.isnan(ref_E)
    auc_E = roc_auc_score(ref_y[valid_ref], -ref_E[valid_ref])
    auc_H = roc_auc_score(ref_y[valid_ref], -ref_H[valid_ref])

    # Best config
    best = df.loc[df['auc_rlf'].idxmax()]
    best_sigma = best['sigma']; best_fc = best['f_cutoff']

    # ── Terminal output ──
    print("=" * 65)
    print("LOW-FREQUENCY ENERGY RATIO R_LF")
    print("=" * 65)
    print(f"\nBaseline AUCs (from hspec_sigma1.5.npz):")
    print(f"  E[n] (negated):    {auc_E:.4f}")
    print(f"  H_spec (negated):  {auc_H:.4f}")
    # Per-sigma summary
    for sig in sorted(df['sigma'].unique()):
        sub = df[df['sigma'] == sig]
        best_sub = sub.loc[sub['auc_rlf'].idxmax()]
        print(f"\n--- sigma = {sig} ---")
        print(f"  Best f_cutoff={best_sub['f_cutoff']:.4f}, AUC={best_sub['auc_rlf']:.4f}")
    print(f"\n{'='*65}")
    print("BEST R_LF CONFIGURATION:")
    print(f"  sigma={best_sigma}, f_cutoff={best_fc:.4f}")
    print(f"  AUC(R_LF)  = {best['auc_rlf']:.4f}")
    delta_E_b = best['auc_rlf'] - auc_E; delta_H_b = best['auc_rlf'] - auc_H
    print(f"  ΔAUC vs E[n]:  {delta_E_b:+.4f}")
    print(f"  ΔAUC vs H_spec: {delta_H_b:+.4f}")

    # Recompute best R_LF for ROC curves
    index = pd.read_csv(os.path.join(DATA, 'dataset_index.csv'))
    chains = list(zip(index['pdb_id'], index['chain_id']))
    nperseg_b = int(round(6 * best_sigma))
    if nperseg_b % 2 == 0: nperseg_b += 1

    all_rlf, all_E_b, all_labels_b = [], [], []
    for pdb, ch in chains:
        tag = f"{pdb}_{ch}"
        gp = os.path.join(DATA, 'geometry', f'{tag}.npz')
        dp = os.path.join(DATA, 'dssp', f'{tag}.npy')
        if not os.path.exists(gp) or not os.path.exists(dp): continue
        geo = np.load(gp); V_re = geo['V_re']; E = geo['E']
        dssp = np.load(dp, allow_pickle=True)
        L_vr = len(V_re)
        if L_vr < nperseg_b: continue
        dssp_al = dssp[2:2+L_vr]
        if len(dssp_al) != L_vr: dssp_al = dssp[2:2+L_vr] if len(dssp) > 2+L_vr else dssp[:L_vr]
        freqs, times, Sxx = compute_stft(V_re, best_sigma)
        rlf = compute_lowfreq_ratio(Sxx, freqs, best_fc)
        all_rlf.append(align_to_signal(times, rlf, L_vr))
        all_E_b.append(E); all_labels_b.append(dssp_al)

    all_rlf = np.concatenate(all_rlf); all_E_b = np.concatenate(all_E_b)
    all_labels_b = np.concatenate(all_labels_b)
    y_b = (all_labels_b == 'H').astype(int); vb = ~np.isnan(all_rlf)

    # Combo sweep
    rlf_z = (all_rlf[vb] - np.nanmean(all_rlf[vb])) / (np.nanstd(all_rlf[vb]) + 1e-15)
    e_z = (-all_E_b[vb] - np.mean(-all_E_b[vb])) / (np.std(-all_E_b[vb]) + 1e-15)
    y_v = y_b[vb]
    alphas = np.arange(0, 1.01, 0.01)
    combo_aucs = np.array([roc_auc_score(y_v, a*e_z + (1-a)*rlf_z) for a in alphas])
    best_alpha = alphas[np.argmax(combo_aucs)]

    auc_rlf_f = roc_auc_score(y_v, all_rlf[vb])
    auc_E_f = roc_auc_score(y_v, -all_E_b[vb])

    print(f"\n  Combo S = alpha*(-E_z) + (1-alpha)*R_LF_z:")
    print(f"  Best alpha={best_alpha:.2f}, AUC={combo_aucs.max():.4f}")
    print(f"  vs E-only AUC={auc_E_f:.4f}, ΔAUC={combo_aucs.max() - auc_E_f:+.4f}")
    print(f"\n{'='*65}")
    print("FINAL SUMMARY")
    print(f"{'='*65}")
    print(f"Best R_LF:  sigma={best_sigma}, f_cutoff={best_fc:.4f}, AUC={auc_rlf_f:.4f}")
    print(f"Baseline:   -E[n] AUC={auc_E_f:.4f}, -H_spec AUC={auc_H:.4f}")
    print(f"Combo:      alpha*={best_alpha:.2f}, AUC={combo_aucs.max():.4f} (ΔAUC vs E: {combo_aucs.max()-auc_E_f:+.4f})")
    if auc_rlf_f > auc_E_f + 0.005:
        print(">>> R_LF ALONE outperforms E[n] <<<")
    elif combo_aucs.max() > auc_E_f + 0.005:
        print(">>> R_LF provides complementary value in combo <<<")
    else:
        print(">>> R_LF does not significantly improve over E[n] <<<")

    # ── Plot ──
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # (a) AUC vs f_cutoff
    ax = axes[0]
    for sig in df['sigma'].unique():
        sub = df[df['sigma'] == sig]
        ax.plot(sub['f_cutoff'], sub['auc_rlf'], 'o-', ms=3, label=f'σ={sig}')
    ax.axhline(auc_E, color='gray', ls='--', lw=1.5, label=f'$E[n]$ AUC={auc_E:.4f}')
    ax.axhline(auc_H, color='green', ls=':', lw=1.5, label=f'$H_{{spec}}$ AUC={auc_H:.4f}')
    ax.set_xlabel('Frequency cutoff (cycles/residue)'); ax.set_ylabel('ROC AUC')
    ax.set_title('(a)'); ax.legend(fontsize=5.5, loc='best')
    # y-axis: auto-fit to data range with small margin
    all_auc = df['auc_rlf'].values
    ax.set_ylim(max(0, min(all_auc) - 0.03), max(all_auc.max(), auc_E, auc_H) + 0.02)

    # (B) ROC curves
    ax = axes[1]
    fpr_r, tpr_r, _ = roc_curve(y_v, all_rlf[vb])
    fpr_e, tpr_e, _ = roc_curve(y_v, -all_E_b[vb])
    fpr_h, tpr_h, _ = roc_curve(ref_y[valid_ref], -ref_H[valid_ref])
    ax.plot(fpr_e, tpr_e, 'gray', ls='--', lw=1.5, label=f'$E[n]$ ({auc_E_f:.4f})')
    ax.plot(fpr_h, tpr_h, 'green', ls=':', lw=1.5, label=f'$H_{{spec}}$ ({auc_H:.4f})')
    ax.plot(fpr_r, tpr_r, 'blue', lw=2, label=f'$R_{{LF}}$ ({auc_rlf_f:.4f})')
    ax.plot([0,1],[0,1],'k:',alpha=0.3)
    ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
    ax.set_title(f'(b)')
    ax.legend(fontsize=8, loc='lower right'); ax.set_aspect('equal')

    # (C) Combo AUC
    ax = axes[2]
    ax.plot(alphas, combo_aucs, 'b-', lw=2)
    ax.axvline(best_alpha, color='red', ls='--', lw=1, label=f'α*={best_alpha:.2f}')
    ax.axhline(auc_E_f, color='gray', ls='--', lw=1, label=f'$E[n]$ only={auc_E_f:.4f}')
    ax.axhline(auc_rlf_f, color='blue', ls=':', lw=1, label=f'$R_{{LF}}$ only={auc_rlf_f:.4f}')
    ax.set_xlabel('α (weight on $E[n]$)'); ax.set_ylabel('ROC AUC')
    ax.set_title(f'(c)'); ax.legend(fontsize=7)

    fig.tight_layout()
    out = os.path.join(BASE, 'figures', 'figure6.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=600, bbox_inches='tight'); plt.close(fig)
    print(f'Saved: {out}')

if __name__ == '__main__':
    main()

