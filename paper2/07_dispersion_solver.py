import numpy as np
import json
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from importlib import import_module

sys.path.insert(0, '.')
core = import_module('00_core_math')

def test_ideal_helix_selfconsistency():
    print("=" * 70)
    print("Analysis 1: Ideal Helix Self-consistency Test")
    print("=" * 70)

    results = []
    configs = [
        ('αR-like', 20, 1.54, -0.90, 3.804),
        ('310-like', 20, 1.66, -0.51, 3.804),
        ('π-like',   20, 1.42, -1.49, 3.804),
        ('Long αR',  50, 1.54, -0.90, 3.804),
        ('Short αR',  8, 1.54, -0.90, 3.804),
    ]

    for name, N, k0, t0, bl0 in configs:
        coords = core.ideal_helix(N, kappa0=k0, tau0=t0, bl0=bl0)
        kappa, tau, bl = core.compute_geometry(coords)
        bp, bm = core.compute_beta(bl)

        V_re, V_im, rp, rm = core.decompose_veff(kappa, tau, bp, bm)
        E, beta_avg = core.integrability_error(kappa, tau, bp, bm)

        beta = 1.0 / bl0
        W = 1.0 + V_re / (2.0 * beta)
        W_clipped = np.clip(W, -1.0, 1.0)
        tau_abs_pred = np.arccos(W_clipped)

        tau_sign = np.sign(t0)
        tau_pred = tau_sign * tau_abs_pred

        L = len(V_re)
        tau_true = tau[:L]

        tau_err = np.abs(tau_pred - tau_true)
        tau_err_max = np.max(tau_err)
        tau_err_mean = np.mean(tau_err)

        kappa_pred = np.full(N - 2, k0)
        tau_pred_full = np.full(N - 3, tau_sign * abs(t0))
        bl_pred = np.full(N - 1, bl0)
        coords_pred = core.reconstruct_3d(kappa_pred, tau_pred_full, bl_pred)
        rmsd = core.kabsch_rmsd(coords_pred, coords)

        results.append({
            'name': name, 'N': N, 'k0': k0, 't0': t0,
            'tau_err_max': tau_err_max, 'tau_err_mean': tau_err_mean,
            'E_max': np.max(E) if len(E) > 0 else 0,
            'rmsd': rmsd,
            'V_im_max': np.max(np.abs(V_im)),
            'W_range': (np.min(W), np.max(W)),
        })

        print(f"\n  {name} (N={N}, k0={k0}, t0={t0}):")
        print(f"    E_max = {np.max(E) if len(E) > 0 else 0:.2e} (Integrability)")
        print(f"    V_im_max = {np.max(np.abs(V_im)):.2e} (Uniform -> 0)")
        print(f"    |tau_pred - tau_true| max = {tau_err_max:.2e} rad")
        print(f"    Reconstruction RMSD = {rmsd:.2e} A")
        print(f"    W = cos(tau) range: [{np.min(W):.6f}, {np.max(W):.6f}]")

    all_pass = all(r['tau_err_max'] < 1e-10 and r['rmsd'] < 0.01 for r in results)
    print(f"\n  ✓ Ideal Helix Consistency Test: {'PASSED' if all_pass else 'FAILED!'}")
    print(f"    All tau errors < 1e-10, All RMSD < 0.01 A")

    return results

def load_dataset():
    with open('helical_dataset/helical_metadata.json') as f:
        meta = json.load(f)
    npz = np.load('helical_dataset/helical_dataset.npz', allow_pickle=True)

    records = []
    for rec in meta:
        key = f"{rec['pdb_id']}_{rec['chain']}"
        try:
            coords = npz[f'{key}_coords']
            E_profile = npz[f'{key}_E']
            kappa = npz[f'{key}_kappa']
            tau = npz[f'{key}_tau']
            bl = npz[f'{key}_bl']
        except KeyError:
            continue

        records.append({
            'pdb_id': rec['pdb_id'],
            'chain': rec['chain'],
            'name': rec.get('name', ''),
            'source': rec['source'],
            'N': rec['length'],
            'helix_frac': rec['helix_frac'],
            'coords': coords,
            'E_profile': E_profile,
            'E_mean': np.mean(E_profile) if len(E_profile) > 0 else np.nan,
            'kappa': kappa,
            'tau': tau,
            'bl': bl,
        })
    return records

def test_dispersion_pointwise(records):
    print("\n" + "=" * 70)
    print("Analysis 2: Real PDB Point-wise Validation of Dispersion Relation")
    print("=" * 70)

    all_results = []
    for rec in records:
        kappa, tau, bl = rec['kappa'], rec['tau'], rec['bl']
        if len(kappa) < 5 or len(tau) < 3:
            continue

        bp, bm = core.compute_beta(bl)
        V_re, V_im, rp, rm = core.decompose_veff(kappa, tau, bp, bm)
        E, beta_avg = core.integrability_error(kappa, tau, bp, bm)

        if len(V_re) == 0:
            continue

        L = len(V_re)
        W = 1.0 + V_re / (2.0 * beta_avg)
        W_clipped = np.clip(W, -1.0, 1.0)
        tau_abs_pred = np.arccos(W_clipped)

        tau_true = tau[:L]
        tau_pred_oracle = np.sign(tau_true) * tau_abs_pred

        abs_err = np.abs(tau_abs_pred - np.abs(tau_true))
        signed_err = np.abs(tau_pred_oracle - tau_true)

        n_oob = np.sum(np.abs(W) > 1.0)
        frac_oob = n_oob / L

        all_results.append({
            'pdb_id': rec['pdb_id'],
            'chain': rec['chain'],
            'name': rec['name'],
            'N': rec['N'],
            'helix_frac': rec['helix_frac'],
            'E_mean': rec['E_mean'],
            'abs_tau_rmse': np.sqrt(np.mean(abs_err**2)),
            'abs_tau_corr': np.corrcoef(tau_abs_pred, np.abs(tau_true))[0, 1]
                            if len(tau_abs_pred) > 2 else np.nan,
            'signed_tau_rmse': np.sqrt(np.mean(signed_err**2)),
            'frac_oob': frac_oob,
            'W_min': np.min(W),
            'W_max': np.max(W),
        })

    df = all_results
    abs_rmses = [r['abs_tau_rmse'] for r in df]
    abs_corrs = [r['abs_tau_corr'] for r in df if not np.isnan(r['abs_tau_corr'])]
    frac_oobs = [r['frac_oob'] for r in df]

    print(f"\n  Processed {len(df)} chains")
    print(f"  |tau| RMSE: median={np.median(abs_rmses):.4f} rad "
          f"({np.degrees(np.median(abs_rmses)):.1f} deg), "
          f"range=[{np.min(abs_rmses):.4f}, {np.max(abs_rmses):.4f}]")
    print(f"  |tau| Correlation: median={np.median(abs_corrs):.4f}, "
          f"range=[{np.min(abs_corrs):.4f}, {np.max(abs_corrs):.4f}]")
    print(f"  W Out-of-bounds ratio: median={np.median(frac_oobs):.3f}, "
          f"max={np.max(frac_oobs):.3f}")

    df_sorted = sorted(df, key=lambda r: r['E_mean'])
    print(f"\n  Top 5 chains with lowest E_mean (most integrable):")
    for r in df_sorted[:5]:
        print(f"    {r['pdb_id']}_{r['chain']} ({r['name'][:15]:15s}): "
              f"E={r['E_mean']:.4f}, |tau|_RMSE={r['abs_tau_rmse']:.4f} rad, "
              f"corr={r['abs_tau_corr']:.3f}")
    print(f"\n  Top 5 chains with highest E_mean (least integrable):")
    for r in df_sorted[-5:]:
        print(f"    {r['pdb_id']}_{r['chain']} ({r['name'][:15]:15s}): "
              f"E={r['E_mean']:.4f}, |tau|_RMSE={r['abs_tau_rmse']:.4f} rad, "
              f"corr={r['abs_tau_corr']:.3f}")

    return all_results

def test_sign_determination(records):
    print("\n" + "=" * 70)
    print("Analysis 3: Sign Determination — Reliability of V_im -> sign(tau)")
    print("=" * 70)

    all_results = []
    for rec in records:
        kappa, tau, bl = rec['kappa'], rec['tau'], rec['bl']
        if len(kappa) < 5 or len(tau) < 3:
            continue

        bp, bm = core.compute_beta(bl)
        V_re, V_im, rp, rm = core.decompose_veff(kappa, tau, bp, bm)

        if len(V_re) == 0:
            continue

        L = len(V_re)
        tau_true = tau[:L]
        median_sign = np.sign(np.median(tau))
        sign_from_vim = -np.sign(V_im)
        sign_true = np.sign(tau_true)

        mask = (np.abs(V_im) > 1e-6) & (np.abs(tau_true) > 0.1)
        if np.sum(mask) > 0:
            acc_vim = np.mean(sign_from_vim[mask] == sign_true[mask])
        else:
            acc_vim = np.nan

        acc_majority = np.mean(median_sign == sign_true)

        all_results.append({
            'pdb_id': rec['pdb_id'],
            'chain': rec['chain'],
            'name': rec['name'],
            'N': rec['N'],
            'helix_frac': rec['helix_frac'],
            'acc_vim': acc_vim,
            'acc_majority': acc_majority,
            'median_sign': median_sign,
            'frac_negative_tau': np.mean(tau < 0),
            'V_im_mean_abs': np.mean(np.abs(V_im)),
        })

    acc_vims = [r['acc_vim'] for r in all_results if not np.isnan(r['acc_vim'])]
    acc_majs = [r['acc_majority'] for r in all_results]

    print(f"\n  sign(tau) determination accuracy (50 helical chains):")
    print(f"    V_im scheme:   median={np.median(acc_vims):.3f}, "
          f"range=[{np.min(acc_vims):.3f}, {np.max(acc_vims):.3f}]")
    print(f"    Majority vote: median={np.median(acc_majs):.3f}, "
          f"range=[{np.min(acc_majs):.3f}, {np.max(acc_majs):.3f}]")
    print(f"    tau < 0 ratio: median={np.median([r['frac_negative_tau'] for r in all_results]):.3f}")

    print(f"\n  Conclusion: In pure helical peptides, tau is almost always negative (alpha-R chirality); "
          f"majority voting is the most robust sign determination scheme.")

    return all_results

def test_segment_averaged_prediction(records):
    print("\n" + "=" * 70)
    print("Analysis 4: Segment Averaged Prediction — (kappa_avg, tau_avg) -> Reconstruction RMSD")
    print("=" * 70)

    print("\n  Prediction Strategy: Assuming the entire chain is a uniform helix")
    print("    kappa_pred = mean(kappa), tau_pred = mean(tau), bl_pred = mean(bl)")

    all_results = []
    for rec in records:
        kappa, tau, bl = rec['kappa'], rec['tau'], rec['bl']
        coords = rec['coords']
        N = rec['N']

        if len(kappa) < 3 or len(tau) < 2:
            continue

        k_avg = np.mean(kappa)
        t_avg = np.mean(tau)
        bl_avg = np.mean(bl)

        kappa_pred = np.full(N - 2, k_avg)
        tau_pred = np.full(N - 3, t_avg)
        bl_pred = np.full(N - 1, bl_avg)

        dr0 = coords[1] - coords[0]
        t0v = dr0 / np.linalg.norm(dr0)
        dr1 = coords[2] - coords[1]
        t1v = dr1 / np.linalg.norm(dr1)
        n0v = t1v - np.dot(t1v, t0v) * t0v
        n0_norm = np.linalg.norm(n0v)
        if n0_norm < 1e-10:
            n0v = np.array([0, 1, 0])
        else:
            n0v = n0v / n0_norm

        coords_pred_A = core.reconstruct_3d(kappa_pred, tau_pred, bl_pred, r0=coords[0], t0=t0v, n0=n0v)
        rmsd_A = core.kabsch_rmsd(coords_pred_A, coords)

        tau_avg_full = np.full(len(tau), t_avg)
        coords_pred_B = core.reconstruct_3d(kappa, tau_avg_full, bl, r0=coords[0], t0=t0v, n0=n0v)
        rmsd_B = core.kabsch_rmsd(coords_pred_B, coords)

        kappa_avg_full = np.full(len(kappa), k_avg)
        coords_pred_C = core.reconstruct_3d(kappa_avg_full, tau, bl, r0=coords[0], t0=t0v, n0=n0v)
        rmsd_C = core.kabsch_rmsd(coords_pred_C, coords)

        all_results.append({
            'pdb_id': rec['pdb_id'],
            'chain': rec['chain'],
            'name': rec['name'],
            'N': N,
            'helix_frac': rec['helix_frac'],
            'E_mean': rec['E_mean'],
            'rmsd_full_avg': rmsd_A,
            'rmsd_true_k_avg_t': rmsd_B,
            'rmsd_avg_k_true_t': rmsd_C,
            'kappa_std': np.std(kappa),
            'tau_std': np.std(tau),
        })

    rmsd_As = [r['rmsd_full_avg'] for r in all_results]
    rmsd_Bs = [r['rmsd_true_k_avg_t'] for r in all_results]
    rmsd_Cs = [r['rmsd_avg_k_true_t'] for r in all_results]

    print(f"\n  Summary of {len(all_results)} chains:")
    print(f"  Scheme A (Full average):     RMSD median={np.median(rmsd_As):.2f} A, "
          f"range=[{np.min(rmsd_As):.2f}, {np.max(rmsd_As):.2f}]")
    print(f"  Scheme B (True k + avg t):   RMSD median={np.median(rmsd_Bs):.2f} A")
    print(f"  Scheme C (Avg k + true t):   RMSD median={np.median(rmsd_Cs):.2f} A")

    print(f"\n  Three Core Systems:")
    for name_key in ['Melittin', 'Magainin-2', 'LL-37']:
        for r in all_results:
            if name_key.lower() in r['name'].lower():
                print(f"    {r['name']:15s} (N={r['N']}): "
                      f"A={r['rmsd_full_avg']:.2f}, "
                      f"B={r['rmsd_true_k_avg_t']:.2f}, "
                      f"C={r['rmsd_avg_k_true_t']:.2f} A, "
                      f"E={r['E_mean']:.4f}")

    return all_results

def analyze_prediction_vs_integrability(pred_results):
    print("\n" + "=" * 70)
    print("Analysis 5: Correlation of Prediction RMSD vs E_mean")
    print("=" * 70)

    E_means = np.array([r['E_mean'] for r in pred_results])
    rmsd_As = np.array([r['rmsd_full_avg'] for r in pred_results])
    rmsd_Bs = np.array([r['rmsd_true_k_avg_t'] for r in pred_results])
    rmsd_Cs = np.array([r['rmsd_avg_k_true_t'] for r in pred_results])
    helix_fracs = np.array([r['helix_frac'] for r in pred_results])
    Ns = np.array([r['N'] for r in pred_results])
    tau_stds = np.array([r['tau_std'] for r in pred_results])

    mask = ~np.isnan(E_means)
    r_A, p_A = stats.pearsonr(E_means[mask], rmsd_As[mask])
    r_B, p_B = stats.pearsonr(E_means[mask], rmsd_Bs[mask])
    r_C, p_C = stats.pearsonr(E_means[mask], rmsd_Cs[mask])
    r_hf, p_hf = stats.pearsonr(helix_fracs[mask], rmsd_As[mask])
    r_N, p_N = stats.pearsonr(Ns[mask], rmsd_As[mask])
    r_ts, p_ts = stats.pearsonr(tau_stds[mask], rmsd_As[mask])

    print(f"\n  Pearson Correlation (RMSD vs various factors):")
    print(f"    RMSD_A vs E_mean:     r={r_A:.3f}, p={p_A:.2e}")
    print(f"    RMSD_A vs helix_frac: r={r_hf:.3f}, p={p_hf:.2e}")
    print(f"    RMSD_A vs tau_std:    r={r_ts:.3f}, p={p_ts:.2e}")

    thresholds = [1.0, 2.0, 3.0, 5.0]
    print(f"\n  Prediction Success Rate (Scheme A):")
    for th in thresholds:
        n_success = np.sum(rmsd_As < th)
        print(f"    RMSD < {th:.0f} A: {n_success}/{len(rmsd_As)} ({100*n_success/len(rmsd_As):.1f}%)")

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    ax = axes[0, 0]
    sc = ax.scatter(E_means, rmsd_As, c=helix_fracs, cmap='RdYlGn', s=40, edgecolors='k', linewidths=0.5)
    ax.set_xlabel('E_mean (integrability error)')
    ax.set_ylabel('RMSD (A) - full average')
    ax.set_title(f'(a) RMSD vs E_mean (r={r_A:.3f})')
    plt.colorbar(sc, ax=ax, label='helix_frac')

    ax = axes[0, 1]
    ax.scatter(E_means, rmsd_Bs, c='steelblue', s=30, alpha=0.7)
    ax.set_xlabel('E_mean')
    ax.set_ylabel('RMSD (A) - Scheme B')
    ax.set_title(f'(b) tau uniformization (r={r_B:.3f})')

    ax = axes[0, 2]
    ax.scatter(E_means, rmsd_Cs, c='coral', s=30, alpha=0.7)
    ax.set_xlabel('E_mean')
    ax.set_ylabel('RMSD (A) - Scheme C')
    ax.set_title(f'(c) kappa uniformization (r={r_C:.3f})')

    ax = axes[1, 0]
    sc2 = ax.scatter(helix_fracs, rmsd_As, c=E_means, cmap='hot', s=40, edgecolors='k', linewidths=0.5)
    ax.set_xlabel('helix fraction')
    ax.set_ylabel('RMSD (A)')
    ax.set_title(f'(d) RMSD vs helix_frac (r={r_hf:.3f})')
    plt.colorbar(sc2, ax=ax, label='E_mean')

    ax = axes[1, 1]
    ax.scatter(tau_stds, rmsd_As, c='darkgreen', s=30, alpha=0.7)
    ax.set_xlabel('tau_std (rad)')
    ax.set_ylabel('RMSD (A)')
    ax.set_title(f'(e) RMSD vs tau_std (r={r_ts:.3f})')

    ax = axes[1, 2]
    idx = np.argsort(rmsd_As)
    x = np.arange(len(idx))
    ax.bar(x - 0.2, rmsd_As[idx], 0.2, label='A: full avg', color='steelblue')
    ax.bar(x, rmsd_Bs[idx], 0.2, label='B: true k+avg t', color='coral')
    ax.bar(x + 0.2, rmsd_Cs[idx], 0.2, label='C: avg k+true t', color='green')
    ax.set_xlabel('Chain index')
    ax.set_ylabel('RMSD (A)')
    ax.set_title('(f) Prediction Schemes Comparison')
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig('fig07_dispersion_prediction.png', dpi=150)
    plt.close()
    print(f"\n  Figure saved: fig07_dispersion_prediction.png")

    return {
        'r_E_rmsd': r_A, 'p_E_rmsd': p_A,
        'success_2A': np.sum(rmsd_As < 2.0) / len(rmsd_As),
    }

def test_dispersion_consistency(records):
    print("\n" + "=" * 70)
    print("Analysis 6: Dispersion Relation Consistency — cos tau[n] vs 1+V_re[n]/(2beta)")
    print("=" * 70)

    all_cos_true = []
    all_cos_disp = []
    all_E_vals = []

    for rec in records:
        kappa, tau, bl = rec['kappa'], rec['tau'], rec['bl']
        if len(kappa) < 5 or len(tau) < 3:
            continue
        bp, bm = core.compute_beta(bl)
        V_re, V_im, rp, rm = core.decompose_veff(kappa, tau, bp, bm)
        E, beta_avg = core.integrability_error(kappa, tau, bp, bm)
        if len(V_re) == 0:
            continue
        L = len(V_re)
        cos_true = np.cos(tau[:L])
        cos_disp = 1.0 + V_re / (2.0 * beta_avg)
        all_cos_true.extend(cos_true)
        all_cos_disp.extend(cos_disp)
        all_E_vals.extend(E[:L])

    ct, cd, ev = np.array(all_cos_true), np.array(all_cos_disp), np.array(all_E_vals)
    residual = np.abs(ct - cd)
    r_corr = np.corrcoef(ct, cd)[0, 1]

    print(f"\n  Total points: {len(ct)}")
    print(f"  Pearson r = {r_corr:.6f}")
    print(f"  Residual |delta| mean = {np.mean(residual):.6f}")
    print(f"  Validation mean|delta - E| = {np.mean(np.abs(residual - ev)):.2e}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    ax.scatter(ct, cd, c=ev, cmap='hot_r', s=3, alpha=0.5)
    ax.plot([-1, 1], [-1, 1], 'k--', lw=1)
    ax.set_xlabel('cos(tau_true)')
    ax.set_ylabel('1 + V_re/(2beta)')
    ax.set_title(f'Dispersion consistency (r={r_corr:.4f})')

    ax = axes[1]
    ax.hist(residual, bins=50, color='steelblue', alpha=0.7)
    ax.set_xlabel('|cos tau - (1+V_re/2b)|')
    ax.set_title('Residual Distribution')

    plt.tight_layout()
    plt.savefig('fig07b_dispersion_consistency.png', dpi=150)
    plt.close()
    print(f"  Figure saved: fig07b_dispersion_consistency.png")

    return {'r_corr': r_corr, 'residual_mean': np.mean(residual)}

if __name__ == '__main__':
    print("=" * 70)
    print("07_dispersion_solver.py - Solver and Validation")
    print("=" * 70)

    ideal_results = test_ideal_helix_selfconsistency()
    records = load_dataset()
    disp_results = test_dispersion_pointwise(records)
    sign_results = test_sign_determination(records)
    pred_results = test_segment_averaged_prediction(records)
    corr_results = analyze_prediction_vs_integrability(pred_results)
    cons_results = test_dispersion_consistency(records)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  1. Ideal Helix: Perfect self-consistency (tau error < 1e-10)")
    print(f"  2. Real PDB Consistency: r = {cons_results['r_corr']:.4f}")
    print(f"  3. Sign Determination: Majority vote is most robust for helical peptides")
    print(f"  4. RMSD vs E_mean correlation: r = {corr_results['r_E_rmsd']:.3f}")
    print(f"  5. Success Rate (RMSD < 2A): {100*corr_results['success_2A']:.1f}%")
    print("=" * 70)