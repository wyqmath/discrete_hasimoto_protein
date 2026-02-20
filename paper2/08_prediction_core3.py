import numpy as np
import json
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, '.')
from importlib import import_module
core = import_module('00_core_math')

def load_core3():
    with open('helical_dataset/helical_metadata.json') as f:
        meta = json.load(f)
    npz = np.load('helical_dataset/helical_dataset.npz', allow_pickle=True)

    core3 = {}
    targets = {'2MLT': 'Melittin', '2MAG': 'Magainin-2', '2K6O': 'LL-37'}

    for rec in meta:
        if rec['pdb_id'] in targets:
            key = f"{rec['pdb_id']}_{rec['chain']}"
            coords = npz[f'{key}_coords']
            kappa = npz[f'{key}_kappa']
            tau = npz[f'{key}_tau']
            bl = npz[f'{key}_bl']
            E = npz[f'{key}_E']

            core3[targets[rec['pdb_id']]] = {
                'pdb_id': rec['pdb_id'],
                'name': targets[rec['pdb_id']],
                'N': rec['length'],
                'helix_frac': rec['helix_frac'],
                'coords': coords,
                'kappa': kappa,
                'tau': tau,
                'bl': bl,
                'E': E,
                'E_mean': np.mean(E) if len(E) > 0 else np.nan,
                'kappa_std': np.std(kappa),
                'tau_std': np.std(tau),
            }
    return core3

def get_initial_frame(coords):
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
    return t0v, n0v

def analysis_1_residue_profiles(core3):
    print("=" * 70)
    print("Analysis 1: Residue-by-residue kappa/tau/E profiles")
    print("=" * 70)

    results = {}
    for name in ['Magainin-2', 'Melittin', 'LL-37']:
        d = core3[name]
        kappa, tau, E = d['kappa'], d['tau'], d['E']
        N = d['N']

        k_mean, k_std = np.mean(kappa), np.std(kappa)
        t_mean, t_std = np.mean(tau), np.std(tau)

        E_thresh = 2 * d['E_mean']
        high_E_sites = np.where(E > E_thresh)[0]

        if len(tau) > 3:
            x = np.arange(len(tau))
            slope, intercept, r_val, p_val, _ = stats.linregress(x, tau)
            tau_drift = slope * len(tau)
        else:
            slope, tau_drift, r_val = 0, 0, 0

        results[name] = {
            'k_mean': k_mean, 'k_std': k_std,
            't_mean': t_mean, 't_std': t_std,
            'E_mean': d['E_mean'],
            'high_E_sites': high_E_sites,
            'n_high_E': len(high_E_sites),
            'tau_slope': slope,
            'tau_drift': tau_drift,
            'tau_drift_r': r_val,
        }

        print(f"\n  {name} (N={N}, PDB={d['pdb_id']}):")
        print(f"    kappa = {k_mean:.4f} +/- {k_std:.4f} (CV={k_std/k_mean:.1%})")
        print(f"    tau = {t_mean:.4f} +/- {t_std:.4f} (CV={t_std/abs(t_mean):.1%})")
        print(f"    E_mean = {d['E_mean']:.4f}, E_max = {np.max(E):.4f}")
        print(f"    High E sites (>{E_thresh:.3f}): {len(high_E_sites)} sites, "
              f"Positions = {high_E_sites.tolist()}")
        print(f"    Tau linear drift: slope={slope:.4f} rad/residue, "
              f"Total drift={tau_drift:.3f} rad, r={r_val:.3f}")

    return results

def analysis_2_baseline(core3):
    print("\n" + "=" * 70)
    print("Analysis 2: Global average prediction (Baseline)")
    print("=" * 70)

    results = {}
    for name in ['Magainin-2', 'Melittin', 'LL-37']:
        d = core3[name]
        kappa, tau, bl, coords = d['kappa'], d['tau'], d['bl'], d['coords']
        N = d['N']
        t0v, n0v = get_initial_frame(coords)

        k_avg, t_avg, bl_avg = np.mean(kappa), np.mean(tau), np.mean(bl)
        kappa_pred = np.full(N - 2, k_avg)
        tau_pred = np.full(N - 3, t_avg)
        bl_pred = np.full(N - 1, bl_avg)
        coords_A = core.reconstruct_3d(kappa_pred, tau_pred, bl_pred,
                                        r0=coords[0], t0=t0v, n0=n0v)
        rmsd_A = core.kabsch_rmsd(coords_A, coords)

        tau_avg_full = np.full(len(tau), t_avg)
        coords_B = core.reconstruct_3d(kappa, tau_avg_full, bl,
                                        r0=coords[0], t0=t0v, n0=n0v)
        rmsd_B = core.kabsch_rmsd(coords_B, coords)

        kappa_avg_full = np.full(len(kappa), k_avg)
        coords_C = core.reconstruct_3d(kappa_avg_full, tau, bl,
                                        r0=coords[0], t0=t0v, n0=n0v)
        rmsd_C = core.kabsch_rmsd(coords_C, coords)

        results[name] = {
            'rmsd_A': rmsd_A, 'rmsd_B': rmsd_B, 'rmsd_C': rmsd_C,
            'coords_A': coords_A,
        }

        print(f"\n  {name} (N={N}):")
        print(f"    Method A (Global average):     RMSD = {rmsd_A:.3f} A")
        print(f"    Method B (True kappa + avg tau): RMSD = {rmsd_B:.3f} A")
        print(f"    Method C (Avg kappa + true tau): RMSD = {rmsd_C:.3f} A")
        print(f"    Tau homogenization loss: {rmsd_A - rmsd_C:.3f} A (A-C)")
        print(f"    Kappa homogenization loss: {rmsd_A - rmsd_B:.3f} A (A-B)")

    return results

def analysis_3_sliding_window(core3):
    print("\n" + "=" * 70)
    print("Analysis 3: Sliding window prediction")
    print("=" * 70)

    results = {}
    window_sizes = [3, 5, 7, 9, 11]

    for name in ['Magainin-2', 'Melittin', 'LL-37']:
        d = core3[name]
        kappa, tau, bl, coords = d['kappa'], d['tau'], d['bl'], d['coords']
        N = d['N']
        t0v, n0v = get_initial_frame(coords)

        rmsds = {}
        for w in window_sizes:
            if w > len(kappa):
                continue

            kappa_sw = np.convolve(kappa, np.ones(w)/w, mode='same')
            hw = w // 2
            for i in range(hw):
                kappa_sw[i] = np.mean(kappa[:i+hw+1])
                kappa_sw[-(i+1)] = np.mean(kappa[-(i+hw+1):])

            if len(tau) >= w:
                tau_sw = np.convolve(tau, np.ones(w)/w, mode='same')
                for i in range(hw):
                    tau_sw[i] = np.mean(tau[:i+hw+1])
                    tau_sw[-(i+1)] = np.mean(tau[-(i+hw+1):])
            else:
                tau_sw = np.full(len(tau), np.mean(tau))

            coords_sw = core.reconstruct_3d(kappa_sw, tau_sw, bl,
                                             r0=coords[0], t0=t0v, n0=n0v)
            rmsd_sw = core.kabsch_rmsd(coords_sw, coords)
            rmsds[w] = rmsd_sw

        results[name] = rmsds

        print(f"\n  {name} (N={N}):")
        for w, rmsd in sorted(rmsds.items()):
            print(f"    Window w={w:2d}: RMSD = {rmsd:.3f} A")

    return results

def analysis_4_segmented(core3):
    print("\n" + "=" * 70)
    print("Analysis 4: Segmented prediction (Splitting at high E sites)")
    print("=" * 70)

    results = {}
    for name in ['Magainin-2', 'Melittin', 'LL-37']:
        d = core3[name]
        kappa, tau, bl, coords = d['kappa'], d['tau'], d['bl'], d['coords']
        E = d['E']
        N = d['N']

        thresholds = [0.1, 0.15, 0.2, 0.3]
        seg_results = {}

        for thresh in thresholds:
            cut_points = np.where(E > thresh)[0]

            if len(cut_points) == 0:
                seg_results[thresh] = {'n_segments': 1, 'rmsd': None, 'method': 'no_cut'}
                continue

            cut_ca = np.unique(cut_points + 2)
            cut_ca = cut_ca[(cut_ca > 2) & (cut_ca < N - 2)]

            if len(cut_ca) == 0:
                seg_results[thresh] = {'n_segments': 1, 'rmsd': None, 'method': 'no_valid_cut'}
                continue

            boundaries = [0] + cut_ca.tolist() + [N]
            segments = []
            for i in range(len(boundaries) - 1):
                start, end = boundaries[i], boundaries[i+1]
                if end - start >= 4:
                    segments.append((start, end))

            if len(segments) == 0:
                seg_results[thresh] = {'n_segments': 0, 'rmsd': None, 'method': 'too_short'}
                continue

            all_pred_coords = np.full_like(coords, np.nan)
            for start, end in segments:
                seg_coords = coords[start:end]
                seg_kappa, seg_tau, seg_bl = core.compute_geometry(seg_coords)

                if len(seg_kappa) < 2 or len(seg_tau) < 1:
                    all_pred_coords[start:end] = seg_coords
                    continue

                seg_N = end - start
                k_avg = np.mean(seg_kappa)
                t_avg = np.mean(seg_tau)
                bl_avg = np.mean(seg_bl)

                kp = np.full(seg_N - 2, k_avg)
                tp = np.full(seg_N - 3, t_avg)
                blp = np.full(seg_N - 1, bl_avg)

                t0v, n0v = get_initial_frame(seg_coords)
                seg_pred = core.reconstruct_3d(kp, tp, blp,
                                                r0=seg_coords[0], t0=t0v, n0=n0v)
                all_pred_coords[start:end] = seg_pred

            valid = ~np.isnan(all_pred_coords[:, 0])
            if np.sum(valid) >= 4:
                rmsd_seg = core.kabsch_rmsd(all_pred_coords[valid], coords[valid])
            else:
                rmsd_seg = np.nan

            seg_results[thresh] = {
                'n_segments': len(segments),
                'rmsd': rmsd_seg,
                'boundaries': boundaries,
                'seg_lengths': [e-s for s, e in segments],
            }

        results[name] = seg_results

        print(f"\n  {name} (N={N}, E_mean={d['E_mean']:.4f}):")
        for thresh in thresholds:
            sr = seg_results[thresh]
            if sr['rmsd'] is not None:
                print(f"    Threshold E>{thresh:.2f}: {sr['n_segments']} segments, "
                      f"RMSD = {sr['rmsd']:.3f} A")
            else:
                print(f"    Threshold E>{thresh:.2f}: {sr.get('method', 'N/A')}")

    return results

def analysis_5_melittin_paradox(core3):
    print("\n" + "=" * 70)
    print("Analysis 5: Melittin paradox - Low E but High RMSD")
    print("=" * 70)

    mel = core3['Melittin']
    mag = core3['Magainin-2']
    kappa_m, tau_m = mel['kappa'], mel['tau']
    kappa_g, tau_g = mag['kappa'], mag['tau']

    print("\n  1. Tau spatial distribution comparison:")
    print(f"    Magainin-2: tau_mean={np.mean(tau_g):.4f}, tau_std={np.std(tau_g):.4f}, "
          f"tau_range=[{np.min(tau_g):.3f}, {np.max(tau_g):.3f}]")
    print(f"    Melittin:   tau_mean={np.mean(tau_m):.4f}, tau_std={np.std(tau_m):.4f}, "
          f"tau_range=[{np.min(tau_m):.3f}, {np.max(tau_m):.3f}]")

    def autocorr(x, lag=1):
        n = len(x)
        if n < lag + 2:
            return 0
        return np.corrcoef(x[:-lag], x[lag:])[0, 1]

    ac_m = autocorr(tau_m)
    ac_g = autocorr(tau_g)
    print(f"\n  2. Tau autocorrelation (lag=1):")
    print(f"    Magainin-2: {ac_g:.3f}")
    print(f"    Melittin:   {ac_m:.3f}")

    mid_m = len(tau_m) // 2
    mid_g = len(tau_g) // 2
    print(f"\n  3. Tau front/back half comparison:")
    print(f"    Magainin-2: Front={np.mean(tau_g[:mid_g]):.4f}, "
          f"Back={np.mean(tau_g[mid_g:]):.4f}, Delta={np.mean(tau_g[mid_g:])-np.mean(tau_g[:mid_g]):.4f}")
    print(f"    Melittin:   Front={np.mean(tau_m[:mid_m]):.4f}, "
          f"Back={np.mean(tau_m[mid_m:]):.4f}, Delta={np.mean(tau_m[mid_m:])-np.mean(tau_m[:mid_m]):.4f}")

    coords_m = mel['coords']
    t0v, n0v = get_initial_frame(coords_m)
    k_avg = np.mean(kappa_m)
    t_avg = np.mean(tau_m)
    bl_avg = np.mean(mel['bl'])
    N = mel['N']

    kp = np.full(N - 2, k_avg)
    tp = np.full(N - 3, t_avg)
    blp = np.full(N - 1, bl_avg)
    coords_pred = core.reconstruct_3d(kp, tp, blp, r0=coords_m[0], t0=t0v, n0=n0v)

    c1 = coords_pred - coords_pred.mean(axis=0)
    c2 = coords_m - coords_m.mean(axis=0)
    H = c1.T @ c2
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1, 1, np.sign(d)])
    R = Vt.T @ D @ U.T
    c1_aligned = c1 @ R.T
    per_residue_dist = np.linalg.norm(c1_aligned - c2, axis=1)

    print(f"\n  4. Per-residue distance (After Kabsch alignment):")
    print(f"    mean = {np.mean(per_residue_dist):.3f} A")
    print(f"    max  = {np.max(per_residue_dist):.3f} A (Residue {np.argmax(per_residue_dist)})")
    print(f"    Front half mean = {np.mean(per_residue_dist[:N//2]):.3f} A")
    print(f"    Back half mean = {np.mean(per_residue_dist[N//2:]):.3f} A")

    cumulative_tau_err_m = np.cumsum(tau_m - t_avg)
    cumulative_tau_err_g = np.cumsum(tau_g - np.mean(tau_g))

    print(f"\n  5. Cumulative tau error effect:")
    print(f"    Magainin-2: max|Sum(tau-tau_avg)| = {np.max(np.abs(cumulative_tau_err_g)):.3f} rad")
    print(f"    Melittin:   max|Sum(tau-tau_avg)| = {np.max(np.abs(cumulative_tau_err_m)):.3f} rad")

    return {
        'per_residue_dist_mel': per_residue_dist,
        'cumul_tau_err_mel': cumulative_tau_err_m,
        'cumul_tau_err_mag': cumulative_tau_err_g,
    }

def analysis_6_ll37_diagnosis(core3):
    print("\n" + "=" * 70)
    print("Analysis 6: LL-37 Failure Diagnosis")
    print("=" * 70)

    ll = core3['LL-37']
    kappa, tau, E = ll['kappa'], ll['tau'], ll['E']
    N = ll['N']

    print(f"\n  1. Tau distribution analysis (N_tau={len(tau)}):")
    print(f"    mean={np.mean(tau):.4f}, std={np.std(tau):.4f}")
    print(f"    median={np.median(tau):.4f}")
    print(f"    range=[{np.min(tau):.3f}, {np.max(tau):.3f}]")

    sign_changes = np.sum(np.diff(np.sign(tau)) != 0)
    frac_negative = np.mean(tau < 0)
    print(f"    tau<0 fraction: {frac_negative:.1%}")
    print(f"    tau sign changes: {sign_changes}")

    tau_helix = np.median(tau[tau > 0]) if np.sum(tau > 0) > 2 else 0.85
    is_helical = np.abs(tau - tau_helix) < 0.5

    segments = []
    in_seg = False
    seg_start = 0
    for i in range(len(is_helical)):
        if is_helical[i] and not in_seg:
            seg_start = i
            in_seg = True
        elif not is_helical[i] and in_seg:
            segments.append((seg_start, i))
            in_seg = False
    if in_seg:
        segments.append((seg_start, len(is_helical)))

    print(f"\n  2. Helical segment identification (|tau - {tau_helix:.2f}| < 0.5):")
    print(f"    Helical residue ratio: {np.mean(is_helical):.1%}")
    print(f"    Continuous helical segments: {len(segments)}")
    for i, (s, e) in enumerate(segments):
        seg_tau = tau[s:e]
        print(f"    Seg {i}: Residue {s}-{e} (Length {e-s}), "
              f"tau_mean={np.mean(seg_tau):.3f}, tau_std={np.std(seg_tau):.3f}")

    print(f"\n  3. E[n] spatial distribution:")
    print(f"    E > 0.3 sites: {np.where(E > 0.3)[0].tolist()}")
    print(f"    E > 0.5 sites: {np.where(E > 0.5)[0].tolist()}")

    if segments:
        longest = max(segments, key=lambda x: x[1]-x[0])
        ls, le = longest
        ca_start = ls
        ca_end = min(le + 3, N)
        if ca_end - ca_start >= 6:
            seg_coords = ll['coords'][ca_start:ca_end]
            seg_k, seg_t, seg_bl = core.compute_geometry(seg_coords)
            seg_N = ca_end - ca_start

            k_avg = np.mean(seg_k)
            t_avg = np.mean(seg_t)
            bl_avg = np.mean(seg_bl)

            kp = np.full(seg_N - 2, k_avg)
            tp = np.full(seg_N - 3, t_avg)
            blp = np.full(seg_N - 1, bl_avg)
            t0v, n0v = get_initial_frame(seg_coords)
            seg_pred = core.reconstruct_3d(kp, tp, blp,
                                            r0=seg_coords[0], t0=t0v, n0=n0v)
            rmsd_seg = core.kabsch_rmsd(seg_pred, seg_coords)

            print(f"\n  4. Longest helical segment prediction (CA {ca_start}-{ca_end}, N={seg_N}):")
            print(f"    kappa_avg={k_avg:.4f}, tau_avg={t_avg:.4f}")
            print(f"    RMSD = {rmsd_seg:.3f} A (vs Full chain 4.92 A)")
        else:
            rmsd_seg = np.nan
            print(f"\n  4. Longest helical segment too short ({ca_end-ca_start} CA), cannot predict")
    else:
        rmsd_seg = np.nan

    return {
        'segments': segments,
        'is_helical': is_helical,
        'rmsd_longest_seg': rmsd_seg,
    }

def plot_core3(core3, profile_res, baseline_res, sw_res, mel_res):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    names = ['Magainin-2', 'Melittin', 'LL-37']
    colors = ['#2196F3', '#FF9800', '#F44336']

    for i, name in enumerate(names):
        ax = axes[0, i]
        d = core3[name]
        kappa, tau, E = d['kappa'], d['tau'], d['E']

        x_k = np.arange(len(kappa))
        x_t = np.arange(len(tau))
        x_e = np.arange(len(E))

        ax.plot(x_k, kappa, 'b-', alpha=0.7, label='kappa', linewidth=1.5)
        ax.axhline(np.mean(kappa), color='b', ls='--', alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(x_t, tau, 'r-', alpha=0.7, label='tau', linewidth=1.5)
        ax2.axhline(np.mean(tau), color='r', ls='--', alpha=0.3)

        if len(E) > 0:
            ax.fill_between(x_e, 0, E, alpha=0.15, color='gray', label='E[n]')

        ax.set_title(f'{name} (N={d["N"]})', fontsize=12, fontweight='bold')
        ax.set_xlabel('Residue index')
        if i == 0:
            ax.set_ylabel('kappa (rad) / E', color='b')
        ax2.set_ylabel('tau (rad)', color='r')
        ax.set_ylim(0, 2.0)

    ax = axes[1, 0]
    x = np.arange(3)
    width = 0.18
    rmsd_A = [baseline_res[n]['rmsd_A'] for n in names]
    rmsd_B = [baseline_res[n]['rmsd_B'] for n in names]
    rmsd_C = [baseline_res[n]['rmsd_C'] for n in names]

    rmsd_SW = []
    for n in names:
        if sw_res[n]:
            best_w = min(sw_res[n], key=sw_res[n].get)
            rmsd_SW.append(sw_res[n][best_w])
        else:
            rmsd_SW.append(np.nan)

    bars1 = ax.bar(x - 1.5*width, rmsd_A, width, label='A: Global avg', color='#2196F3')
    bars2 = ax.bar(x - 0.5*width, rmsd_B, width, label='B: True k + avg t', color='#4CAF50')
    bars3 = ax.bar(x + 0.5*width, rmsd_C, width, label='C: Avg k + true t', color='#FF9800')
    bars4 = ax.bar(x + 1.5*width, rmsd_SW, width, label='D: Sliding window', color='#9C27B0')

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel('RMSD (A)')
    ax.set_title('Prediction Strategy Comparison', fontsize=12, fontweight='bold')
    ax.legend(fontsize=8)
    ax.axhline(2.0, color='gray', ls=':', alpha=0.5)

    ax = axes[1, 1]
    dist = mel_res['per_residue_dist_mel']
    ax.bar(np.arange(len(dist)), dist, color='#FF9800', alpha=0.7)
    ax.set_xlabel('Residue index')
    ax.set_ylabel('Distance after alignment (A)')
    ax.set_title('Melittin: Per-residue deviation', fontsize=12, fontweight='bold')
    ax.axhline(np.mean(dist), color='red', ls='--', label=f'mean={np.mean(dist):.2f}A')
    ax.legend()

    ax = axes[1, 2]
    ce_m = mel_res['cumul_tau_err_mel']
    ce_g = mel_res['cumul_tau_err_mag']
    ax.plot(np.arange(len(ce_g)), ce_g, 'b-', linewidth=2, label='Magainin-2')
    ax.plot(np.arange(len(ce_m)), ce_m, 'r-', linewidth=2, label='Melittin')
    ll = core3['LL-37']
    ce_l = np.cumsum(ll['tau'] - np.mean(ll['tau']))
    ax.plot(np.arange(len(ce_l)), ce_l, 'g-', linewidth=2, label='LL-37')
    ax.set_xlabel('Residue index')
    ax.set_ylabel('Cumulative tau deviation (rad)')
    ax.set_title('Cumulative tau drift', fontsize=12, fontweight='bold')
    ax.legend()
    ax.axhline(0, color='gray', ls=':', alpha=0.5)

    plt.tight_layout()
    plt.savefig('fig08_core3_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n  Chart saved: fig08_core3_analysis.png")

if __name__ == '__main__':
    print("=" * 70)
    print("08_prediction_core3.py - Three Core Systems Deep Analysis")
    print("=" * 70)

    core3 = load_core3()
    print(f"Loaded {len(core3)} core systems: {list(core3.keys())}")

    res1 = analysis_1_residue_profiles(core3)
    res2 = analysis_2_baseline(core3)
    res3 = analysis_3_sliding_window(core3)
    res4 = analysis_4_segmented(core3)
    res5 = analysis_5_melittin_paradox(core3)
    res6 = analysis_6_ll37_diagnosis(core3)

    plot_core3(core3, res1, res2, res3, res5)

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)

    print("\n  Baseline (Global Average):")
    for name in ['Magainin-2', 'Melittin', 'LL-37']:
        print(f"    {name}: RMSD = {res2[name]['rmsd_A']:.3f} A")

    print("\n  Best Sliding Window:")
    for name in ['Magainin-2', 'Melittin', 'LL-37']:
        if res3[name]:
            best_w = min(res3[name], key=res3[name].get)
            print(f"    {name}: w={best_w}, RMSD = {res3[name][best_w]:.3f} A")

    print("\n  Segmented Prediction (E>0.2):")
    for name in ['Magainin-2', 'Melittin', 'LL-37']:
        sr = res4[name].get(0.2, {})
        if sr.get('rmsd') is not None:
            print(f"    {name}: {sr['n_segments']} segments, RMSD = {sr['rmsd']:.3f} A")
        else:
            print(f"    {name}: {sr.get('method', 'N/A')}")

    print("\n  LL-37 Longest Helical Segment:")
    print(f"    RMSD = {res6.get('rmsd_longest_seg', np.nan):.3f} A")

    print("\n" + "=" * 70)