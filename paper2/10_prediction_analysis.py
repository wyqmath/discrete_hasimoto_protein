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
mod14 = import_module('09_prediction_extended')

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

def analysis_1_failure_diagnosis(records, full_rmsds, seg_results):
    print("\n" + "=" * 70)
    print("Analysis 1: Failure Diagnosis")
    print("=" * 70)

    failures = []
    worsened = []

    for i, rec in enumerate(records):
        fr = full_rmsds[i]
        sr = seg_results[i]['rmsd']
        if np.isnan(fr) or np.isnan(sr):
            continue

        key = f"{rec['pdb_id']}_{rec['chain']}"
        tau = rec['tau']
        E = rec['E_profile']

        info = {
            'key': key, 'N': rec['N'],
            'full_rmsd': fr, 'seg_rmsd': sr,
            'E_mean': rec['E_mean'],
            'tau_std': np.std(tau),
            'tau_mean': np.mean(tau),
            'n_segments': seg_results[i]['n_segments'],
            'seg_lengths': seg_results[i]['seg_lengths'],
            'coverage': seg_results[i]['coverage'],
            'helix_frac': rec['helix_frac'],
        }

        if sr > 2.0:
            failures.append(info)
        if sr > fr * 1.05:
            worsened.append(info)

    print(f"\n  Chains still >2Å after segmentation: {len(failures)}")
    print(f"  Chains worsened after segmentation: {len(worsened)}")

    diag_results = {}

    for info in sorted(failures, key=lambda x: -x['seg_rmsd']):
        key = info['key']
        print(f"\n  --- {key} ---")
        print(f"    N={info['N']}, helix_frac={info['helix_frac']:.3f}")
        print(f"    full RMSD={info['full_rmsd']:.2f}Å → seg RMSD={info['seg_rmsd']:.2f}Å")
        print(f"    E_mean={info['E_mean']:.4f}, tau_std={info['tau_std']:.4f}")
        print(f"    {info['n_segments']} segments, lengths={info['seg_lengths']}")
        print(f"    coverage={info['coverage']:.1%}")

        rec = None
        for r in records:
            if f"{r['pdb_id']}_{r['chain']}" == key:
                rec = r
                break

        tau = rec['tau']
        E = rec['E_profile']

        sign_changes = np.sum(np.diff(np.sign(tau)) != 0)
        tau_pos = np.sum(tau > 0)
        tau_neg = np.sum(tau < 0)
        print(f"    tau sign changes: {sign_changes}, pos/neg: {tau_pos}/{tau_neg}")

        tau_outliers = np.where(np.abs(tau - np.mean(tau)) > 2 * np.std(tau))[0]
        if len(tau_outliers) > 0:
            print(f"    tau outliers (>2sigma): indices {tau_outliers.tolist()}")
            for idx in tau_outliers:
                print(f"      tau[{idx}] = {tau[idx]:+.4f}")

        high_E = np.where(E > 0.10)[0]
        print(f"    High E (>0.10): {len(high_E)} sites at {high_E.tolist()}")

        if info['tau_std'] > 0.40:
            if sign_changes > 2:
                diagnosis = "tau sign flip (helix kink/break)"
            else:
                diagnosis = "extreme tau variation (non-uniform torsion)"
        elif info['E_mean'] > 0.15:
            diagnosis = "high E_mean (global non-integrability)"
        else:
            diagnosis = "boundary effect or local anomaly"
        print(f"    Diagnosis: {diagnosis}")

        diag_results[key] = {
            **info,
            'sign_changes': sign_changes,
            'diagnosis': diagnosis,
        }

    print(f"\n  === Worsened Cases ===")
    for info in worsened:
        key = info['key']
        delta = info['seg_rmsd'] - info['full_rmsd']
        print(f"\n  {key}: {info['full_rmsd']:.2f}→{info['seg_rmsd']:.2f}Å (delta=+{delta:.2f}Å)")
        print(f"    segments={info['n_segments']}, lengths={info['seg_lengths']}, coverage={info['coverage']:.1%}")

        if info['coverage'] < 0.90:
            print(f"    Reason: Insufficient coverage ({info['coverage']:.1%}), discarded residues caused Kabsch misalignment")
        if any(l < 6 for l in info['seg_lengths']):
            short_segs = [l for l in info['seg_lengths'] if l < 6]
            print(f"    Reason: Short segments present (len={short_segs}), uniform helix assumption unstable")
        if info['full_rmsd'] < 2.0:
            print(f"    Reason: Full chain prediction already succeeded ({info['full_rmsd']:.2f}Å), segmentation introduced unnecessary cuts")

    return diag_results, failures, worsened

def analysis_2_coverage_accuracy(records):
    print("\n" + "=" * 70)
    print("Analysis 2: Coverage-Accuracy Tradeoff")
    print("=" * 70)

    thresholds = [0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0]
    tradeoff = {}

    for thresh in thresholds:
        rmsds = []
        coverages = []
        n_segs_list = []
        for rec in records:
            res = mod14.predict_segmented(rec, threshold=thresh)
            rmsds.append(res['rmsd'])
            coverages.append(res['coverage'])
            n_segs_list.append(res['n_segments'])

        rmsds = np.array(rmsds)
        coverages = np.array(coverages)
        valid = ~np.isnan(rmsds)
        rv = rmsds[valid]
        cv = coverages[valid]

        tradeoff[thresh] = {
            'median_rmsd': np.median(rv),
            'mean_rmsd': np.mean(rv),
            'frac_lt_1': np.mean(rv < 1.0),
            'frac_lt_2': np.mean(rv < 2.0),
            'median_coverage': np.median(cv),
            'mean_coverage': np.mean(cv),
            'mean_n_segments': np.mean(n_segs_list),
            'n_valid': int(np.sum(valid)),
        }

    print(f"\n  {'Thresh':>7} {'Med RMSD':>9} {'<1Å':>6} {'<2Å':>6} "
          f"{'Med Cov':>8} {'Avg #Seg':>8}")
    print("  " + "-" * 55)
    for thresh in thresholds:
        t = tradeoff[thresh]
        print(f"  E>{thresh:5.2f}  {t['median_rmsd']:7.3f}Å  "
              f"{100*t['frac_lt_1']:5.1f}%  {100*t['frac_lt_2']:5.1f}%  "
              f"{100*t['median_coverage']:6.1f}%  {t['mean_n_segments']:7.1f}")

    full_rmsds = []
    for rec in records:
        fr = mod14.predict_full_chain_avg(rec)
        full_rmsds.append(fr)
    full_arr = np.array(full_rmsds)
    valid_full = ~np.isnan(full_arr)
    fv = full_arr[valid_full]
    print(f"\n  Full Chain  {np.median(fv):7.3f}Å  "
          f"{100*np.mean(fv<1):5.1f}%  {100*np.mean(fv<2):5.1f}%  "
          f"{'100.0':>6}%  {'1.0':>7}")

    print("\n  === Tradeoff Analysis ===")
    best_f1 = 0
    best_thresh_f1 = None
    for thresh in thresholds:
        t = tradeoff[thresh]
        precision = t['frac_lt_2']
        recall = t['median_coverage']
        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0
        if f1 > best_f1:
            best_f1 = f1
            best_thresh_f1 = thresh

    print(f"  Optimal F1 Threshold: E > {best_thresh_f1:.2f} (F1 = {best_f1:.3f})")
    print(f"    <2Å Rate = {100*tradeoff[best_thresh_f1]['frac_lt_2']:.1f}%, "
          f"Coverage = {100*tradeoff[best_thresh_f1]['median_coverage']:.1f}%")

    print("\n  === Marginal Gain Analysis ===")
    sorted_thresh = sorted(thresholds, reverse=True)
    for i in range(len(sorted_thresh) - 1):
        t_high = sorted_thresh[i]
        t_low = sorted_thresh[i + 1]
        d_acc = tradeoff[t_low]['frac_lt_2'] - tradeoff[t_high]['frac_lt_2']
        d_cov = tradeoff[t_low]['median_coverage'] - tradeoff[t_high]['median_coverage']
        if abs(d_cov) > 0.001:
            ratio = d_acc / abs(d_cov)
        else:
            ratio = float('inf')
        print(f"  E>{t_high:.2f}->{t_low:.2f}: delta(<2Å)={d_acc:+.3f}, "
              f"delta(cov)={d_cov:+.3f}, ratio={ratio:+.2f}")

    return tradeoff, full_rmsds

def analysis_3_paper_tables(records, full_rmsds, seg_results):
    print("\n" + "=" * 70)
    print("Analysis 3: Paper Table 2/3 Final Data")
    print("=" * 70)

    print("\n  === Table 2: Stratified Prediction Statistics ===")

    data = []
    for i, rec in enumerate(records):
        fr = full_rmsds[i]
        sr = seg_results[i]['rmsd']
        if np.isnan(fr) or np.isnan(sr):
            continue
        data.append({
            'key': f"{rec['pdb_id']}_{rec['chain']}",
            'N': rec['N'],
            'E_mean': rec['E_mean'],
            'tau_std': np.std(rec['tau']),
            'helix_frac': rec['helix_frac'],
            'full_rmsd': fr,
            'seg_rmsd': sr,
            'n_segments': seg_results[i]['n_segments'],
            'coverage': seg_results[i]['coverage'],
        })

    E_bins = [(0, 0.05, 'E<0.05'), (0.05, 0.10, '0.05<=E<0.10'),
              (0.10, 0.20, '0.10<=E<0.20'), (0.20, 1.0, 'E>=0.20')]

    print(f"\n  {'E_mean Bin':>14} {'N':>4} {'Full med':>9} {'Seg med':>8} "
          f"{'Full<2Å':>8} {'Seg<2Å':>7} {'delta':>6}")
    print("  " + "-" * 62)

    table2_E = {}
    for lo, hi, label in E_bins:
        group = [d for d in data if lo <= d['E_mean'] < hi]
        if len(group) == 0:
            continue
        full_r = np.array([d['full_rmsd'] for d in group])
        seg_r = np.array([d['seg_rmsd'] for d in group])
        table2_E[label] = {
            'n': len(group),
            'full_median': np.median(full_r),
            'seg_median': np.median(seg_r),
            'full_lt2': np.mean(full_r < 2.0),
            'seg_lt2': np.mean(seg_r < 2.0),
        }
        t = table2_E[label]
        delta = t['seg_lt2'] - t['full_lt2']
        print(f"  {label:>14}  {t['n']:3d}  {t['full_median']:7.2f}Å  "
              f"{t['seg_median']:6.2f}Å  {100*t['full_lt2']:6.1f}%  "
              f"{100*t['seg_lt2']:5.1f}%  {delta:+.0%}")

    tau_bins = [(0, 0.20, 'tau<0.20'), (0.20, 0.40, '0.20<=tau<0.40'),
                (0.40, 0.80, '0.40<=tau<0.80'), (0.80, 5.0, 'tau>=0.80')]

    print(f"\n  {'tau_std Bin':>14} {'N':>4} {'Full med':>9} {'Seg med':>8} "
          f"{'Full<2Å':>8} {'Seg<2Å':>7} {'delta':>6}")
    print("  " + "-" * 62)

    table2_tau = {}
    for lo, hi, label in tau_bins:
        group = [d for d in data if lo <= d['tau_std'] < hi]
        if len(group) == 0:
            continue
        full_r = np.array([d['full_rmsd'] for d in group])
        seg_r = np.array([d['seg_rmsd'] for d in group])
        table2_tau[label] = {
            'n': len(group),
            'full_median': np.median(full_r),
            'seg_median': np.median(seg_r),
            'full_lt2': np.mean(full_r < 2.0),
            'seg_lt2': np.mean(seg_r < 2.0),
        }
        t = table2_tau[label]
        delta = t['seg_lt2'] - t['full_lt2']
        print(f"  {label:>14}  {t['n']:3d}  {t['full_median']:7.2f}Å  "
              f"{t['seg_median']:6.2f}Å  {100*t['full_lt2']:6.1f}%  "
              f"{100*t['seg_lt2']:5.1f}%  {delta:+.0%}")

    print("\n  === Table 3: Core Systems Detailed Results ===")
    core3_ids = {'2MAG': 'Magainin-2', '2MLT': 'Melittin', '2K6O': 'LL-37'}

    print(f"\n  {'Name':>12} {'N':>4} {'E_mean':>7} {'tau_std':>7} "
          f"{'Full':>7} {'Seg':>7} {'#Seg':>5} {'Cov':>6}")
    print("  " + "-" * 60)

    table3 = {}
    for d in data:
        pdb = d['key'].split('_')[0]
        if pdb in core3_ids:
            name = core3_ids[pdb]
            table3[name] = d
            print(f"  {name:>12}  {d['N']:3d}  {d['E_mean']:.4f}  "
                  f"{d['tau_std']:.4f}  {d['full_rmsd']:5.2f}Å  "
                  f"{d['seg_rmsd']:5.2f}Å  {d['n_segments']:4d}  "
                  f"{d['coverage']:.1%}")

    print("\n  === Representative Cases ===")
    sorted_by_seg = sorted(data, key=lambda x: x['seg_rmsd'])
    print("  Top 5 (Lowest seg RMSD):")
    for d in sorted_by_seg[:5]:
        print(f"    {d['key']:>10}: seg={d['seg_rmsd']:.2f}Å, "
              f"E={d['E_mean']:.3f}, tau_std={d['tau_std']:.3f}")
    print("  Bottom 5 (Highest seg RMSD):")
    for d in sorted_by_seg[-5:]:
        print(f"    {d['key']:>10}: seg={d['seg_rmsd']:.2f}Å, "
              f"E={d['E_mean']:.3f}, tau_std={d['tau_std']:.3f}")

    return table2_E, table2_tau, table3

def analysis_4_boundary_summary(records, full_rmsds, seg_results):
    print("\n" + "=" * 70)
    print("Analysis 4: Applicability Boundary Final Quantitative Statement")
    print("=" * 70)

    data = []
    for i, rec in enumerate(records):
        fr = full_rmsds[i]
        sr = seg_results[i]['rmsd']
        if np.isnan(fr) or np.isnan(sr):
            continue
        data.append({
            'key': f"{rec['pdb_id']}_{rec['chain']}",
            'E_mean': rec['E_mean'],
            'tau_std': np.std(rec['tau']),
            'seg_rmsd': sr,
            'full_rmsd': fr,
        })

    E_arr = np.array([d['E_mean'] for d in data])
    tau_arr = np.array([d['tau_std'] for d in data])
    seg_arr = np.array([d['seg_rmsd'] for d in data])

    zones = {
        'A (E<0.10, tau<0.40)': (E_arr < 0.10) & (tau_arr < 0.40),
        'B (E<0.10, tau>=0.40)': (E_arr < 0.10) & (tau_arr >= 0.40),
        'C (0.10<=E<0.20)': (E_arr >= 0.10) & (E_arr < 0.20),
        'D (E>=0.20)': E_arr >= 0.20,
    }

    print(f"\n  {'Zone':>25} {'N':>4} {'Seg med':>8} {'<2Å':>6} {'<1Å':>6}")
    print("  " + "-" * 55)

    boundary_results = {}
    for name, mask in zones.items():
        if np.sum(mask) == 0:
            continue
        sv = seg_arr[mask]
        boundary_results[name] = {
            'n': int(np.sum(mask)),
            'median': np.median(sv),
            'frac_lt_2': np.mean(sv < 2.0),
            'frac_lt_1': np.mean(sv < 1.0),
        }
        b = boundary_results[name]
        print(f"  {name:>25}  {b['n']:3d}  {b['median']:6.2f}Å  "
              f"{100*b['frac_lt_2']:5.1f}%  {100*b['frac_lt_1']:5.1f}%")

    print("\n  === Final Applicability Boundary Statement ===")
    if 'A (E<0.10, tau<0.40)' in boundary_results:
        a = boundary_results['A (E<0.10, tau<0.40)']
        print(f"  Core Integrable Zone (Zone A): {a['n']} chains, "
              f"{100*a['frac_lt_2']:.0f}% < 2Å, median={a['median']:.2f}Å")
    if 'D (E>=0.20)' in boundary_results:
        d = boundary_results['D (E>=0.20)']
        print(f"  Non-Integrable Zone (Zone D): {d['n']} chains, "
              f"{100*d['frac_lt_2']:.0f}% < 2Å (Hard Boundary)")

    success = seg_arr < 2.0
    best_acc = 0
    best_rule = None
    for e_th in [0.05, 0.10, 0.15, 0.20]:
        for t_th in [0.20, 0.40, 0.60, 0.80, 1.0]:
            pred = (E_arr < e_th) | (tau_arr < t_th)
            acc = np.mean(pred == success)
            if acc > best_acc:
                best_acc = acc
                best_rule = (e_th, t_th)
    if best_rule:
        print(f"\n  Optimal Simple Rule: E<{best_rule[0]} OR tau_std<{best_rule[1]}")
        print(f"    Accuracy: {best_acc:.1%}")
        boundary_results['simple_rule'] = {
            'E_thresh': best_rule[0],
            'tau_thresh': best_rule[1],
            'accuracy': best_acc,
        }

    return boundary_results

def plot_final_figure(records, full_rmsds, seg_results, tradeoff, boundary_results):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    data = []
    for i, rec in enumerate(records):
        fr = full_rmsds[i]
        sr = seg_results[i]['rmsd']
        if np.isnan(fr) or np.isnan(sr):
            continue
        data.append({
            'E_mean': rec['E_mean'],
            'tau_std': np.std(rec['tau']),
            'full_rmsd': fr,
            'seg_rmsd': sr,
            'N': rec['N'],
            'coverage': seg_results[i]['coverage'],
        })

    E_arr = np.array([d['E_mean'] for d in data])
    tau_arr = np.array([d['tau_std'] for d in data])
    full_arr = np.array([d['full_rmsd'] for d in data])
    seg_arr = np.array([d['seg_rmsd'] for d in data])

    ax = axes[0, 0]
    ax.scatter(full_arr, seg_arr, c=E_arr, cmap='RdYlGn_r', s=40, edgecolors='k', linewidths=0.5)
    lim = max(np.max(full_arr), np.max(seg_arr)) * 1.1
    ax.plot([0, lim], [0, lim], 'k--', alpha=0.3, label='y=x')
    ax.axhline(2.0, color='r', ls=':', alpha=0.5)
    ax.axvline(2.0, color='r', ls=':', alpha=0.5)
    ax.set_xlabel('Full chain RMSD (Å)')
    ax.set_ylabel('Segmented RMSD (Å)')
    ax.set_title('(A) Full vs Segmented')
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    thresholds = sorted(tradeoff.keys())
    acc = [tradeoff[t]['frac_lt_2'] for t in thresholds]
    cov = [tradeoff[t]['median_coverage'] for t in thresholds]
    ax.plot(cov, acc, 'bo-', markersize=6)
    for i, t in enumerate(thresholds):
        ax.annotate(f'{t:.2f}', (cov[i], acc[i]), fontsize=7,
                    textcoords='offset points', xytext=(5, 5))
    ax.set_xlabel('Median Coverage')
    ax.set_ylabel('Fraction RMSD < 2Å')
    ax.set_title('(B) Coverage-Accuracy Tradeoff')

    ax = axes[0, 2]
    colors = np.where(seg_arr < 2.0, 'green', 'red')
    ax.scatter(E_arr, seg_arr, c=colors, s=40, edgecolors='k', linewidths=0.5, alpha=0.7)
    ax.axhline(2.0, color='r', ls=':', alpha=0.5)
    ax.axvline(0.10, color='b', ls='--', alpha=0.5, label='E=0.10')
    ax.axvline(0.20, color='orange', ls='--', alpha=0.5, label='E=0.20')
    ax.set_xlabel('E_mean')
    ax.set_ylabel('Segmented RMSD (Å)')
    ax.set_title('(C) E_mean vs Seg RMSD')
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.scatter(tau_arr, seg_arr, c=colors, s=40, edgecolors='k', linewidths=0.5, alpha=0.7)
    ax.axhline(2.0, color='r', ls=':', alpha=0.5)
    ax.axvline(0.40, color='b', ls='--', alpha=0.5, label='tau_std=0.40')
    ax.set_xlabel('tau_std (rad)')
    ax.set_ylabel('Segmented RMSD (Å)')
    ax.set_title('(D) tau_std vs Seg RMSD')
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    success = seg_arr < 2.0
    ax.scatter(E_arr[success], tau_arr[success], c='green', s=40,
               edgecolors='k', linewidths=0.5, alpha=0.7, label='<2Å')
    ax.scatter(E_arr[~success], tau_arr[~success], c='red', s=40,
               edgecolors='k', linewidths=0.5, alpha=0.7, label='>=2Å')
    ax.axvline(0.10, color='b', ls='--', alpha=0.3)
    ax.axhline(0.40, color='b', ls='--', alpha=0.3)
    ax.axvline(0.20, color='orange', ls='--', alpha=0.3)
    ax.set_xlabel('E_mean')
    ax.set_ylabel('tau_std (rad)')
    ax.set_title('(E) Applicability Boundary')
    ax.legend(fontsize=8)

    ax = axes[1, 2]
    improvement = full_arr - seg_arr
    ax.hist(improvement, bins=20, color='steelblue', edgecolor='k', alpha=0.7)
    ax.axvline(0, color='r', ls='--', alpha=0.5)
    ax.set_xlabel('RMSD improvement (Full - Seg) (Å)')
    ax.set_ylabel('Count')
    ax.set_title(f'(F) Improvement Distribution\nmedian={np.median(improvement):.2f}Å')

    plt.tight_layout()
    plt.savefig('fig10_prediction_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n  Figure saved: fig10_prediction_analysis.png")

if __name__ == '__main__':
    print("=" * 70)
    print("10_prediction_analysis.py - Systematic Analysis of Results")
    print("=" * 70)

    records = load_dataset()
    print(f"Loaded {len(records)} chains")

    full_rmsds = []
    seg_results = []
    for rec in records:
        fr = mod14.predict_full_chain_avg(rec)
        sr = mod14.predict_segmented(rec, threshold=0.10)
        full_rmsds.append(fr)
        seg_results.append(sr)

    diag, failures, worsened = analysis_1_failure_diagnosis(
        records, full_rmsds, seg_results)

    tradeoff, _ = analysis_2_coverage_accuracy(records)

    table2_E, table2_tau, table3 = analysis_3_paper_tables(
        records, full_rmsds, seg_results)

    boundary = analysis_4_boundary_summary(records, full_rmsds, seg_results)

    plot_final_figure(records, full_rmsds, seg_results, tradeoff, boundary)

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)

    full_arr = np.array(full_rmsds)
    seg_arr = np.array([s['rmsd'] for s in seg_results])
    valid = ~np.isnan(full_arr) & ~np.isnan(seg_arr)
    fv, sv = full_arr[valid], seg_arr[valid]

    print(f"\n  Full Chain Average: median={np.median(fv):.2f}Å, "
          f"<2Å: {100*np.mean(fv<2):.0f}%")
    print(f"  Segmented Prediction (E>0.10): median={np.median(sv):.2f}Å, "
          f"<2Å: {100*np.mean(sv<2):.0f}%")
    print(f"  Improvement: median delta={np.median(fv-sv):.2f}Å")
    print(f"\n  Failure Cases: {len(failures)} (still >2Å after segmentation)")
    print(f"  Worsened Cases: {len(worsened)} (RMSD increased >5%)")
    print(f"\n  Applicability Boundaries:")
    print(f"    Zone A (E<0.10, tau_std<0.40): Core Integrable Zone")
    print(f"    Zone D (E>=0.20): Hard Boundary of Non-Integrability")
    print("\n" + "=" * 70)