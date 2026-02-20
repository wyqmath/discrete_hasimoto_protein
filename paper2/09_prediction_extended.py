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

def predict_full_chain_avg(rec):
    kappa, tau, bl, coords = rec['kappa'], rec['tau'], rec['bl'], rec['coords']
    N = rec['N']
    if len(kappa) < 3 or len(tau) < 2:
        return np.nan

    k_avg, t_avg, bl_avg = np.mean(kappa), np.mean(tau), np.mean(bl)
    kappa_pred = np.full(N - 2, k_avg)
    tau_pred = np.full(N - 3, t_avg)
    bl_pred = np.full(N - 1, bl_avg)

    t0v, n0v = get_initial_frame(coords)
    coords_pred = core.reconstruct_3d(kappa_pred, tau_pred, bl_pred,
                                       r0=coords[0], t0=t0v, n0=n0v)
    return core.kabsch_rmsd(coords_pred, coords)

def predict_segmented(rec, threshold=0.10):
    kappa, tau, bl = rec['kappa'], rec['tau'], rec['bl']
    coords = rec['coords']
    E = rec['E_profile']
    N = rec['N']

    if len(kappa) < 3 or len(tau) < 2 or len(E) == 0:
        return {'rmsd': np.nan, 'n_segments': 0, 'seg_lengths': [],
                'coverage': 0.0, 'seg_rmsds': []}

    cut_points = np.where(E > threshold)[0]

    if len(cut_points) == 0:
        rmsd = predict_full_chain_avg(rec)
        return {'rmsd': rmsd, 'n_segments': 1, 'seg_lengths': [N],
                'coverage': 1.0, 'seg_rmsds': [rmsd]}

    cut_ca = np.unique(cut_points + 2)
    cut_ca = cut_ca[(cut_ca > 2) & (cut_ca < N - 2)]

    if len(cut_ca) == 0:
        rmsd = predict_full_chain_avg(rec)
        return {'rmsd': rmsd, 'n_segments': 1, 'seg_lengths': [N],
                'coverage': 1.0, 'seg_rmsds': [rmsd]}

    boundaries = [0] + cut_ca.tolist() + [N]
    segments = []
    for i in range(len(boundaries) - 1):
        start, end = boundaries[i], boundaries[i + 1]
        if end - start >= 4:
            segments.append((start, end))

    if len(segments) == 0:
        return {'rmsd': np.nan, 'n_segments': 0, 'seg_lengths': [],
                'coverage': 0.0, 'seg_rmsds': []}

    all_pred_coords = np.full_like(coords, np.nan)
    seg_rmsds = []
    for start, end in segments:
        seg_coords = coords[start:end]
        seg_kappa, seg_tau, seg_bl = core.compute_geometry(seg_coords)

        if len(seg_kappa) < 2 or len(seg_tau) < 1:
            all_pred_coords[start:end] = seg_coords
            seg_rmsds.append(0.0)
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
        seg_rmsds.append(core.kabsch_rmsd(seg_pred, seg_coords))

    valid = ~np.isnan(all_pred_coords[:, 0])
    n_valid = np.sum(valid)
    if n_valid >= 4:
        rmsd_seg = core.kabsch_rmsd(all_pred_coords[valid], coords[valid])
    else:
        rmsd_seg = np.nan

    coverage = n_valid / N
    seg_lengths = [e - s for s, e in segments]

    return {
        'rmsd': rmsd_seg,
        'n_segments': len(segments),
        'seg_lengths': seg_lengths,
        'coverage': coverage,
        'seg_rmsds': seg_rmsds,
    }

def analyze_thresholds(records):
    print("\n" + "=" * 70)
    print("Analysis 3: Multi-threshold Comparison (E > 0.05/0.10/0.15/0.20/0.30)")
    print("=" * 70)

    thresholds = [0.05, 0.10, 0.15, 0.20, 0.30]
    thresh_results = {}

    for thresh in thresholds:
        rmsds = []
        for rec in records:
            res = predict_segmented(rec, threshold=thresh)
            rmsds.append(res['rmsd'])
        rmsds = np.array(rmsds)
        valid = ~np.isnan(rmsds)
        rmsds_v = rmsds[valid]

        thresh_results[thresh] = {
            'rmsds': rmsds,
            'median': np.median(rmsds_v),
            'mean': np.mean(rmsds_v),
            'frac_lt_1': np.mean(rmsds_v < 1.0),
            'frac_lt_2': np.mean(rmsds_v < 2.0),
            'frac_lt_3': np.mean(rmsds_v < 3.0),
            'n_valid': np.sum(valid),
        }

        print(f"\n  Threshold E > {thresh:.2f}:")
        print(f"    Valid chains: {np.sum(valid)}/{len(rmsds)}")
        print(f"    RMSD median = {np.median(rmsds_v):.3f} Å")
        print(f"    RMSD < 1Å: {100*np.mean(rmsds_v < 1.0):.1f}%")
        print(f"    RMSD < 2Å: {100*np.mean(rmsds_v < 2.0):.1f}%")
        print(f"    RMSD < 3Å: {100*np.mean(rmsds_v < 3.0):.1f}%")

    return thresh_results

def analyze_failures(records, full_rmsds, seg_results):
    print("\n" + "=" * 70)
    print("Analysis 4: Failure Case Analysis (Segmented RMSD > 2Å)")
    print("=" * 70)

    failures = []
    improvements = []
    for i, rec in enumerate(records):
        rmsd_full = full_rmsds[i]
        rmsd_seg = seg_results[i]['rmsd']
        if np.isnan(rmsd_full) or np.isnan(rmsd_seg):
            continue

        improvement = rmsd_full - rmsd_seg
        pct = 100 * improvement / rmsd_full if rmsd_full > 0 else 0
        improvements.append({
            'pdb_id': rec['pdb_id'], 'chain': rec['chain'],
            'name': rec['name'], 'N': rec['N'],
            'helix_frac': rec['helix_frac'], 'E_mean': rec['E_mean'],
            'rmsd_full': rmsd_full, 'rmsd_seg': rmsd_seg,
            'improvement': improvement, 'pct': pct,
            'n_segments': seg_results[i]['n_segments'],
            'coverage': seg_results[i]['coverage'],
            'tau_std': np.std(rec['tau']),
        })

        if rmsd_seg > 2.0:
            failures.append(improvements[-1])

    improvements.sort(key=lambda x: x['improvement'], reverse=True)

    print(f"\n  Total chains: {len(improvements)}")
    print(f"  Chains with RMSD > 2Å after segmentation: {len(failures)}")

    if failures:
        print(f"\n  Failure Details:")
        for f in sorted(failures, key=lambda x: x['rmsd_seg'], reverse=True):
            print(f"    {f['pdb_id']}_{f['chain']} ({f['name'][:20]:20s}): "
                  f"N={f['N']:3d}, helix={f['helix_frac']:.2f}, "
                  f"E={f['E_mean']:.3f}, tau_std={f['tau_std']:.3f}, "
                  f"Full={f['rmsd_full']:.2f}->Seg={f['rmsd_seg']:.2f}Å "
                  f"({f['n_segments']} segs, coverage {100*f['coverage']:.0f}%)")

    print(f"\n  Top 5 Improvements:")
    for imp in improvements[:5]:
        print(f"    {imp['pdb_id']}_{imp['chain']} ({imp['name'][:20]:20s}): "
              f"{imp['rmsd_full']:.2f}->{imp['rmsd_seg']:.2f}Å "
              f"({imp['pct']:.0f}% imp, {imp['n_segments']} segs)")

    worsened = [x for x in improvements if x['improvement'] < -0.01]
    print(f"\n  Worsened chains: {len(worsened)}")
    for w in worsened[:5]:
        print(f"    {w['pdb_id']}_{w['chain']}: "
              f"{w['rmsd_full']:.2f}->{w['rmsd_seg']:.2f}Å "
              f"(Worsened {-w['improvement']:.2f}Å)")

    return improvements, failures

def stratified_analysis(improvements):
    print("\n" + "=" * 70)
    print("Analysis 5: Stratified Statistics (Table 2 Data)")
    print("=" * 70)

    data = improvements

    print("\n  By E_mean:")
    e_bins = [(0, 0.05, 'E<0.05'), (0.05, 0.10, '0.05<=E<0.10'),
              (0.10, 0.20, '0.10<=E<0.20'), (0.20, 1.0, 'E>=0.20')]
    print(f"    {'Bin':12s} {'N':>4s} {'Full<2A':>8s} {'Seg<2A':>8s} "
          f"{'Full_med':>8s} {'Seg_med':>8s} {'Imp_med':>8s}")
    for lo, hi, label in e_bins:
        subset = [d for d in data if lo <= d['E_mean'] < hi]
        if not subset:
            print(f"    {label:12s} {0:4d}    -        -        -        -        -")
            continue
        full_r = [d['rmsd_full'] for d in subset]
        seg_r = [d['rmsd_seg'] for d in subset]
        imps = [d['improvement'] for d in subset]
        print(f"    {label:12s} {len(subset):4d} "
              f"{100*np.mean(np.array(full_r)<2):7.1f}% "
              f"{100*np.mean(np.array(seg_r)<2):7.1f}% "
              f"{np.median(full_r):7.2f}A "
              f"{np.median(seg_r):7.2f}A "
              f"{np.median(imps):+7.2f}A")

    print("\n  By helix_frac:")
    h_bins = [(0.85, 0.90, '85-90%'), (0.90, 0.95, '90-95%'),
              (0.95, 1.01, '95-100%')]
    print(f"    {'Bin':12s} {'N':>4s} {'Full<2A':>8s} {'Seg<2A':>8s} "
          f"{'Full_med':>8s} {'Seg_med':>8s}")
    for lo, hi, label in h_bins:
        subset = [d for d in data if lo <= d['helix_frac'] < hi]
        if not subset:
            print(f"    {label:12s} {0:4d}    -        -        -        -")
            continue
        full_r = [d['rmsd_full'] for d in subset]
        seg_r = [d['rmsd_seg'] for d in subset]
        print(f"    {label:12s} {len(subset):4d} "
              f"{100*np.mean(np.array(full_r)<2):7.1f}% "
              f"{100*np.mean(np.array(seg_r)<2):7.1f}% "
              f"{np.median(full_r):7.2f}A "
              f"{np.median(seg_r):7.2f}A")

    print("\n  By tau_std:")
    t_bins = [(0, 0.10, 'tau_std<0.10'), (0.10, 0.20, '0.10<=tau_std<0.20'),
              (0.20, 0.40, '0.20<=tau_std<0.40'), (0.40, 10.0, 'tau_std>=0.40')]
    print(f"    {'Bin':12s} {'N':>4s} {'Full<2A':>8s} {'Seg<2A':>8s} "
          f"{'Full_med':>8s} {'Seg_med':>8s}")
    for lo, hi, label in t_bins:
        subset = [d for d in data if lo <= d['tau_std'] < hi]
        if not subset:
            print(f"    {label:12s} {0:4d}    -        -        -        -")
            continue
        full_r = [d['rmsd_full'] for d in subset]
        seg_r = [d['rmsd_seg'] for d in subset]
        print(f"    {label:12s} {len(subset):4d} "
              f"{100*np.mean(np.array(full_r)<2):7.1f}% "
              f"{100*np.mean(np.array(seg_r)<2):7.1f}% "
              f"{np.median(full_r):7.2f}A "
              f"{np.median(seg_r):7.2f}A")

    return data

def plot_extended(records, full_rmsds, seg_results, thresh_results, improvements):
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    ax = axes[0, 0]
    full_r = np.array([d['rmsd_full'] for d in improvements])
    seg_r = np.array([d['rmsd_seg'] for d in improvements])
    e_mean = np.array([d['E_mean'] for d in improvements])

    sc = ax.scatter(full_r, seg_r, c=e_mean, cmap='RdYlGn_r', s=40,
                    edgecolors='k', linewidths=0.5, vmin=0, vmax=0.3)
    ax.plot([0, 15], [0, 15], 'k--', alpha=0.3, label='y=x')
    ax.axhline(2.0, color='r', ls=':', alpha=0.5)
    ax.axvline(2.0, color='r', ls=':', alpha=0.5)
    ax.set_xlabel('Full-chain avg RMSD (Å)')
    ax.set_ylabel('Segmented RMSD (Å)')
    ax.set_title('A. Full-chain vs Segmented prediction')
    plt.colorbar(sc, ax=ax, label='E_mean')
    ax.set_xlim(0, max(full_r) * 1.1)
    ax.set_ylim(0, max(seg_r) * 1.1)

    ax = axes[0, 1]
    thresholds = sorted(thresh_results.keys())
    frac_1 = [thresh_results[t]['frac_lt_1'] for t in thresholds]
    frac_2 = [thresh_results[t]['frac_lt_2'] for t in thresholds]
    frac_3 = [thresh_results[t]['frac_lt_3'] for t in thresholds]
    medians = [thresh_results[t]['median'] for t in thresholds]

    ax.plot(thresholds, [100*f for f in frac_1], 'o-', label='RMSD < 1Å')
    ax.plot(thresholds, [100*f for f in frac_2], 's-', label='RMSD < 2Å')
    ax.plot(thresholds, [100*f for f in frac_3], '^-', label='RMSD < 3Å')
    ax.set_xlabel('E threshold')
    ax.set_ylabel('Success rate (%)')
    ax.set_title('B. Threshold optimization')
    ax.legend(fontsize=8)
    ax.set_ylim(0, 105)

    ax2 = ax.twinx()
    ax2.plot(thresholds, medians, 'kx--', alpha=0.5, label='median RMSD')
    ax2.set_ylabel('Median RMSD (Å)', color='gray')
    ax2.tick_params(axis='y', labelcolor='gray')

    ax = axes[0, 2]
    bins = np.arange(0, 12, 0.5)
    ax.hist(full_r, bins=bins, alpha=0.5, label='Full-chain avg', color='C0')
    ax.hist(seg_r, bins=bins, alpha=0.5, label='Segmented (E>0.10)', color='C1')
    ax.axvline(2.0, color='r', ls='--', alpha=0.7, label='2Å threshold')
    ax.set_xlabel('RMSD (Å)')
    ax.set_ylabel('Count')
    ax.set_title('C. RMSD distribution')
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    imps = np.array([d['improvement'] for d in improvements])
    ax.scatter(e_mean, imps, c=np.array([d['tau_std'] for d in improvements]),
               cmap='viridis', s=40, edgecolors='k', linewidths=0.5)
    ax.axhline(0, color='k', ls='-', alpha=0.3)
    ax.set_xlabel('E_mean')
    ax.set_ylabel('RMSD improvement (Å)')
    ax.set_title('D. Improvement vs E_mean')
    plt.colorbar(ax.collections[0], ax=ax, label='tau_std')

    ax = axes[1, 1]
    tau_stds = np.array([d['tau_std'] for d in improvements])
    ax.scatter(tau_stds, seg_r, c=e_mean, cmap='RdYlGn_r', s=40,
               edgecolors='k', linewidths=0.5, vmin=0, vmax=0.3)
    ax.axhline(2.0, color='r', ls=':', alpha=0.5)
    r_val, _ = stats.pearsonr(tau_stds, seg_r)
    ax.set_xlabel('tau_std (rad)')
    ax.set_ylabel('Segmented RMSD (Å)')
    ax.set_title(f'E. Seg. RMSD vs tau_std (r={r_val:.3f})')
    plt.colorbar(ax.collections[0], ax=ax, label='E_mean')

    ax = axes[1, 2]
    n_segs = np.array([d['n_segments'] for d in improvements])
    coverages = np.array([d['coverage'] for d in improvements])
    ax.scatter(n_segs, seg_r, c=coverages, cmap='coolwarm', s=40,
               edgecolors='k', linewidths=0.5, vmin=0.5, vmax=1.0)
    ax.axhline(2.0, color='r', ls=':', alpha=0.5)
    ax.set_xlabel('Number of segments')
    ax.set_ylabel('Segmented RMSD (Å)')
    ax.set_title('F. RMSD vs segment count')
    plt.colorbar(ax.collections[0], ax=ax, label='Coverage')

    plt.tight_layout()
    plt.savefig('fig09_extended_prediction.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n  Chart saved: fig09_extended_prediction.png")

if __name__ == '__main__':
    print("=" * 70)
    print("09_prediction_extended.py - 50-Chain Segmented Prediction Validation")
    print("=" * 70)

    print("\nLoading dataset...")
    records = load_dataset()
    print(f"  Loaded {len(records)} chains")

    print("\n" + "=" * 70)
    print("Analysis 1: Full-chain average prediction (Baseline)")
    print("=" * 70)
    full_rmsds = []
    for rec in records:
        rmsd = predict_full_chain_avg(rec)
        full_rmsds.append(rmsd)
    full_arr = np.array(full_rmsds)
    valid_full = ~np.isnan(full_arr)
    print(f"  Valid chains: {np.sum(valid_full)}/{len(records)}")
    print(f"  RMSD median = {np.median(full_arr[valid_full]):.3f} Å")
    print(f"  RMSD < 1Å: {100*np.mean(full_arr[valid_full] < 1.0):.1f}%")
    print(f"  RMSD < 2Å: {100*np.mean(full_arr[valid_full] < 2.0):.1f}%")

    print("\n" + "=" * 70)
    print("Analysis 2: Segmented prediction (E > 0.10)")
    print("=" * 70)
    seg_results = []
    for rec in records:
        res = predict_segmented(rec, threshold=0.10)
        seg_results.append(res)
    seg_rmsds = np.array([r['rmsd'] for r in seg_results])
    valid_seg = ~np.isnan(seg_rmsds)
    print(f"  Valid chains: {np.sum(valid_seg)}/{len(records)}")
    print(f"  RMSD median = {np.median(seg_rmsds[valid_seg]):.3f} Å")
    print(f"  RMSD < 1Å: {100*np.mean(seg_rmsds[valid_seg] < 1.0):.1f}%")
    print(f"  RMSD < 2Å: {100*np.mean(seg_rmsds[valid_seg] < 2.0):.1f}%")

    print(f"\n  Comparison by chain (Full -> Segmented):")
    for i, rec in enumerate(records):
        if np.isnan(full_rmsds[i]) or np.isnan(seg_results[i]['rmsd']):
            continue
        marker = '✓' if seg_results[i]['rmsd'] < 2.0 else '✗'
        print(f"    {marker} {rec['pdb_id']}_{rec['chain']} ({rec['name'][:18]:18s}): "
              f"N={rec['N']:3d}, E={rec['E_mean']:.3f}, "
              f"{full_rmsds[i]:.2f}->{seg_results[i]['rmsd']:.2f}Å "
              f"({seg_results[i]['n_segments']} segs, "
              f"coverage {100*seg_results[i]['coverage']:.0f}%)")

    thresh_results = analyze_thresholds(records)
    improvements, failures = analyze_failures(records, full_rmsds, seg_results)
    stratified_analysis(improvements)

    for i, imp in enumerate(improvements):
        for j, rec in enumerate(records):
            if rec['pdb_id'] == imp['pdb_id'] and rec['chain'] == imp['chain']:
                imp['n_segments'] = seg_results[j]['n_segments']
                imp['coverage'] = seg_results[j]['coverage']
                break

    plot_extended(records, full_rmsds, seg_results, thresh_results, improvements)

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)

    full_v = full_arr[valid_full]
    seg_v = seg_rmsds[valid_seg]
    print(f"\n  Full-chain average: median={np.median(full_v):.2f}Å, "
          f"<1Å: {100*np.mean(full_v<1):.0f}%, "
          f"<2Å: {100*np.mean(full_v<2):.0f}%")
    print(f"  Segmented prediction: median={np.median(seg_v):.2f}Å, "
          f"<1Å: {100*np.mean(seg_v<1):.0f}%, "
          f"<2Å: {100*np.mean(seg_v<2):.0f}%")
    print(f"  Failed after segmentation (>2Å): {len(failures)}")

    best_thresh = max(thresh_results.keys(),
                      key=lambda t: thresh_results[t]['frac_lt_2'])
    print(f"  Best threshold (max <2Å rate): E > {best_thresh:.2f} "
          f"({100*thresh_results[best_thresh]['frac_lt_2']:.0f}%)")

    print("\n" + "=" * 70)