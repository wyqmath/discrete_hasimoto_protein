import numpy as np
import json, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module
core = import_module('00_core_math')

FIG_DIR = 'figures'

STYLE = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica', 'sans-serif'],
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7.5,
    'figure.dpi': 600, 'savefig.dpi': 600, 'savefig.bbox': 'tight',
    'axes.linewidth': 0.8, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'lines.linewidth': 1.2,
}

def load_helical_dataset():
    data = np.load('helical_dataset/helical_dataset.npz', allow_pickle=True)
    meta = json.load(open('helical_dataset/helical_metadata.json'))
    records = []
    for rec in meta:
        key = f"{rec['pdb_id']}_{rec['chain']}"
        try:
            kappa, tau, E = data[f'{key}_kappa'], data[f'{key}_tau'], data[f'{key}_E']
        except KeyError:
            continue
        try:
            coords, bl = data[f'{key}_coords'], data[f'{key}_bl']
        except KeyError:
            coords, bl = None, None
        records.append({
            'name': key, 'pdb_id': rec['pdb_id'], 'chain': rec.get('chain', ''),
            'length': rec['length'], 'N': rec['length'],
            'helix_frac': rec['helix_frac'],
            'kappa': kappa, 'tau': tau, 'E_profile': E, 'bl': bl, 'coords': coords,
            'kappa_mean': np.mean(kappa), 'kappa_std': np.std(kappa),
            'tau_mean': np.mean(tau), 'tau_std': np.std(tau),
            'E_mean': np.mean(E) if len(E) > 0 else np.nan,
        })
    return records

def get_initial_frame(coords):
    dr0 = coords[1] - coords[0]
    t0v = dr0 / np.linalg.norm(dr0)
    dr1 = coords[2] - coords[1]
    t1v = dr1 / np.linalg.norm(dr1)
    n0v = t1v - np.dot(t1v, t0v) * t0v
    n0_norm = np.linalg.norm(n0v)
    n0v = n0v / n0_norm if n0_norm > 1e-10 else np.array([0, 1, 0])
    return t0v, n0v

def predict_full_chain(rec):
    kappa, tau, bl, coords = rec['kappa'], rec['tau'], rec['bl'], rec['coords']
    N = rec['N']
    if coords is None or len(kappa) < 3 or len(tau) < 2:
        return np.nan
    k_avg, t_avg, bl_avg = np.mean(kappa), np.mean(tau), np.mean(bl)
    kp = np.full(N - 2, k_avg)
    tp = np.full(N - 3, t_avg)
    blp = np.full(N - 1, bl_avg)
    t0v, n0v = get_initial_frame(coords)
    coords_pred = core.reconstruct_3d(kp, tp, blp, r0=coords[0], t0=t0v, n0=n0v)
    return core.kabsch_rmsd(coords_pred, coords)

def predict_segmented(rec, threshold=0.10):
    kappa, tau, bl = rec['kappa'], rec['tau'], rec['bl']
    coords = rec['coords']
    E = rec['E_profile']
    N = rec['N']
    if coords is None or len(kappa) < 3 or len(tau) < 2 or len(E) == 0:
        return {'rmsd': np.nan, 'n_segments': 0, 'seg_lengths': [],
                'coverage': 0.0, 'seg_rmsds': [], 'segments': []}
    cut_points = np.where(E > threshold)[0]
    if len(cut_points) == 0:
        rmsd = predict_full_chain(rec)
        return {'rmsd': rmsd, 'n_segments': 1, 'seg_lengths': [N],
                'coverage': 1.0, 'seg_rmsds': [rmsd], 'segments': [(0, N)]}
    cut_ca = np.unique(cut_points + 2)
    cut_ca = cut_ca[(cut_ca > 2) & (cut_ca < N - 2)]
    if len(cut_ca) == 0:
        rmsd = predict_full_chain(rec)
        return {'rmsd': rmsd, 'n_segments': 1, 'seg_lengths': [N],
                'coverage': 1.0, 'seg_rmsds': [rmsd], 'segments': [(0, N)]}
    boundaries = [0] + cut_ca.tolist() + [N]
    segments = []
    for i in range(len(boundaries) - 1):
        start, end = boundaries[i], boundaries[i + 1]
        if end - start >= 4:
            segments.append((start, end))
    if len(segments) == 0:
        return {'rmsd': np.nan, 'n_segments': 0, 'seg_lengths': [],
                'coverage': 0.0, 'seg_rmsds': [], 'segments': []}
    all_pred = np.full_like(coords, np.nan)
    seg_rmsds = []
    for start, end in segments:
        seg_coords = coords[start:end]
        seg_kappa, seg_tau, seg_bl = core.compute_geometry(seg_coords)
        if len(seg_kappa) < 2 or len(seg_tau) < 1:
            all_pred[start:end] = seg_coords
            seg_rmsds.append(0.0)
            continue
        seg_N = end - start
        kp = np.full(seg_N - 2, np.mean(seg_kappa))
        tp = np.full(seg_N - 3, np.mean(seg_tau))
        blp = np.full(seg_N - 1, np.mean(seg_bl))
        t0v, n0v = get_initial_frame(seg_coords)
        seg_pred = core.reconstruct_3d(kp, tp, blp, r0=seg_coords[0], t0=t0v, n0=n0v)
        all_pred[start:end] = seg_pred
        seg_rmsds.append(core.kabsch_rmsd(seg_pred, seg_coords))
    valid = ~np.isnan(all_pred[:, 0])
    n_valid = np.sum(valid)
    if n_valid >= 4:
        rmsd = core.kabsch_rmsd(all_pred[valid], coords[valid])
    else:
        rmsd = np.nan
    coverage = n_valid / N
    seg_lengths = [e - s for s, e in segments]
    return {'rmsd': rmsd, 'n_segments': len(segments), 'seg_lengths': seg_lengths,
            'coverage': coverage, 'seg_rmsds': seg_rmsds, 'segments': segments}

def savefig(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(f'{FIG_DIR}/{name}.png', dpi=600)
    plt.close(fig)

def figure_3():
    records = load_helical_dataset()
    full_rmsds = []
    seg_results = []
    for rec in records:
        fr = predict_full_chain(rec)
        sr = predict_segmented(rec, threshold=0.10)
        full_rmsds.append(fr)
        seg_results.append(sr)

    full_arr = np.array(full_rmsds)
    seg_arr = np.array([s['rmsd'] for s in seg_results])
    valid = ~np.isnan(full_arr) & ~np.isnan(seg_arr)
    fv, sv = full_arr[valid], seg_arr[valid]
    E_means = np.array([r['E_mean'] for r in records])[valid]
    tau_stds = np.array([r['tau_std'] for r in records])[valid]
    recs_valid = [r for r, v in zip(records, valid) if v]

    fig = plt.figure(figsize=(7.2, 6.8))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.35,
                           left=0.09, right=0.96, top=0.95, bottom=0.07)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_title('(a)', fontsize=9, loc='center')
    order = np.argsort(fv)[::-1]
    x_pos = np.arange(len(fv))
    improved = sv[order] < fv[order]
    colors_a = ['#2A9D8F' if imp else '#E63946' for imp in improved]
    ax_a.barh(x_pos, fv[order], height=0.8, color='#CCCCCC', edgecolor='none',
              label='Full-chain', zorder=1)
    ax_a.barh(x_pos, sv[order], height=0.5, color=colors_a, edgecolor='none',
              label='Segmented', zorder=2)
    ax_a.axvline(2.0, color='k', ls='--', lw=0.8, alpha=0.6, zorder=3)
    ax_a.text(2.05, len(fv) * 0.95, '2 Å', fontsize=7, va='top')
    core3_names = {'2MLT': 'Melittin', '2MAG': 'Magainin-2', '2K6O': 'LL-37'}
    for idx_sorted, idx_orig in enumerate(order):
        rec = recs_valid[idx_orig]
        if rec['pdb_id'] in core3_names:
            ax_a.annotate(core3_names[rec['pdb_id']],
                         (sv[idx_orig], idx_sorted),
                         xytext=(8, 0), textcoords='offset points',
                         fontsize=6, fontweight='bold', va='center')
    ax_a.set_xlabel('RMSD (Å)')
    ax_a.set_ylabel('Chains (sorted)')
    ax_a.set_yticks([])
    ax_a.set_xlim(0, np.max(fv) * 1.05)
    n_full_ok = np.sum(fv < 2)
    n_seg_ok = np.sum(sv < 2)
    legend_elements_a = [
        Patch(facecolor='#CCCCCC', edgecolor='none', label='Full-chain'),
        Patch(facecolor='#2A9D8F', edgecolor='none', label='Segmented'),
    ]
    ax_a.legend(handles=legend_elements_a, fontsize=7, loc='upper right',
                title=f'<2Å: {n_full_ok}→{n_seg_ok}/{len(fv)} ({100*n_full_ok/len(fv):.0f}%→{100*n_seg_ok/len(fv):.0f}%)',
                title_fontsize=6)

    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_title('(b)', fontsize=9, loc='center')
    ax_b.set_xlabel('⟨E⟩')
    ax_b.set_ylabel('RMSD (Å)')
    ax_b.set_yscale('log')
    x_max_b = max(np.max(E_means) * 1.15, 0.25)
    ax_b.set_xlim(0, x_max_b)
    y_lo = max(0.1, np.min(np.concatenate([fv, sv])) * 0.7)
    y_hi = np.max(fv) * 1.5
    ax_b.set_ylim(y_lo, y_hi)
    ax_b.scatter(E_means, fv, s=12, facecolors='none', edgecolors='#BBBBBB',
                 linewidths=0.5, label='Full-chain', zorder=2)
    ax_b.scatter(E_means, sv, s=22, c='#2A9D8F', marker='^',
                 edgecolors='none', alpha=0.85, label='Segmented', zorder=4)
    for i in range(len(fv)):
        delta = fv[i] - sv[i]
        if delta > 1.0:
            ax_b.annotate('', xy=(E_means[i], sv[i]),
                         xytext=(E_means[i], fv[i]),
                         arrowprops=dict(arrowstyle='->', color='#CCCCCC',
                                        lw=0.4, shrinkA=1, shrinkB=1),
                         zorder=1)
        elif delta > 0.3:
            ax_b.plot([E_means[i], E_means[i]], [fv[i], sv[i]],
                     color='#DDDDDD', lw=0.3, zorder=1)
    ax_b.axhline(2.0, color='k', ls='--', lw=0.8, alpha=0.6)
    ax_b.axvline(0.10, color='#E63946', ls=':', lw=0.8, alpha=0.6)
    ax_b.axvline(0.20, color='#E63946', ls='--', lw=0.8, alpha=0.6)
    ax_b.text(0.105, y_hi * 0.85, 'E=0.10', fontsize=6, color='#E63946',
              va='top', ha='left')
    ax_b.text(0.205, y_hi * 0.85, 'E=0.20', fontsize=6, color='#E63946',
              va='top', ha='left')
    core3_colors_b = {'2MLT': '#E63946', '2MAG': '#E76F51', '2K6O': '#264653'}
    core3_offsets_b = {'2MLT': (-8, 0), '2MAG': (6, 0), '2K6O': (6, 0)}
    core3_ha_b = {'2MLT': 'right', '2MAG': 'left', '2K6O': 'left'}
    for i, rec in enumerate(recs_valid):
        if rec['pdb_id'] in core3_names:
            c = core3_colors_b[rec['pdb_id']]
            ax_b.scatter(E_means[i], sv[i], s=100, marker='*',
                        c=c, edgecolors='k', linewidths=0.4, zorder=10)
            ofs = core3_offsets_b[rec['pdb_id']]
            ha = core3_ha_b[rec['pdb_id']]
            ax_b.annotate(core3_names[rec['pdb_id']],
                         (E_means[i], sv[i]),
                         xytext=ofs, textcoords='offset points',
                         fontsize=6, fontweight='bold', color=c,
                         ha=ha, va='center', zorder=11)
    ax_b.text(x_max_b * 0.98, 2.15, '2 Å', fontsize=6, ha='right', va='bottom',
              color='gray')
    ax_b.legend(fontsize=7, loc='upper left')

    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.set_title('(c)', fontsize=9, loc='center')
    ll37_rec = None
    ll37_seg = None
    ll37_full = None
    for i, rec in enumerate(records):
        if rec['pdb_id'] == '2K6O':
            ll37_rec = rec
            ll37_full = full_rmsds[i]
            ll37_seg = seg_results[i]
            break
    if ll37_rec is not None:
        E_prof = ll37_rec['E_profile']
        n_E = len(E_prof)
        x_E = np.arange(n_E)
        colors_E = ['#E63946' if e > 0.10 else '#2A9D8F' for e in E_prof]
        ax_c.bar(x_E, E_prof, width=1.0, color=colors_E, edgecolor='none', alpha=0.7)
        ax_c.axhline(0.10, color='k', ls='--', lw=0.8, alpha=0.6)
        ax_c.text(n_E * 0.95, 0.08, 'cut threshold', fontsize=6, va='top', ha='right', color='gray')
        if ll37_seg and ll37_seg['segments']:
            for j, (s, e) in enumerate(ll37_seg['segments']):
                e_start = max(0, s)
                e_end = min(n_E, e - 2)
                if e_start < e_end:
                    seg_rmsd = ll37_seg['seg_rmsds'][j] if j < len(ll37_seg['seg_rmsds']) else np.nan
                    ax_c.annotate(f'seg{j+1}: {seg_rmsd:.2f}Å',
                                 xy=((e_start + e_end) / 2, 0.12),
                                 fontsize=5.5, ha='center', va='bottom',
                                 color='#264653', fontweight='bold')
        ax_c.set_xlabel('Residue index (E[n])')
        ax_c.set_ylabel('Integrability error E')
        ax_c.set_xlim(-0.5, n_E - 0.5)
        ax_c.text(0.03, 0.95,
                  f'Full-chain: {ll37_full:.2f} Å\n'
                  f'Segmented: {ll37_seg["rmsd"]:.2f} Å\n'
                  f'{ll37_seg["n_segments"]} segments',
                  transform=ax_c.transAxes, fontsize=7, ha='left', va='top',
                  bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='gray', alpha=0.9))

    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_title('(d)', fontsize=9, loc='center')
    seg_success = sv < 2.0
    ax_d.axhline(0.40, color='gray', ls=':', lw=0.7, alpha=0.5)
    ax_d.axvline(0.10, color='#E63946', ls=':', lw=0.8, alpha=0.6)
    ax_d.axvline(0.20, color='#E63946', ls='--', lw=0.8, alpha=0.6)
    e_max = max(np.max(E_means) * 1.1, 0.35)
    t_max = max(np.max(tau_stds) * 1.1, 1.2)
    ax_d.fill_between([0, 0.10], 0, 0.40, alpha=0.08, color='#2A9D8F', zorder=0)
    ax_d.fill_between([0, 0.10], 0.40, t_max, alpha=0.06, color='#457B9D', zorder=0)
    ax_d.fill_between([0.10, 0.20], 0, t_max, alpha=0.06, color='#F4A261', zorder=0)
    ax_d.fill_between([0.20, e_max], 0, t_max, alpha=0.08, color='#E63946', zorder=0)
    ax_d.text(0.05, 0.20, 'A', fontsize=14, fontweight='bold', color='#2A9D8F',
              alpha=0.4, ha='center', va='center')
    ax_d.text(0.05, 0.60, 'B', fontsize=14, fontweight='bold', color='#457B9D',
              alpha=0.4, ha='center', va='center')
    ax_d.text(0.15, 0.50, 'C', fontsize=14, fontweight='bold', color='#F4A261',
              alpha=0.4, ha='center', va='center')
    e_d_x = min(0.25, e_max * 0.85)
    ax_d.text(e_d_x, 0.50, 'D', fontsize=14, fontweight='bold', color='#E63946',
              alpha=0.4, ha='center', va='center')
    core3_ids = set(core3_names.keys())
    core3_indices = set()
    for i, rec in enumerate(recs_valid):
        if rec['pdb_id'] in core3_ids:
            core3_indices.add(i)
    non_core3 = np.array([i not in core3_indices for i in range(len(recs_valid))])
    mask_success_nc = seg_success & non_core3
    mask_fail_nc = (~seg_success) & non_core3
    ax_d.scatter(E_means[mask_success_nc], tau_stds[mask_success_nc],
                 s=25, c='#2A9D8F', marker='o', edgecolors='k', linewidths=0.3,
                 label=f'RMSD<2Å ({np.sum(seg_success)})', zorder=4)
    ax_d.scatter(E_means[mask_fail_nc], tau_stds[mask_fail_nc],
                 s=35, c='#E63946', marker='X', edgecolors='k', linewidths=0.3,
                 label=f'RMSD≥2Å ({np.sum(~seg_success)})', zorder=4)
    core3_colors = {'2MLT': '#E63946', '2MAG': '#E76F51', '2K6O': '#264653'}
    core3_offsets_d = {'2MLT': (6, 6), '2MAG': (6, 0), '2K6O': (6, 0)}
    core3_va_d = {'2MLT': 'bottom', '2MAG': 'center', '2K6O': 'center'}
    for i, rec in enumerate(recs_valid):
        if rec['pdb_id'] in core3_names:
            c = core3_colors[rec['pdb_id']]
            ax_d.scatter(E_means[i], tau_stds[i], s=200, marker='*',
                        c='white', edgecolors='k', linewidths=0.6, zorder=14)
            ax_d.scatter(E_means[i], tau_stds[i], s=140, marker='*',
                        c=c, edgecolors='none', zorder=15)
            ofs = core3_offsets_d[rec['pdb_id']]
            va = core3_va_d[rec['pdb_id']]
            ax_d.annotate(core3_names[rec['pdb_id']],
                         (E_means[i], tau_stds[i]),
                         xytext=ofs, textcoords='offset points',
                         fontsize=6, fontweight='bold', color=c,
                         ha='left', va=va, zorder=16)
    zone_A = (E_means < 0.10) & (tau_stds < 0.40)
    zone_B = (E_means < 0.10) & (tau_stds >= 0.40)
    zone_C = (E_means >= 0.10) & (E_means < 0.20)
    zone_D = (E_means >= 0.20)
    zone_stats = []
    for zname, zmask in [('A', zone_A), ('B', zone_B), ('C', zone_C), ('D', zone_D)]:
        n_z = np.sum(zmask)
        if n_z > 0:
            rate = 100 * np.mean(seg_success[zmask])
            zone_stats.append(f'{zname}: {rate:.0f}% ({n_z})')
        else:
            zone_stats.append(f'{zname}: n/a (0)')
    ax_d.text(0.97, 0.05,
              '\n'.join(zone_stats),
              transform=ax_d.transAxes, fontsize=6.5, ha='right', va='bottom',
              family='monospace',
              bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='gray', alpha=0.8))
    ax_d.set_xlabel('⟨E⟩')
    ax_d.set_ylabel('τ_std (rad)')
    ax_d.set_xlim(0, e_max)
    ax_d.set_ylim(0, t_max)
    ax_d.legend(fontsize=7, loc='upper left')

    savefig(fig, 'fig3_prediction_boundary')
    return {
        'full_rmsds': fv, 'seg_rmsds': sv,
        'E_means': E_means, 'tau_stds': tau_stds,
        'n_full_ok': int(np.sum(fv < 2)), 'n_seg_ok': int(np.sum(sv < 2)),
    }

if __name__ == '__main__':
    plt.rcParams.update(STYLE)
    figure_3()