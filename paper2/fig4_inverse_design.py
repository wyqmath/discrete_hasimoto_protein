import numpy as np
import json, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from matplotlib.patches import Rectangle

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

def compute_E_decomposition(kappa, tau, bl):
    if bl is None or len(kappa) < 4 or len(tau) < 3:
        return np.array([]), np.array([]), np.array([])
    bp, bm = core.compute_beta(bl)
    E_actual, _ = core.integrability_error(kappa, tau, bp, bm)
    if len(E_actual) == 0:
        return np.array([]), np.array([]), np.array([])
    kappa_uniform = np.full_like(kappa, np.mean(kappa))
    E_tau_only, _ = core.integrability_error(kappa_uniform, tau, bp, bm)
    return E_actual, E_tau_only, E_actual - E_tau_only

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

def helix_geometry(kappa, tau, bl=3.8040, N_sample=30):
    coords = core.ideal_helix(N_sample, kappa0=kappa, tau0=tau, bl0=bl)
    dr = np.diff(coords, axis=0)
    t = dr / np.linalg.norm(dr, axis=1, keepdims=True)
    axis = coords[-1] - coords[0]
    axis_len = np.linalg.norm(axis)
    if axis_len < 1e-10:
        return {'R': np.inf, 'P': np.inf, 'n_per_turn': np.inf, 'rise': 0.0}
    axis = axis / axis_len
    rises = np.dot(dr, axis)
    rise = np.mean(rises)
    t_perp = t - np.outer(np.dot(t, axis), axis)
    norms = np.linalg.norm(t_perp, axis=1, keepdims=True)
    norms = np.where(norms < 1e-10, 1e-10, norms)
    t_perp = t_perp / norms
    angles = []
    for i in range(len(t_perp) - 1):
        cos_a = np.clip(np.dot(t_perp[i], t_perp[i+1]), -1, 1)
        angles.append(np.arccos(cos_a))
    mean_angle = np.mean(angles) if angles else 0.0
    n_per_turn = 2 * np.pi / mean_angle if mean_angle > 1e-10 else np.inf
    P = n_per_turn * rise if np.isfinite(n_per_turn) else np.inf
    center = coords[0]
    vecs = coords - center
    proj_along = np.outer(np.dot(vecs, axis), axis)
    perp_vecs = vecs - proj_along
    R = np.mean(np.linalg.norm(perp_vecs[1:], axis=1))
    return {'R': R, 'P': P, 'n_per_turn': n_per_turn, 'rise': rise}

def savefig(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(f'{FIG_DIR}/{name}.png', dpi=600)
    print(f"  → {FIG_DIR}/{name}.png (DPI=600) saved")

def figure_4():
    print("\n[Figure 4] Inverse Design Parameter Space + Uniform Helical Reconstruction Quality")

    recs = load_helical_dataset()
    print(f"  Loaded {len(recs)} chains")

    print("  Scanning (kappa, tau) parameter space...")
    kappa_range = np.linspace(1.2, 1.8, 50)
    tau_range = np.linspace(0.3, 1.6, 50)
    npt_map = np.zeros((len(kappa_range), len(tau_range)))
    R_map = np.zeros_like(npt_map)

    for i, k in enumerate(kappa_range):
        for j, t in enumerate(tau_range):
            geo = helix_geometry(k, t)
            npt_map[i, j] = geo['n_per_turn']
            R_map[i, j] = geo['R']

    rama_data = np.load('ramachandran_kappa_tau.npz')
    k_rama = rama_data['kappa_map'].flatten()
    t_rama = rama_data['tau_map'].flatten()
    dk, dt = 0.05, 0.10
    accessible = np.zeros_like(npt_map, dtype=bool)
    for i, k in enumerate(kappa_range):
        for j, t in enumerate(tau_range):
            mask = (np.abs(k_rama - k) < dk) & (
                (np.abs(t_rama - t) < dt) | (np.abs(t_rama + t) < dt))
            accessible[i, j] = np.sum(mask) > 0

    known_helices = {
        'α-helix': {'kappa': 1.54, 'tau': 0.90, 'n_exp': 3.6},
        '3₁₀':    {'kappa': 1.66, 'tau': 1.49, 'n_exp': 3.0},
        'π-helix': {'kappa': 1.42, 'tau': 0.51, 'n_exp': 4.4},
    }

    k_means = np.array([r['kappa_mean'] for r in recs])
    t_means = np.array([r['tau_mean'] for r in recs])
    E_means = np.array([r['E_mean'] for r in recs])
    t_stds = np.array([r['tau_std'] for r in recs])
    k_stds = np.array([r['kappa_std'] for r in recs])

    zone_A = (E_means < 0.10) & (t_stds < 0.40)
    zone_B = (E_means < 0.10) & (t_stds >= 0.40)
    zone_C = (E_means >= 0.10) & (E_means < 0.20)
    zone_D = (E_means >= 0.20)

    print("  Computing uniform helix reconstruction RMSD...")
    recon_rmsds = np.array([predict_full_chain(r) for r in recs])

    print("  Computing tau contribution decomposition...")
    E_actual_list = []
    E_tau_only_list = []
    for rec in recs:
        E_actual, E_tau, E_kappa = compute_E_decomposition(
            rec['kappa'], rec['tau'], rec['bl'])
        if len(E_actual) == 0 or np.mean(E_actual) < 1e-10:
            E_actual_list.append(np.nan)
            E_tau_only_list.append(np.nan)
            continue
        E_actual_list.append(np.mean(E_actual))
        E_tau_only_list.append(np.mean(E_tau))

    E_actual_arr = np.array(E_actual_list)
    E_tau_only_arr = np.array(E_tau_only_list)
    valid_tau = ~np.isnan(E_actual_arr) & ~np.isnan(E_tau_only_arr) & (E_actual_arr > 1e-10)
    tau_frac = np.where(valid_tau, E_tau_only_arr / E_actual_arr * 100, np.nan)

    fig = plt.figure(figsize=(7.2, 6.8))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.35,
                           left=0.09, right=0.96, top=0.95, bottom=0.07)

    K, T = np.meshgrid(kappa_range, tau_range, indexing='ij')

    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_title('(a)', fontsize=9, loc='center')

    npt_clipped = np.clip(npt_map, 2.5, 6.0)
    c = ax_a.contourf(K, T, npt_clipped, levels=np.linspace(2.5, 6.0, 15),
                       cmap='viridis', alpha=0.85)
    cb = plt.colorbar(c, ax=ax_a, label='Residues per turn', shrink=0.9)
    cb.ax.tick_params(labelsize=7)

    inacc = ~accessible
    if np.any(inacc):
        ax_a.contourf(K, T, inacc.astype(float), levels=[0.5, 1.5],
                       colors=['gray'], alpha=0.35, hatches=['///'])

    markers_kh = {'α-helix': ('*', '#E63946', 14), '3₁₀': ('D', '#F4A261', 9),
                  'π-helix': ('s', '#2A9D8F', 9)}
    label_offsets = {'3₁₀': (-8, -3), 'α-helix': (8, -3), 'π-helix': (8, -3)}
    label_ha = {'3₁₀': 'right', 'α-helix': 'left', 'π-helix': 'left'}
    for name, params in known_helices.items():
        mk, mc, ms = markers_kh[name]
        ax_a.plot(params['kappa'], params['tau'], marker=mk, color=mc, markersize=ms,
                  markeredgecolor='white', markeredgewidth=0.8, zorder=5)
        ax_a.annotate(f"{name}\n({params['n_exp']}/turn)",
                      (params['kappa'], params['tau']),
                      xytext=label_offsets[name], textcoords='offset points',
                      fontsize=6.5, fontweight='bold', color=mc, ha=label_ha[name],
                      bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.7))

    ax_a.add_patch(Rectangle((1.45, 0.70), 0.20, 0.40,
                              linewidth=1.5, edgecolor='#2A9D8F', facecolor='none',
                              linestyle='--', zorder=4))
    ax_a.text(1.46, 1.12, 'Design Region', fontsize=6, color='#2A9D8F',
              fontweight='bold', va='bottom')

    ax_a.set_xlabel(r'$\kappa$ (rad)')
    ax_a.set_ylabel(r'$\tau$ (rad)')
    ax_a.set_xlim(1.2, 1.8)
    ax_a.set_ylim(0.3, 1.6)

    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_title('(b)', fontsize=9, loc='center')
    zone_cfg = [
        ('Zone A (97%)', zone_A, '#2A9D8F', 'o'),
        ('Zone B (89%)', zone_B, '#457B9D', 's'),
        ('Zone C (78%)', zone_C, '#F4A261', '^'),
        ('Zone D (0%)',  zone_D, '#E63946', 'X'),
    ]
    for label, mask, color, marker in zone_cfg:
        if np.sum(mask) > 0:
            ax_b.scatter(k_means[mask], t_means[mask], c=color, marker=marker,
                         s=35, alpha=0.8, edgecolors='k', linewidths=0.4,
                         label=f'{label}: n={np.sum(mask)}', zorder=3)

    ax_b.add_patch(Rectangle((1.45, 0.70), 0.20, 0.40,
                              linewidth=1.5, edgecolor='#2A9D8F', facecolor='#2A9D8F',
                              alpha=0.08, linestyle='--', zorder=1))
    ax_b.text(1.455, 1.08, 'Optimal Design Region', fontsize=6.5, color='#2A9D8F',
              fontweight='bold', va='top', ha='left')

    core3 = {'2MLT': 'Melittin', '2MAG': 'Magainin-2', '2K6O': 'LL-37'}
    core3_colors = {'2MLT': '#E63946', '2MAG': '#E76F51', '2K6O': '#264653'}
    core3_offsets = {'2MLT': (-8, 0), '2MAG': (6, -6), '2K6O': (-8, 0)}
    core3_ha = {'2MLT': 'right', '2MAG': 'left', '2K6O': 'right'}
    for rec in recs:
        if rec['pdb_id'] in core3:
            c = core3_colors[rec['pdb_id']]
            ax_b.scatter(rec['kappa_mean'], rec['tau_mean'], s=200, marker='*',
                        c='white', edgecolors='k', linewidths=0.6, zorder=14)
            ax_b.scatter(rec['kappa_mean'], rec['tau_mean'], s=140, marker='*',
                        c=c, edgecolors='none', zorder=15)
            ofs = core3_offsets[rec['pdb_id']]
            ha = core3_ha[rec['pdb_id']]
            ax_b.annotate(core3[rec['pdb_id']],
                          (rec['kappa_mean'], rec['tau_mean']),
                          xytext=ofs, textcoords='offset points',
                          fontsize=6, fontweight='bold', color=c,
                          ha=ha, va='center', zorder=16)

    ax_b.set_xlabel(r'$\langle\kappa\rangle$ (rad)')
    ax_b.set_ylabel(r'$\langle\tau\rangle$ (rad)')
    ax_b.legend(fontsize=6.5, loc='upper right', framealpha=0.8)

    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.set_title('(c)', fontsize=9, loc='center')

    valid_r = ~np.isnan(recon_rmsds)
    for label, mask, color, marker in zone_cfg:
        m = mask & valid_r
        if np.sum(m) > 0:
            ax_c.scatter(E_means[m], recon_rmsds[m], c=color, marker=marker,
                         s=35, alpha=0.8, edgecolors='k', linewidths=0.4,
                         label=label.split(':')[0] if ':' in label else label, zorder=3)

    ax_c.axhline(2.0, color='k', ls='--', lw=0.8, alpha=0.6)
    ax_c.text(0.01, 2.1, '2 A threshold', fontsize=6.5, color='gray')
    ax_c.axvline(0.10, color='#E63946', ls=':', lw=0.8, alpha=0.5)
    ax_c.axvline(0.20, color='#E63946', ls='--', lw=0.8, alpha=0.5)
    
    za_rmsds = recon_rmsds[zone_A & valid_r]
    all_rmsds = recon_rmsds[valid_r]
    n_za_ok = np.sum(za_rmsds < 2) if len(za_rmsds) > 0 else 0
    n_all_ok = np.sum(all_rmsds < 2)

    ax_c.set_xlabel('⟨E⟩')
    ax_c.set_ylabel('Reconstruction RMSD (A)')
    handles, labels = ax_c.get_legend_handles_labels()
    stats_text = (f'All: med={np.median(all_rmsds):.2f}A, '
                  f'<2A: {n_all_ok}/{len(all_rmsds)}\n'
                  f'Zone A: med={np.median(za_rmsds):.2f}A, '
                  f'<2A: {n_za_ok}/{len(za_rmsds)}')
    leg = ax_c.legend(handles, labels, fontsize=6, loc='upper right', framealpha=0.8,
                      title=stats_text, title_fontsize=5.5)

    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.set_title('(d)', fontsize=9, loc='center')

    vm = valid_tau
    sc = ax_d.scatter(E_actual_arr[vm], E_tau_only_arr[vm],
                      c=tau_frac[vm], cmap='RdYlGn_r', vmin=60, vmax=120,
                      s=35, alpha=0.8, edgecolors='k', linewidths=0.4, zorder=3)
    cb2 = plt.colorbar(sc, ax=ax_d, label=r'$\tau$ contribution (%)', shrink=0.9)
    cb2.ax.tick_params(labelsize=7)

    e_lim = max(np.max(E_actual_arr[vm]), np.max(E_tau_only_arr[vm])) * 1.1
    ax_d.plot([0, e_lim], [0, e_lim], 'k--', lw=0.8, alpha=0.5, label=r'100% $\tau$')
    ax_d.set_xlim(0, e_lim)
    ax_d.set_ylim(0, e_lim)

    slope, intercept, r_val, _, _ = stats.linregress(E_actual_arr[vm], E_tau_only_arr[vm])
    x_fit = np.linspace(0, e_lim, 100)
    ax_d.plot(x_fit, slope * x_fit + intercept, color='#E63946', lw=1.0, alpha=0.7,
              label=f'Fit: slope={slope:.2f}, $R^2$={r_val**2:.3f}')

    med_frac = np.nanmedian(tau_frac[vm])
    ax_d.text(0.03, 0.97,
              r'$\tau$ contribution:' + '\n'
              f'  median = {med_frac:.1f}%\n'
              r'  ($\kappa$ uniform assumption)' + '\n'
              r'  $\kappa$ indep. contrib. ' + f'≈ {100-med_frac:.1f}%',
              transform=ax_d.transAxes, fontsize=6.5, ha='left', va='top',
              bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='gray', alpha=0.8))

    ax_d.set_xlabel(r'$\langle E\rangle$ (actual)')
    ax_d.set_ylabel(r'$\langle E\rangle$ ($\tau$-only, $\kappa$ uniform)')
    ax_d.legend(fontsize=6.5, loc='lower right', framealpha=0.8)

    savefig(fig, 'fig4_inverse_design')

    print(f"\n  Parameter space: {np.sum(accessible)}/{accessible.size} accessible "
          f"({100*np.sum(accessible)/accessible.size:.1f}%)")
    print(f"  Uniform helix reconstruction: median={np.median(all_rmsds):.2f}A, "
          f"<2A={n_all_ok}/{len(all_rmsds)}({100*n_all_ok/len(all_rmsds):.0f}%)")
    print(f"  Zone A reconstruction: median={np.median(za_rmsds):.2f}A, "
          f"<2A={n_za_ok}/{len(za_rmsds)}({100*n_za_ok/len(za_rmsds):.0f}%)")
    print(f"  tau contribution (kappa uniform assumption): median={med_frac:.1f}%")
    print(f"  tau-only regression: slope={slope:.3f}, R^2={r_val**2:.3f}")

    return {
        'recon_rmsds': recon_rmsds,
        'tau_frac_median': med_frac,
        'slope': slope, 'R2': r_val**2,
        'n_accessible': int(np.sum(accessible)),
    }

if __name__ == '__main__':
    plt.rcParams.update(STYLE)
    figure_4()