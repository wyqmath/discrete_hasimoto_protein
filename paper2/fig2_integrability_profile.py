import numpy as np
import json, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module
core = import_module('00_core_math')
build = import_module('01_build_peptides')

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


def compute_integrability_map():
    N = 10; mid = N // 2
    phi_aR, psi_aR = np.radians(-57.0), np.radians(-47.0)
    step = 5
    phi_range = np.arange(-180, 180, step)
    psi_range = np.arange(-180, 180, step)
    E_map = np.full((len(phi_range), len(psi_range)), np.nan)
    for i, phi_d in enumerate(phi_range):
        for j, psi_d in enumerate(psi_range):
            phi_list = [phi_aR] * N; psi_list = [psi_aR] * N
            phi_list[mid] = np.radians(phi_d); psi_list[mid] = np.radians(psi_d)
            ca = build.get_ca_coords(phi_list, psi_list)
            ha = core.full_analysis(ca)
            if 'E' in ha and len(ha['E']) > 0:
                E_map[i, j] = np.max(ha['E'])
    return E_map, phi_range, psi_range


def savefig(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(f'{FIG_DIR}/{name}.png', dpi=600)
    print(f"  → {FIG_DIR}/{name}.png (DPI=600) saved")


def figure_2():
    print("\n[Figure 2] Integrability error E[n] profile + τ contribution decomposition")

    records = load_helical_dataset()
    print(f"  Loaded {len(records)} chains")

    core3_ids = {'2MLT': 'Melittin', '2MAG': 'Magainin-2', '2K6O': 'LL-37'}
    core3 = {}
    for rec in records:
        if rec['pdb_id'] in core3_ids:
            core3[core3_ids[rec['pdb_id']]] = rec

    tau_fracs = []
    kappa_fracs = []
    E_means = []
    tau_stds = []
    kappa_stds = []
    for rec in records:
        E_actual, E_tau, E_kappa = compute_E_decomposition(
            rec['kappa'], rec['tau'], rec['bl'])
        if len(E_actual) == 0 or np.mean(E_actual) < 1e-10:
            continue
        frac_tau = np.mean(E_tau) / np.mean(E_actual)
        frac_kappa = 1.0 - frac_tau
        tau_fracs.append(frac_tau)
        kappa_fracs.append(frac_kappa)
        E_means.append(rec['E_mean'])
        tau_stds.append(rec['tau_std'])
        kappa_stds.append(rec['kappa_std'])

    tau_fracs = np.array(tau_fracs)
    kappa_fracs = np.array(kappa_fracs)
    E_means = np.array(E_means)
    tau_stds = np.array(tau_stds)
    kappa_stds = np.array(kappa_stds)

    print("  Computing integrability tolerance map (5° step)...")
    E_map, phi_range, psi_range = compute_integrability_map()
    print(f"  Map complete: E_max range [{np.nanmin(E_map):.4f}, {np.nanmax(E_map):.4f}]")

    fig = plt.figure(figsize=(7.2, 6.8))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.35,
                           left=0.09, right=0.95, top=0.95, bottom=0.07)

    ax_a = fig.add_subplot(gs[0, 0])
    colors_core3 = {'Magainin-2': '#2A9D8F', 'Melittin': '#E63946', 'LL-37': '#264653'}
    for name in ['Magainin-2', 'Melittin', 'LL-37']:
        d = core3[name]
        E = d['E_profile']
        x = np.arange(len(E))
        ax_a.plot(x, E, '-', color=colors_core3[name], linewidth=1.0,
                  label=f"{name} (⟨E⟩={d['E_mean']:.3f})", alpha=0.9)
        high = E > 0.15
        if np.any(high):
            ax_a.scatter(x[high], E[high], s=15, color=colors_core3[name],
                         zorder=5, edgecolors='k', linewidths=0.3)

    ax_a.axhline(y=0.10, color='gray', linestyle='--', linewidth=0.6, alpha=0.7)
    ax_a.text(0.5, 0.105, 'E = 0.10', fontsize=7, color='gray', transform=ax_a.get_yaxis_transform())
    ax_a.set_xlabel('Residue index n')
    ax_a.set_ylabel('Integrability error E[n]')
    ax_a.set_title('(a)', fontsize=9, loc='center')
    ax_a.legend(fontsize=7, loc='upper right', framealpha=0.8)
    ax_a.set_ylim(-0.01, None)

    ax_b = fig.add_subplot(gs[0, 1])
    sort_idx = np.argsort(tau_fracs)[::-1]
    tf_plot = np.clip(tau_fracs[sort_idx], 0, 1)
    kf_plot = 1.0 - tf_plot
    x_bar = np.arange(len(tau_fracs))
    ax_b.bar(x_bar, tf_plot, color='#457B9D', alpha=0.85, label='τ contribution')
    ax_b.bar(x_bar, kf_plot, bottom=tf_plot,
             color='#E9C46A', alpha=0.85, label='κ contribution')
    ax_b.axhline(y=np.median(tau_fracs), color='#E63946', linestyle='--', linewidth=0.8)
    ax_b.text(len(tau_fracs) * 0.6, np.median(tau_fracs) + 0.014,
              f'τ median = {np.median(tau_fracs):.1%}', fontsize=7, color='#E63946')
    ax_b.set_xlabel('Chain (sorted by τ fraction)')
    ax_b.set_ylabel('Fractional contribution')
    ax_b.set_title('(b)', fontsize=9, loc='center')
    ax_b.legend(fontsize=7, loc='lower left', framealpha=0.8)
    ax_b.set_xlim(-0.5, len(tau_fracs) - 0.5)
    ax_b.set_ylim(0, 1.05)

    ax_c = fig.add_subplot(gs[1, 0])
    sc = ax_c.scatter(tau_stds, E_means, c=kappa_stds, cmap='YlOrRd',
                      s=30, alpha=0.8, edgecolors='k', linewidths=0.3,
                      vmin=0, vmax=max(kappa_stds) * 1.1)
    cbar = plt.colorbar(sc, ax=ax_c, shrink=0.8, pad=0.02)
    cbar.set_label('κ_std', fontsize=8)

    valid = ~(np.isnan(tau_stds) | np.isnan(E_means))
    slope, intercept, r_val, p_val, _ = stats.linregress(tau_stds[valid], E_means[valid])
    x_fit = np.linspace(0, max(tau_stds) * 1.1, 100)
    ax_c.plot(x_fit, slope * x_fit + intercept, 'k--', linewidth=0.8, alpha=0.7)
    ax_c.text(0.05, 0.92, f'r = {r_val:.3f}\nR² = {r_val**2:.3f}',
              transform=ax_c.transAxes, fontsize=8, verticalalignment='top',
              bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    for name in ['Magainin-2', 'Melittin', 'LL-37']:
        d = core3[name]
        c = colors_core3[name]
        ax_c.scatter(d['tau_std'], d['E_mean'], s=40, color=c,
                     edgecolors='k', linewidths=0.5, zorder=10)
        ax_c.annotate(name, (d['tau_std'], d['E_mean']),
                      fontsize=6, xytext=(8, 0), textcoords='offset points',
                      color=c, fontweight='bold', ha='left', va='center')

    ax_c.set_xlabel('τ_std (rad)')
    ax_c.set_ylabel('⟨E⟩')
    ax_c.set_title('(c)', fontsize=9, loc='center')
    ax_c.set_xlim(0, None)
    ax_c.set_ylim(0, None)

    ax_d = fig.add_subplot(gs[1, 1])
    im = ax_d.pcolormesh(phi_range, psi_range, E_map.T,
                         cmap='RdYlGn_r', vmin=0, vmax=0.5, shading='auto')
    cbar_d = plt.colorbar(im, ax=ax_d, shrink=0.8, pad=0.02)
    cbar_d.set_label('max E[n]', fontsize=8)

    confs_plot = {
        'αR':          ((-57, -47),  '#E63946', (8, 0)),
        r'$3_{10}$':   ((-49, -26),  '#F4A261', (8, 0)),
        'π':           ((-57, -70),  '#2A9D8F', (8, 0)),
        'β':           ((-119, 113), '#264653', (8, 0)),
        'PII':         ((-75, 145),  '#A8DADC', (8, 0)),
    }
    for name, ((phi_d, psi_d), color, (dx, dy)) in confs_plot.items():
        ax_d.plot(phi_d, psi_d, '*', color=color, markersize=7, mec='k', mew=0.4, zorder=6)
        ax_d.annotate(name, (phi_d, psi_d), fontsize=7, color=color,
                      xytext=(dx, dy), textcoords='offset points', fontweight='bold',
                      ha='left', va='center',
                      path_effects=[pe.withStroke(linewidth=2, foreground='white')])

    valid_map = ~np.isnan(E_map)
    if np.sum(valid_map) > 10:
        E_map_filled = np.where(np.isnan(E_map), 0.5, E_map)
        ax_d.contour(phi_range, psi_range, E_map_filled.T,
                     levels=[0.05, 0.10, 0.20], colors=['green', 'orange', 'red'],
                     linewidths=0.6, alpha=0.8)

    ax_d.set_xlabel('φ (°)')
    ax_d.set_ylabel('ψ (°)')
    ax_d.set_title('(d)', fontsize=9, loc='center')
    ax_d.set_xlim(-180, 180)
    ax_d.set_ylim(-180, 180)
    ax_d.set_aspect('equal')

    savefig(fig, 'fig2_integrability_profile')

    print(f"\n  τ contribution: median={np.median(tau_fracs):.1%}, "
          f"mean={np.mean(tau_fracs):.1%}")
    print(f"  κ contribution: median={np.median(kappa_fracs):.1%}")
    print(f"  E_mean vs tau_std: r={r_val:.3f}, R^2={r_val**2:.3f}")
    print(f"  Integrability map: E<0.05 = "
          f"{np.nansum(E_map < 0.05)/np.sum(~np.isnan(E_map))*100:.1f}%, "
          f"E<0.10 = {np.nansum(E_map < 0.10)/np.sum(~np.isnan(E_map))*100:.1f}%")


if __name__ == '__main__':
    plt.rcParams.update(STYLE)
    figure_2()