import numpy as np
import json, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LogNorm
import matplotlib.gridspec as gridspec
from scipy import stats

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

REGION_COLORS = {
     'αR': '#E63946', 'αL': '#457B9D', '310': '#F4A261', 'π': '#2A9D8F',
     'β': '#264653', 'PII': '#A8DADC', 'C7eq': '#E9C46A', 'C7ax': '#606C38',
}

CONFORMATIONS = {
     'αR': (-57, -47), 'αL': (57, 47), '310': (-49, -26), 'π': (-57, -70),
     'β': (-119, 113), 'PII': (-75, 145), 'C7eq': (-82, 77), 'C7ax': (73, -53),
}

REGIONS = {
     'αR': {'phi': (-100, -30), 'psi': (-80, -10)},
     'αL': {'phi': (30, 100),   'psi': (10, 80)},
     'β':  {'phi': (-180, -100),'psi': (80, 180)},
     'PII':{'phi': (-100, -50), 'psi': (100, 180)},
}


def load_ramachandran():
     data = np.load('ramachandran_kappa_tau.npz')
     return data['phi_vals'], data['psi_vals'], data['kappa_map'], data['tau_map']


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


def compute_jacobian(phi_vals, psi_vals, kappa_map, tau_map):
     dphi = np.radians(phi_vals[1] - phi_vals[0])
     dpsi = np.radians(psi_vals[1] - psi_vals[0])
     n = len(phi_vals)
     det_J = np.full((n, n), np.nan)
     cond_J = np.full((n, n), np.nan)
     for i in range(1, n - 1):
         for j in range(1, n - 1):
             dk_dphi = (kappa_map[i+1, j] - kappa_map[i-1, j]) / (2 * dphi)
             dk_dpsi = (kappa_map[i, j+1] - kappa_map[i, j-1]) / (2 * dpsi)
             dt_dphi = (tau_map[i+1, j] - tau_map[i-1, j]) / (2 * dphi)
             dt_dpsi = (tau_map[i, j+1] - tau_map[i, j-1]) / (2 * dpsi)
             J_mat = np.array([[dk_dphi, dk_dpsi], [dt_dphi, dt_dpsi]])
             det_J[i, j] = np.linalg.det(J_mat)
             sv = np.linalg.svd(J_mat, compute_uv=False)
             cond_J[i, j] = sv[0] / sv[-1] if sv[-1] > 1e-15 else 1e6
     return det_J, cond_J


def classify_ramachandran_point(phi, psi):
     for name, bounds in REGIONS.items():
         pr, ps = bounds['phi'], bounds['psi']
         if pr[0] <= phi <= pr[1] and ps[0] <= psi <= ps[1]:
             return name
     return 'other'


def savefig(fig, name):
     os.makedirs(FIG_DIR, exist_ok=True)
     fig.savefig(f'{FIG_DIR}/{name}.png', dpi=600)
     plt.close(fig)
     print(f"  → {FIG_DIR}/{name}.png (DPI=600) saved")


def figure_1():
    print("=" * 70)
    print("Figure 1: The Hasimoto-Ramachandran Diagram")
    print("=" * 70)

    phi_vals, psi_vals, kappa_map, tau_map = load_ramachandran()
    records = load_helical_dataset()

    tau_map = -tau_map

    det_J, cond_J = compute_jacobian(phi_vals, psi_vals, kappa_map, tau_map)

    n = len(phi_vals)
    region_map = np.empty((n, n), dtype='U5')
    for i in range(n):
        for j in range(n):
            region_map[i, j] = classify_ramachandran_point(phi_vals[i], psi_vals[j])

    fig = plt.figure(figsize=(7.2, 6.8))
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.35,
                           left=0.08, right=0.95, top=0.95, bottom=0.06)

    OFFSETS_AB = {
        'αR':   (-8, 0),  'αL':  (6, 0),   '310': (6, 0),
        'π':    (6, 0),    'β':   (6, 0),    'PII': (6, 0),
        'C7eq': (6, 0),    'C7ax': (6, 0),
    }
    OFFSETS_B = dict(OFFSETS_AB, **{'β': (-8, 0)})
    OFFSETS_D = {
        'αR':   (-8, 0),  'αL':  (6, 0),    '310': (6, 0),
        'π':    (6, 0),    'β':   (6, 0),     'PII': (6, 0),
        'C7eq': (6, 0),    'C7ax': (6, 0),
    }

    DISPLAY_NAMES = {'310': r'$3_{10}$'}

    def mark_conformations(ax, offsets=None, skip=None):
        if offsets is None:
            offsets = OFFSETS_AB
        for name, (phi, psi) in CONFORMATIONS.items():
            if skip and name in skip:
                continue
            color = REGION_COLORS.get(name, 'k')
            ax.plot(phi, psi, 'o', color=color, ms=5, mec='k', mew=0.5, zorder=5)
            dx, dy = offsets.get(name, (6, -2))
            ha = 'right' if dx < 0 else 'left'
            label = DISPLAY_NAMES.get(name, name)
            ax.annotate(label, (phi, psi), xytext=(dx, dy),
                       textcoords='offset points', fontsize=7,
                       color=color, fontweight='bold', ha=ha, va='center')

    ax_a = fig.add_subplot(gs[0, 0])
    im_a = ax_a.pcolormesh(phi_vals, psi_vals, kappa_map.T,
                           cmap='viridis', shading='auto',
                           vmin=0.5, vmax=1.9)
    cb_a = plt.colorbar(im_a, ax=ax_a, shrink=0.85, pad=0.02)
    cb_a.set_label('κ (rad)', fontsize=8)
    mark_conformations(ax_a)
    ax_a.set_xlabel('φ (°)')
    ax_a.set_ylabel('ψ (°)')
    ax_a.set_title('(a)', fontsize=10, loc='center')
    ax_a.set_xlim(-180, 180)
    ax_a.set_ylim(-180, 180)
    ax_a.set_aspect('equal')

    ax_b = fig.add_subplot(gs[0, 1])
    im_b = ax_b.pcolormesh(phi_vals, psi_vals, tau_map.T,
                           cmap='RdBu_r', shading='auto',
                           norm=TwoSlopeNorm(vcenter=0, vmin=-3.2, vmax=3.2))
    cb_b = plt.colorbar(im_b, ax=ax_b, shrink=0.85, pad=0.02)
    cb_b.set_label('τ (rad)', fontsize=8)
    mark_conformations(ax_b, offsets=OFFSETS_B)
    ax_b.set_xlabel('φ (°)')
    ax_b.set_ylabel('ψ (°)')
    ax_b.set_title('(b)', fontsize=10, loc='center')
    ax_b.set_xlim(-180, 180)
    ax_b.set_ylim(-180, 180)
    ax_b.set_aspect('equal')

    ax_c = fig.add_subplot(gs[1, 0])

    k_flat = kappa_map.flatten()
    t_flat = tau_map.flatten()
    ax_c.plot(k_flat, t_flat, '.', color='#E0E0E0', ms=0.5, alpha=0.3, zorder=1)

    for region_name, color in [('αR', REGION_COLORS['αR']),
                                ('αL', REGION_COLORS['αL']),
                                ('β', REGION_COLORS['β']),
                                ('PII', REGION_COLORS['PII'])]:
        mask = (region_map == region_name)
        if np.any(mask):
            ax_c.plot(kappa_map[mask], tau_map[mask], '.',
                     color=color, ms=1.5, alpha=0.6, label=region_name, zorder=2)

    k_means = np.array([r['kappa_mean'] for r in records])
    t_means = np.array([r['tau_mean'] for r in records])
    E_means = np.array([r['E_mean'] for r in records])
    sc = ax_c.scatter(k_means, t_means, c=E_means, cmap='hot_r', s=18,
                edgecolors='k', linewidths=0.4, zorder=4, vmin=0, vmax=0.25)
    cb_c = plt.colorbar(sc, ax=ax_c, shrink=0.6, pad=0.02, aspect=20)
    cb_c.set_label('$\\langle E \\rangle$', fontsize=8)

    ax_c.axhline(0, color='gray', ls=':', lw=0.6, alpha=0.5, zorder=0)

    conf_kt = {}
    for name, (phi, psi) in CONFORMATIONS.items():
        i_phi = np.argmin(np.abs(phi_vals - phi))
        i_psi = np.argmin(np.abs(psi_vals - psi))
        conf_kt[name] = (kappa_map[i_phi, i_psi], tau_map[i_phi, i_psi])

    OFFSETS_C = {
        'αR':   (-12, 5),   'αL':  (5, -8),   '310': (5, 4),
        'π':    (-10, 5),   'β':   (-8, -9),   'PII': (-12, -8),
        'C7eq': (5, -9),    'C7ax': (5, -8),
    }
    for name, (k, t) in conf_kt.items():
        color = REGION_COLORS.get(name, 'k')
        dx, dy = OFFSETS_C.get(name, (5, 5))
        label = DISPLAY_NAMES.get(name, name)
        ax_c.annotate(label, (k, t), xytext=(dx, dy), textcoords='offset points',
                     fontsize=7, color=color, fontweight='bold', zorder=6)

    core3 = {'Melittin': '2MLT_A', 'Magainin-2': '2MAG_A', 'LL-37': '2K6O_A'}
    core3_colors = {
        'Melittin':   '#E91E63',
        'Magainin-2': '#FF9800',
        'LL-37':      '#4CAF50',
    }
    core3_offsets = {
        'Melittin':    (8, -7),
        'Magainin-2':  (8, 0),
        'LL-37':       (8, -7),
    }
    for label, key in core3.items():
        clr = core3_colors[label]
        for r in records:
            if r['name'] == key:
                kk, tt = r['kappa_mean'], r['tau_mean']
                ax_c.scatter(kk, tt, marker='*', s=80, c=clr,
                             edgecolors='k', linewidths=0.3, zorder=5)
                dx, dy = core3_offsets[label]
                ax_c.annotate(label, (kk, tt), xytext=(dx, dy),
                              textcoords='offset points',
                              fontsize=5.5, fontstyle='italic', color=clr,
                              fontweight='bold', zorder=6)
                break

    ax_c.set_xlabel('κ (rad)')
    ax_c.set_ylabel('τ (rad)')
    ax_c.set_title('(c)', fontsize=10, loc='center')
    ax_c.legend(loc='lower left', fontsize=7, markerscale=3, framealpha=0.8)
    ax_c.set_xlim(0.4, 2.0)
    ax_c.set_ylim(-3.5, 3.5)

    ax_d = fig.add_subplot(gs[1, 1])
    abs_det = np.abs(det_J.T)
    abs_det_clipped = np.clip(abs_det, 1e-3, None)
    im_d = ax_d.pcolormesh(phi_vals, psi_vals, abs_det_clipped,
                           cmap='magma', shading='auto',
                           norm=LogNorm(vmin=0.01, vmax=5.0))
    cb_d = plt.colorbar(im_d, ax=ax_d, shrink=0.85, pad=0.02)
    cb_d.set_label('|det J|', fontsize=8)

    from matplotlib import contour as mcontour
    ax_d.contour(phi_vals, psi_vals, abs_det,
                levels=[0.1], colors='cyan', linewidths=0.8,
                linestyles='--')

    mark_conformations(ax_d, offsets=OFFSETS_D)
    ax_d.set_xlabel('φ (°)')
    ax_d.set_ylabel('ψ (°)')
    ax_d.set_title('(d)', fontsize=10, loc='center')
    ax_d.set_xlim(-180, 180)
    ax_d.set_ylim(-180, 180)
    ax_d.set_aspect('equal')

    savefig(fig, 'fig1_hasimoto_ramachandran')

    print(f"\n  κ range: [{kappa_map.min():.3f}, {kappa_map.max():.3f}] rad")
    print(f"  τ range: [{tau_map.min():.3f}, {tau_map.max():.3f}] rad")
    frac_low_J = np.nansum(np.abs(det_J) < 0.1) / np.sum(~np.isnan(det_J))
    print(f"  |J| < 0.1 fraction: {frac_low_J:.1%}")
    print(f"  50 chains: κ_mean={np.mean(k_means):.3f}±{np.std(k_means):.3f}, "
          f"τ_mean={np.mean(t_means):.3f}±{np.std(t_means):.3f}")
    print(f"  E_mean range: [{E_means.min():.3f}, {E_means.max():.3f}], "
          f"median={np.median(E_means):.3f}")

    from scipy.spatial import cKDTree
    beta_m = (region_map == 'β')
    pii_m = (region_map == 'PII')
    k_beta, t_beta = kappa_map[beta_m], tau_map[beta_m]
    k_pii, t_pii = kappa_map[pii_m], tau_map[pii_m]
    k_ov_lo = max(k_beta.min(), k_pii.min())
    k_ov_hi = min(k_beta.max(), k_pii.max())
    kappa_ov = max(0, k_ov_hi - k_ov_lo) / (k_pii.max() - k_pii.min())
    tree_b = cKDTree(np.column_stack([k_beta, t_beta]))
    dists, _ = tree_b.query(np.column_stack([k_pii, t_pii]))
    print(f"\n  β-PII overlap:")
    print(f"    κ-range overlap: {kappa_ov:.1%}")
    print(f"    nearest-neighbor median: {np.median(dists):.3f} rad")
    print(f"    PII pts with β neighbor < 0.10: {np.mean(dists < 0.10):.1%}")
    print(f"    PII pts with β neighbor < 0.30: {np.mean(dists < 0.30):.1%}")


if __name__ == '__main__':
    plt.rcParams.update(STYLE)
    figure_1()