import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from collections import Counter

plt.rcParams.update({
    'font.size': 9, 'axes.labelsize': 10, 'axes.titlesize': 10,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 8, 'figure.dpi': 600,
    'font.family': 'sans-serif',
    'savefig.dpi': 600,
})

SCOP_COLORS = {'a': '#E74C3C', 'b': '#3498DB', 'c': '#2ECC71', 'd': '#F39C12'}
SCOP_NAMES  = {'a': 'all-α', 'b': 'all-β', 'c': 'α/β', 'd': 'α+β'}
SS_COLORS   = {'H': '#FF6B6B', 'E': '#4ECDC4', 'C': '#D5D8DC'}
OUT_DIR     = 'figures'

with open('results_all.json') as f:
    DATA = json.load(f)
os.makedirs(OUT_DIR, exist_ok=True)

def _find_by_pdb(pdb_id):
    for d in DATA:
        if d['pdb_id'] == pdb_id:
            return d
    return None

def pick_representatives():
    reps = {}
    reps['a'] = [_find_by_pdb('1PA7'), _find_by_pdb('2RH3')]
    reps['b'] = [_find_by_pdb('5SV5'), _find_by_pdb('1AYO')]
    reps['c'] = [_find_by_pdb('2B1L'), _find_by_pdb('1JBE')]
    reps['d'] = [_find_by_pdb('3CIP'), _find_by_pdb('2R4I')]
    return reps

def _plot_one_panel(ax, d, subtitle):
    vre = np.array(d['V_re'])
    vim = np.array(d['V_im'])
    ss  = d['ss']
    n   = len(vre)
    x   = np.arange(n)
    for i in range(min(n, len(ss) - 1)):
        c = SS_COLORS.get(ss[i + 1], SS_COLORS['C'])
        ax.axvspan(i - 0.5, i + 0.5, color=c, alpha=0.3, lw=0)
    ax.plot(x, vre, color='#2C3E50', lw=0.7, label='$V_{re}$')
    ax.plot(x, vim, color='#E74C3C', lw=0.7, alpha=0.7, label='$V_{im}$')
    ax.axhline(0, color='gray', lw=0.3, ls='--')
    ax.set_title(subtitle, fontsize=8)

def fig1():
    reps = pick_representatives()
    fig, axes = plt.subplots(2, 4, figsize=(12.0, 4.5))
    for col, cls in enumerate('abcd'):
        for row in range(2):
            ax = axes[row, col]
            d = reps[cls][row]
            sub = f"{d['pdb_id']} ({SCOP_NAMES[cls]}, N={d['N']})"
            _plot_one_panel(ax, d, sub)
            if col == 0:
                ax.set_ylabel('$V_{eff}$ (Å$^{-2}$)')
            if row == 1:
                ax.set_xlabel('Residue index')
            if row == 0 and col == 3:
                ax.legend(loc='upper right', framealpha=0.8, fontsize=7)
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=SS_COLORS['H'], alpha=0.35, label='Helix'),
                       Patch(facecolor=SS_COLORS['E'], alpha=0.35, label='Sheet'),
                       Patch(facecolor=SS_COLORS['C'], alpha=0.35, label='Coil')]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3,
               frameon=False, fontsize=8)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(f'{OUT_DIR}/fig1_profiles.png', bbox_inches='tight')
    print(f"  Fig 1 saved")
    return reps

def fig2():
    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    bins = np.linspace(0.82, 1.0, 30)
    for cls in 'abcd':
        vals = [d['geom_corr'] for d in DATA if d['scop_class'] == cls]
        ax.hist(vals, bins=bins, alpha=0.55, color=SCOP_COLORS[cls],
                label=f"{SCOP_NAMES[cls]} (n={len(vals)})", edgecolor='white', lw=0.3)
    ax.set_xlabel('corr($V_{re}^{\\beta(s)}$, $V_{re}^{\\beta=1}$)')
    ax.set_ylabel('Count')
    ax.legend(framealpha=0.8, loc='upper left')
    mean_c = np.mean([d['geom_corr'] for d in DATA])
    ax.axvline(mean_c, color='black', ls='--', lw=0.8)
    ax.text(mean_c - 0.005, ax.get_ylim()[1] * 0.9, f'mean={mean_c:.3f}',
            ha='right', fontsize=7)
    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/fig2_geom_dominance.png', bbox_inches='tight')
    print(f"  Fig 2 saved")

def fig3():
    fig, axes = plt.subplots(1, 4, figsize=(7.5, 3.0), sharey=True)
    for ax, cls in zip(axes, 'abcd'):
        sub = [d for d in DATA if d['scop_class'] == cls]
        h_vals = [d['disp_H'] for d in sub if d['disp_H'] is not None]
        e_vals = [d['disp_E'] for d in sub if d['disp_E'] is not None]
        c_vals = [d['disp_C'] for d in sub if d['disp_C'] is not None]
        bp = ax.boxplot([h_vals, e_vals, c_vals], tick_labels=['H', 'E', 'C'],
                        patch_artist=True, widths=0.6,
                        medianprops=dict(color='black', lw=1.2),
                        flierprops=dict(marker='.', markersize=2, alpha=0.4))
        colors = ['#FF6B6B', '#4ECDC4', '#95A5A6']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.set_title(f"{SCOP_NAMES[cls]}(n={len(sub)})", fontsize=9)
        ax.set_xlabel('SS type')
    axes[0].set_ylabel('Dispersion RMSE (°)')
    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/fig3_dispersion_boxplot.png', bbox_inches='tight')
    print(f"  Fig 3 saved")

def fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for cls in 'abcd':
        vals = [d['vim_vre_ratio'] for d in DATA if d['scop_class'] == cls]
        ax1.hist(vals, bins=25, alpha=0.5, color=SCOP_COLORS[cls],
                 label=SCOP_NAMES[cls], edgecolor='white', lw=0.3)
    mean_r = np.mean([d['vim_vre_ratio'] for d in DATA])
    ax1.axvline(mean_r, color='black', ls='--', lw=0.8)
    ax1.text(mean_r + 0.005, ax1.get_ylim()[1] * 0.85, f'mean={mean_r:.2f}',
             fontsize=7)
    ax1.set_xlabel('$|V_{im}|/|V_{re}|$')
    ax1.set_ylabel('Count')
    ax1.set_title('(a)')
    ax1.legend(fontsize=7, framealpha=0.8)
    for cls in 'abcd':
        sub = [d for d in DATA if d['scop_class'] == cls]
        ax2.scatter([d['N'] for d in sub], [d['vre_rmsd'] for d in sub],
                    s=8, alpha=0.5, color=SCOP_COLORS[cls], label=SCOP_NAMES[cls])
    ax2.set_xlabel('Chain length (residues)')
    ax2.set_ylabel('$V_{re}$-only RMSD (Å)')
    ax2.set_title('(b)')
    ax2.legend(fontsize=7, framealpha=0.8, markerscale=2)
    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/fig4_vim_rmsd.png', bbox_inches='tight')
    print(f"  Fig 4 saved")

def table1(reps):
    print()
    header = '  PDB     Class    N       err     Vim/Vre   corr   H(d)   E(d)   C(d)  RMSD(A)'
    print(header)
    print('  ' + '-' * (len(header) - 2))
    for cls in 'abcd':
        for d in reps[cls]:
            dh = f"{d['disp_H']:.1f}" if d['disp_H'] else '-'
            de = f"{d['disp_E']:.1f}" if d['disp_E'] else '-'
            dc = f"{d['disp_C']:.1f}" if d['disp_C'] else '-'
            print(f"  {d['pdb_id']:<6s} {SCOP_NAMES[cls]:<8s}{d['N']:>3d}"
                  f"  {d['decomp_err']:.2e}  {d['vim_vre_ratio']:.3f}"
                  f"  {d['geom_corr']:.4f}{dh:>5s}{de:>5s}"
                  f"  {dc:>5s}{d['vre_rmsd']:.1f}")

def _load_scf(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    return [r for r in data if r.get('scf_best_rmsd') is not None]

def _plot_kappa_scatter(ax, ok, title):
    for cls in 'abcd':
        sub = [r for r in ok if r['scop_class'] == cls]
        kt = [r['k_mean_target'] for r in sub]
        kf = [r['scf_k_mean_final'] for r in sub]
        ax.scatter(kt, kf, s=6, alpha=0.45, color=SCOP_COLORS[cls],
                   label=f"{SCOP_NAMES[cls]}({len(sub)})")
    lims = [0.5, 2.8]
    ax.plot(lims, lims, 'k--', lw=0.7, alpha=0.4)
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel(r'$\langle\kappa\rangle_{target}$')
    ax.set_ylabel(r'$\langle\kappa\rangle_{SCF}$')
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=5.5, framealpha=0.7, markerscale=1.5, loc='upper left')
    ax.set_aspect('equal')

def _plot_rmsd_hist(ax, ok, title):
    bins = np.linspace(5, 26, 25)
    for cls in 'abcd':
        vals = [r['scf_best_rmsd'] for r in ok if r['scop_class'] == cls]
        ax.hist(vals, bins=bins, alpha=0.5, color=SCOP_COLORS[cls],
                label=SCOP_NAMES[cls], edgecolor='white', lw=0.3)
    m = np.mean([r['scf_best_rmsd'] for r in ok])
    ax.axvline(m, color='black', ls='--', lw=0.7)
    ax.text(m + 0.3, ax.get_ylim()[1] * 0.85, f'mean={m:.1f}Å', fontsize=6)
    ax.set_xlabel('Best RMSD (Å)')
    ax.set_ylabel('Count')
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=5.5, framealpha=0.7)

def _plot_tau_corr_hist(ax, ok, title):
    bins = np.linspace(-0.5, 0.5, 30)
    for cls in 'abcd':
        vals = [r['scf_tau_corr'] for r in ok
                if r['scop_class'] == cls and r.get('scf_tau_corr') is not None]
        if vals:
            ax.hist(vals, bins=bins, alpha=0.5, color=SCOP_COLORS[cls],
                    label=SCOP_NAMES[cls], edgecolor='white', lw=0.3)
    all_tc = [r['scf_tau_corr'] for r in ok if r.get('scf_tau_corr') is not None]
    if all_tc:
        m = np.mean(all_tc)
        ax.axvline(m, color='black', ls='--', lw=0.7)
        ax.text(m + 0.02, ax.get_ylim()[1] * 0.85, f'mean={m:.3f}', fontsize=6)
    ax.axvline(0, color='gray', ls=':', lw=0.5)
    ax.set_xlabel(r'$\rho(\tau_{SCF}, \tau_{native})$')
    ax.set_ylabel('Count')
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=5.5, framealpha=0.7)

def fig5():
    ok_no = _load_scf('scf_results_all.json')
    ok_hb = _load_scf('scf_hb_results_all.json')
    if not ok_no:
        print("  Fig 5 skipped (scf_results_all.json not found)")
        return
    n_cols = 3 if (ok_no and ok_no[0].get('scf_tau_corr') is not None) else 2
    has_hb = ok_hb is not None and len(ok_hb) > 0
    n_rows = 2 if has_hb else 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.5*n_cols, 3.0*n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :] if n_cols > 1 else np.array([[axes]])
    labels_r1 = ['(a)', '(b)', '(c)'] if n_cols == 3 else ['(a)', '(b)']
    _plot_kappa_scatter(axes[0, 0], ok_no, f'{labels_r1[0]} κ — no H-bond')
    _plot_rmsd_hist(axes[0, 1], ok_no, f'{labels_r1[1]} RMSD — no H-bond')
    if n_cols == 3:
        _plot_tau_corr_hist(axes[0, 2], ok_no, f'{labels_r1[2]} τ corr — no H-bond')
    if has_hb:
        labels_r2 = ['(d)', '(e)', '(f)'] if n_cols == 3 else ['(c)', '(d)']
        _plot_kappa_scatter(axes[1, 0], ok_hb, f'{labels_r2[0]} κ — with H-bond')
        _plot_rmsd_hist(axes[1, 1], ok_hb, f'{labels_r2[1]} RMSD — with H-bond')
        if n_cols == 3:
            _plot_tau_corr_hist(axes[1, 2], ok_hb, f'{labels_r2[2]} τ corr — with H-bond')
    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/fig5_scf_results.png', bbox_inches='tight')
    n_hb_str = f"+{len(ok_hb)}HB" if has_hb else ""
    print(f"  Fig 5 saved ({n_rows}x{n_cols}, N={len(ok_no)}{n_hb_str})")

def _compute_En(d):
    V_re = np.array(d['V_re'])
    tau_deg = np.array(d['tau_deg'])
    ss = d['ss']
    Lv = len(V_re)
    if Lv < 3:
        return None, None
    tau_rad = np.radians(tau_deg[1:Lv+1])
    E = np.abs(np.cos(tau_rad) - (1.0 + V_re / 2.0))
    n_ss = min(Lv, len(ss) - 1)
    ss_v = [ss[i+1] for i in range(n_ss)]
    E = E[:n_ss]
    labels = np.array([1 if s == 'H' else 0 for s in ss_v])
    return E, labels

def fig6():
    from sklearn.metrics import roc_curve, auc
    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    ax.plot([0, 1], [0, 1], 'k--', lw=0.6, alpha=0.4, label='Random')
    for cls in 'abcd':
        all_E, all_lab = [], []
        for d in DATA:
            if d['scop_class'] != cls:
                continue
            E, lab = _compute_En(d)
            if E is None or len(E) == 0:
                continue
            if lab.sum() == 0 or lab.sum() == len(lab):
                continue
            all_E.append(E)
            all_lab.append(lab)
        if not all_E:
            continue
        E_cat = np.concatenate(all_E)
        lab_cat = np.concatenate(all_lab)
        fpr, tpr, _ = roc_curve(lab_cat, -E_cat)
        roc_auc = auc(fpr, tpr)
        n_res = len(lab_cat)
        n_h = int(lab_cat.sum())
        ax.plot(fpr, tpr, color=SCOP_COLORS[cls], lw=1.5,
                label=f"{SCOP_NAMES[cls]} AUC={roc_auc:.3f} "
                      f"({n_h}H/{n_res})")
    all_E, all_lab = [], []
    for d in DATA:
        E, lab = _compute_En(d)
        if E is None or len(E) == 0:
            continue
        if lab.sum() == 0 or lab.sum() == len(lab):
            continue
        all_E.append(E)
        all_lab.append(lab)
    E_cat = np.concatenate(all_E)
    lab_cat = np.concatenate(all_lab)
    fpr, tpr, _ = roc_curve(lab_cat, -E_cat)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, color='black', lw=2.0, alpha=0.7,
            label=f"All AUC={roc_auc:.3f}(N={len(DATA)})")
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate (Helix)')
    ax.legend(fontsize=7, loc='lower right', framealpha=0.9)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_aspect('equal')
    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/fig6_roc_helix.png', bbox_inches='tight')
    print(f"  Fig 6 saved")

if __name__ == '__main__':
    print("Generating paper figures...")
    reps = fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    table1(reps)
    print(f"\nAll figures saved to {OUT_DIR}/")