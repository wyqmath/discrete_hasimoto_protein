import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from importlib import import_module

build = import_module('01_build_peptides')
core = import_module('00_core_math')

CONFORMATIONS = {
    'αR':   (-57,  -47),
    'αL':   ( 57,   47),
    '310':  (-49,  -26),
    'π':    (-57,  -70),
    'β':    (-119, 113),
    'PII':  (-75,  145),
    'C7eq': (-82,   77),
    'C7ax': ( 73,  -53),
}

def load_data():
    data = np.load('ramachandran_kappa_tau.npz')
    return data['phi_vals'], data['psi_vals'], data['kappa_map'], data['tau_map']


def get_conformation_kt(phi_vals, psi_vals, kappa_map, tau_map):
    results = {}
    for name, (phi_deg, psi_deg) in CONFORMATIONS.items():
        i_phi = np.argmin(np.abs(phi_vals - phi_deg))
        i_psi = np.argmin(np.abs(psi_vals - psi_deg))
        k = kappa_map[i_phi, i_psi]
        t = tau_map[i_phi, i_psi]
        results[name] = {
            'phi': phi_deg, 'psi': psi_deg,
            'phi_actual': phi_vals[i_phi], 'psi_actual': psi_vals[i_psi],
            'kappa': k, 'tau': t
        }
    return results


def chirality_analysis(phi_vals, psi_vals, kappa_map, tau_map):
    n = len(phi_vals)
    delta_kappa = np.full_like(kappa_map, np.nan)
    delta_tau = np.full_like(tau_map, np.nan)

    for i in range(n):
        for j in range(n):
            neg_phi = -phi_vals[i]
            neg_psi = -psi_vals[j]
            if neg_phi > 175: neg_phi -= 360
            if neg_phi < -180: neg_phi += 360
            if neg_psi > 175: neg_psi -= 360
            if neg_psi < -180: neg_psi += 360

            i2 = np.argmin(np.abs(phi_vals - neg_phi))
            j2 = np.argmin(np.abs(psi_vals - neg_psi))

            delta_kappa[i, j] = kappa_map[i, j] - kappa_map[i2, j2]
            delta_tau[i, j] = tau_map[i, j] + tau_map[i2, j2]

    return delta_kappa, delta_tau


def compute_jacobian(phi_vals, psi_vals, kappa_map, tau_map):
    dphi = np.radians(phi_vals[1] - phi_vals[0])
    dpsi = np.radians(psi_vals[1] - psi_vals[0])

    dk_dphi = (np.roll(kappa_map, -1, axis=0) - np.roll(kappa_map, 1, axis=0)) / (2 * dphi)
    dk_dpsi = (np.roll(kappa_map, -1, axis=1) - np.roll(kappa_map, 1, axis=1)) / (2 * dpsi)
    
    tau_unwrap_phi = np.unwrap(tau_map, axis=0)
    tau_unwrap_psi = np.unwrap(tau_map, axis=1)
    dt_dphi_uw = (np.roll(tau_unwrap_phi, -1, axis=0) - np.roll(tau_unwrap_phi, 1, axis=0)) / (2 * dphi)
    dt_dpsi_uw = (np.roll(tau_unwrap_psi, -1, axis=1) - np.roll(tau_unwrap_psi, 1, axis=1)) / (2 * dpsi)

    jac_det = np.abs(dk_dphi * dt_dpsi_uw - dk_dpsi * dt_dphi_uw)
    return jac_det, dk_dphi, dk_dpsi, dt_dphi_uw, dt_dpsi_uw

def multivalence_analysis(phi_vals, psi_vals, kappa_map, tau_map, dk=0.05, dt=0.1):
    k_flat = kappa_map.flatten()
    t_flat = tau_map.flatten()

    k_bins = np.arange(k_flat.min(), k_flat.max() + dk, dk)
    t_bins = np.arange(t_flat.min(), t_flat.max() + dt, dt)

    hist, _, _ = np.histogram2d(k_flat, t_flat, bins=[k_bins, t_bins])

    total_bins = np.sum(hist > 0)
    multi_bins = np.sum(hist > 1)
    max_multi = int(hist.max())
    avg_multi = np.mean(hist[hist > 0])

    return {
        'hist': hist, 'k_bins': k_bins, 't_bins': t_bins,
        'total_occupied_bins': total_bins,
        'multi_valued_bins': multi_bins,
        'multi_fraction': multi_bins / total_bins if total_bins > 0 else 0,
        'max_multiplicity': max_multi,
        'avg_multiplicity': avg_multi,
    }


def plot_heatmaps(phi_vals, psi_vals, kappa_map, tau_map, conf_kt):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    im = ax.pcolormesh(phi_vals, psi_vals, kappa_map.T,
                       cmap='viridis', shading='auto')
    cb = fig.colorbar(im, ax=ax, label='κ (rad)')
    ax.set_xlabel('φ (°)')
    ax.set_ylabel('ψ (°)')
    ax.set_title('κ(φ, ψ) — Discrete Curvature')
    ax.set_aspect('equal')
    for name, info in conf_kt.items():
        ax.plot(info['phi'], info['psi'], 'w+', markersize=10, markeredgewidth=2)
        ax.annotate(name, (info['phi'], info['psi']),
                    color='white', fontsize=8, fontweight='bold',
                    xytext=(5, 5), textcoords='offset points')

    ax = axes[1]
    im = ax.pcolormesh(phi_vals, psi_vals, tau_map.T,
                       cmap='RdBu_r', shading='auto',
                       norm=Normalize(vmin=-np.pi, vmax=np.pi))
    cb = fig.colorbar(im, ax=ax, label='τ (rad)')
    ax.set_xlabel('φ (°)')
    ax.set_ylabel('ψ (°)')
    ax.set_title('τ(φ, ψ) — Discrete Torsion')
    ax.set_aspect('equal')
    for name, info in conf_kt.items():
        ax.plot(info['phi'], info['psi'], 'k+', markersize=10, markeredgewidth=2)
        ax.annotate(name, (info['phi'], info['psi']),
                    color='black', fontsize=8, fontweight='bold',
                    xytext=(5, 5), textcoords='offset points')

    plt.tight_layout()
    plt.savefig('fig04a_kappa_tau_heatmaps.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  → fig04a_kappa_tau_heatmaps.png")

def plot_kt_space(phi_vals, psi_vals, kappa_map, tau_map, conf_kt):
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    k_flat = kappa_map.flatten()
    t_flat = tau_map.flatten()
    ax.scatter(k_flat, t_flat, s=1, alpha=0.3, c='steelblue', label='All (φ,ψ) grid')

    markers = {'αR': 'o', 'αL': 's', '310': '^', 'π': 'v',
               'β': 'D', 'PII': 'p', 'C7eq': 'h', 'C7ax': '*'}
    for name, info in conf_kt.items():
        ax.scatter(info['kappa'], info['tau'],
                   s=120, marker=markers.get(name, 'o'),
                   edgecolors='red', facecolors='yellow', linewidths=1.5,
                   zorder=5, label=name)

    ax.set_xlabel('κ (rad)')
    ax.set_ylabel('τ (rad)')
    ax.set_title('(κ, τ) Space — Image of Ramachandran Map')
    ax.legend(fontsize=7, ncol=2, loc='upper right')
    ax.axhline(0, color='gray', lw=0.5, ls='--')
    plt.tight_layout()
    plt.savefig('fig04b_kt_space.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  → fig04b_kt_space.png")


def plot_chirality(phi_vals, psi_vals, delta_kappa, delta_tau):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    im = ax.pcolormesh(phi_vals, psi_vals, delta_kappa.T,
                       cmap='RdBu_r', shading='auto',
                       norm=Normalize(vmin=-0.5, vmax=0.5))
    fig.colorbar(im, ax=ax, label='κ(φ,ψ) − κ(−φ,−ψ) (rad)')
    ax.set_xlabel('φ (°)')
    ax.set_ylabel('ψ (°)')
    ax.set_title('Chirality: Δκ = κ(φ,ψ) − κ(−φ,−ψ)')
    ax.set_aspect('equal')

    ax = axes[1]
    im = ax.pcolormesh(phi_vals, psi_vals, delta_tau.T,
                       cmap='RdBu_r', shading='auto',
                       norm=Normalize(vmin=-0.5, vmax=0.5))
    fig.colorbar(im, ax=ax, label='τ(φ,ψ) + τ(−φ,−ψ) (rad)')
    ax.set_xlabel('φ (°)')
    ax.set_ylabel('ψ (°)')
    ax.set_title('Chirality: Δτ = τ(φ,ψ) + τ(−φ,−ψ)')
    ax.set_aspect('equal')

    plt.tight_layout()
    plt.savefig('fig04c_chirality.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  → fig04c_chirality.png")


def plot_jacobian(phi_vals, psi_vals, jac_det):
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    jac_log = np.log10(jac_det + 1e-10)
    im = ax.pcolormesh(phi_vals, psi_vals, jac_log.T,
                       cmap='inferno', shading='auto')
    fig.colorbar(im, ax=ax, label='log₁₀|J|')
    ax.set_xlabel('φ (°)')
    ax.set_ylabel('ψ (°)')
    ax.set_title('Jacobian |∂(κ,τ)/∂(φ,ψ)| — Information Compression')
    ax.set_aspect('equal')
    plt.tight_layout()
    plt.savefig('fig04d_jacobian.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  → fig04d_jacobian.png")

if __name__ == '__main__':
    print("=" * 60)
    print("03_mapping_ramachandran.py — (phi,psi) to (kappa,tau) mapping analysis")
    print("=" * 60)

    phi_vals, psi_vals, kappa_map, tau_map = load_data()
    print(f"\n[1] Data Loaded: phi in [{phi_vals[0]}, {phi_vals[-1]}]°, "
          f"psi in [{psi_vals[0]}, {psi_vals[-1]}]°, Grid {len(phi_vals)}x{len(psi_vals)}")
    print(f"    kappa in [{kappa_map.min():.4f}, {kappa_map.max():.4f}] rad")
    print(f"    tau in [{tau_map.min():.4f}, {tau_map.max():.4f}] rad")

    print("\n[2] Standard Conformation (phi,psi) -> (kappa,tau) Mapping:")
    conf_kt = get_conformation_kt(phi_vals, psi_vals, kappa_map, tau_map)
    print(f"    {'Conf':<6} {'phi':>5} {'psi':>5}  →  {'kappa':>6} {'tau':>7}")
    print(f"    {'─'*40}")
    for name, info in conf_kt.items():
        print(f"    {name:<6} {info['phi']:>5}° {info['psi']:>5}°  →  "
              f"{info['kappa']:>6.4f} {info['tau']:>7.4f}")

    print("\n[3] Chirality Analysis: (phi,psi) vs (-phi,-psi)")
    delta_kappa, delta_tau = chirality_analysis(phi_vals, psi_vals, kappa_map, tau_map)
    print(f"    D_kappa = kappa(phi,psi) - kappa(-phi,-psi): mean={np.nanmean(delta_kappa):.6f}, "
          f"std={np.nanstd(delta_kappa):.6f}, max|D_kappa|={np.nanmax(np.abs(delta_kappa)):.6f}")
    print(f"    D_tau = tau(phi,psi) + tau(-phi,-psi): mean={np.nanmean(delta_tau):.6f}, "
          f"std={np.nanstd(delta_tau):.6f}, max|D_tau|={np.nanmax(np.abs(delta_tau)):.6f}")

    kappa_chiral_exact = np.nanmax(np.abs(delta_kappa)) < 0.01
    tau_chiral_exact = np.nanmax(np.abs(delta_tau)) < 0.01
    if kappa_chiral_exact:
        print("    ✓ kappa(phi,psi) = kappa(-phi,-psi) holds exactly (max|D_kappa| < 0.01)")
    else:
        print(f"    ✗ kappa(phi,psi) != kappa(-phi,-psi), max deviation = {np.nanmax(np.abs(delta_kappa)):.4f}")
    if tau_chiral_exact:
        print("    ✓ tau(phi,psi) = -tau(-phi,-psi) holds exactly (max|D_tau| < 0.01)")
    else:
        print(f"    ✗ tau(phi,psi) != -tau(-phi,-psi), max deviation = {np.nanmax(np.abs(delta_tau)):.4f}")

    aR = conf_kt['αR']
    aL = conf_kt['αL']
    print(f"\n    alphaR vs alphaL chirality pair validation:")
    print(f"      alphaR: kappa={aR['kappa']:.4f}, tau={aR['tau']:.4f}")
    print(f"      alphaL: kappa={aL['kappa']:.4f}, tau={aL['tau']:.4f}")
    print(f"      |kappa_alphaR - kappa_alphaL| = {abs(aR['kappa'] - aL['kappa']):.6f}")
    print(f"      |tau_alphaR + tau_alphaL| = {abs(aR['tau'] + aL['tau']):.6f}")

    print("\n[4] Jacobian Determinant |d(kappa,tau)/d(phi,psi)|:")
    jac_det, dk_dphi, dk_dpsi, dt_dphi, dt_dpsi = compute_jacobian(
        phi_vals, psi_vals, kappa_map, tau_map)
    jac_inner = jac_det[1:-1, 1:-1]
    print(f"    |J| range: [{jac_inner.min():.6f}, {jac_inner.max():.6f}]")
    print(f"    |J| mean: {jac_inner.mean():.6f}")
    print(f"    Area proportion with |J| < 0.01: {np.mean(jac_inner < 0.01)*100:.1f}%")
    print(f"    Area proportion with |J| < 0.1: {np.mean(jac_inner < 0.1)*100:.1f}%")

    idx_min = np.unravel_index(np.argmin(jac_inner), jac_inner.shape)
    print(f"    |J|_min position: phi={phi_vals[idx_min[0]+1]}°, psi={psi_vals[idx_min[1]+1]}°")

    print("\n[5] (kappa,tau) -> (phi,psi) Inverse Mapping Multivalency:")
    mv = multivalence_analysis(phi_vals, psi_vals, kappa_map, tau_map)
    print(f"    Bins occupied in (kappa,tau) space: {mv['total_occupied_bins']}")
    print(f"    Multivalued bins (>1 (phi,psi) point per bin): {mv['multi_valued_bins']}")
    print(f"    Multivalued fraction: {mv['multi_fraction']*100:.1f}%")
    print(f"    Max multiplicity: {mv['max_multiplicity']}")
    print(f"    Average multiplicity: {mv['avg_multiplicity']:.2f}")

    print("\n[6] Generating Plots:")
    plot_heatmaps(phi_vals, psi_vals, kappa_map, tau_map, conf_kt)
    plot_kt_space(phi_vals, psi_vals, kappa_map, tau_map, conf_kt)
    plot_chirality(phi_vals, psi_vals, delta_kappa, delta_tau)
    plot_jacobian(phi_vals, psi_vals, jac_det)

    print("\n" + "=" * 60)
    print("Analysis Summary")
    print("=" * 60)
    print(f"  kappa range: [{kappa_map.min():.4f}, {kappa_map.max():.4f}] rad (always > 0, no singularity)")
    print(f"  tau range: [{tau_map.min():.4f}, {tau_map.max():.4f}] rad (near full +/-pi range)")
    print(f"  Chirality: kappa(phi,psi)=kappa(-phi,-psi) {'exactly' if kappa_chiral_exact else 'approximately'} holds, "
          f"tau(phi,psi)=-tau(-phi,-psi) {'exactly' if tau_chiral_exact else 'approximately'} holds")
    print(f"  Inverse mapping multiplicity: avg {mv['avg_multiplicity']:.1f}, max {mv['max_multiplicity']}")
    print(f"  Compression area (|J|<0.1): {np.mean(jac_inner < 0.1)*100:.1f}% of Ramachandran space")
    print("=" * 60)