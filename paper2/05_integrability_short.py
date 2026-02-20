import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from importlib import import_module
core = import_module('00_core_math')
pep = import_module('01_build_peptides')

BL_CONST = 3.8040  
BETA_CONST = 1.0 / BL_CONST  

def analyze_peptide(ca_coords, label=""):
    ha = core.full_analysis(ca_coords)
    ha['label'] = label
    return ha

def E_analytic_uniform(kappa0, tau0, bl0=BL_CONST):
    return 0.0

def E_analytic_perturbed(kappa_arr, tau_arr, bl0=BL_CONST):
    beta = 1.0 / bl0
    kappa = np.asarray(kappa_arr)
    tau = np.asarray(tau_arr)

    L = min(len(kappa) - 2, len(tau) - 1)
    if L <= 0:
        return np.array([])

    idx = np.arange(1, L + 1)
    r_plus = kappa[idx + 1] / kappa[idx]
    r_minus = kappa[idx - 1] / kappa[idx]

    tau_n = tau[idx - 1]   
    tau_np1 = tau[idx]     

    E = np.abs((2 - r_minus) * np.cos(tau_n) - r_plus * np.cos(tau_np1)) / 2.0
    return E

def analysis_1_uniform_helix():
    print("=" * 60)
    print("Analysis 1: Uniform Helix E[n] vs Length")
    print("=" * 60)

    conformations = {
        'alphaR': ('alphaR', -57.0, -47.0),
        'alphaL': ('alphaL', 57.0, 47.0),
        'beta':  ('beta', -119.0, 113.0),
        'PII': ('PII', -75.0, 145.0),
        '310': ('310', -49.0, -26.0),
        'pi':  ('pi', -57.0, -70.0),
    }

    lengths = [5, 7, 10, 15, 20, 30]
    results = {}

    for conf_name, (conf_key, phi_d, psi_d) in conformations.items():
        results[conf_name] = {'lengths': [], 'E_max': [], 'E_mean': [],
                              'kappa_std': [], 'tau_std': []}
        for N in lengths:
            ca = pep.build_uniform_peptide(conf_key, N)
            ha = core.full_analysis(ca)

            if 'E' in ha and len(ha['E']) > 0:
                E_max = np.max(ha['E'])
                E_mean = np.mean(ha['E'])
                k_std = np.std(ha['kappa'])
                t_std = np.std(ha['tau']) if len(ha['tau']) > 0 else 0.0
            else:
                E_max = E_mean = k_std = t_std = float('nan')

            results[conf_name]['lengths'].append(N)
            results[conf_name]['E_max'].append(E_max)
            results[conf_name]['E_mean'].append(E_mean)
            results[conf_name]['kappa_std'].append(k_std)
            results[conf_name]['tau_std'].append(t_std)

    print(f"\n{'Conf':>6s} | {'N':>3s} | {'E_max':>12s} | {'E_mean':>12s} | {'std(kappa)':>12s} | {'std(tau)':>12s}")
    print("-" * 75)
    for conf_name in conformations:
        r = results[conf_name]
        for i, N in enumerate(r['lengths']):
            print(f"{conf_name:>6s} | {N:3d} | {r['E_max'][i]:12.2e} | "
                  f"{r['E_mean'][i]:12.2e} | {r['kappa_std'][i]:12.2e} | {r['tau_std'][i]:12.2e}")
        print("-" * 75)

    return results

def analysis_2_analytic_verification():
    print("\n" + "=" * 60)
    print("Analysis 2: Analytic Formula Verification (Constant Beta)")
    print("=" * 60)

    np.random.seed(42)
    N = 20
    kappa0, tau0 = 1.5, -0.9  
    kappa = kappa0 * (1 + 0.1 * np.random.randn(N - 2))
    tau = tau0 * (1 + 0.1 * np.random.randn(N - 3))
    bl = np.full(N - 1, BL_CONST)

    bp, bm = core.compute_beta(bl)
    E_numerical, beta_avg = core.integrability_error(kappa, tau, bp, bm)
    E_analytic = E_analytic_perturbed(kappa, tau)

    L = min(len(E_numerical), len(E_analytic))
    diff = np.abs(E_numerical[:L] - E_analytic[:L])

    print(f"  Sequence Length N = {N}")
    print(f"  E_numerical: {E_numerical}")
    print(f"  E_analytic:  {E_analytic}")
    print(f"  max|diff| = {np.max(diff):.2e}")
    print(f"  mean|diff| = {np.mean(diff):.2e}")

    if np.max(diff) < 1e-10:
        print("  ✓ Analytic formula matches numerical result (machine precision)")
    else:
        print(f"  ⚠ Significant difference detected")

    return E_numerical, E_analytic, diff

def analysis_3_mixed_conformations():
    print("\n" + "=" * 60)
    print("Analysis 3: Mixed Conformations (Helix-Beta Interface)")
    print("=" * 60)

    results = []

    N_half = 10
    phi_aR, psi_aR = np.radians(-57.0), np.radians(-47.0)
    phi_b, psi_b = np.radians(-119.0), np.radians(113.0)

    phi_list = [phi_aR] * N_half + [phi_b] * N_half
    psi_list = [psi_aR] * N_half + [psi_b] * N_half
    ca_sharp = pep.get_ca_coords(phi_list, psi_list)
    ha_sharp = core.full_analysis(ca_sharp)

    print(f"\n  [3a] alphaR(10)+beta(10) Sharp Interface (N={len(ca_sharp)})")
    if 'E' in ha_sharp and len(ha_sharp['E']) > 0:
        E = ha_sharp['E']
        print(f"  E[n] = {np.array2string(E, precision=4, separator=', ')}")
        print(f"  E_max = {np.max(E):.4f} at position {np.argmax(E)}")
        print(f"  E_mean(Helix segment) = {np.mean(E[:N_half-3]):.4e}")
        print(f"  E_mean(Beta segment) = {np.mean(E[N_half:]):.4e}" if len(E) > N_half else "")
        print(f"  E_mean(Interface +/- 2) = {np.mean(E[max(0,N_half-4):min(len(E),N_half+1)]):.4f}")
        results.append(('alphaR+beta sharp', ca_sharp, ha_sharp))

    n_trans = 5
    phi_trans = np.linspace(phi_aR, phi_b, n_trans + 2)[1:-1]
    psi_trans = np.linspace(psi_aR, psi_b, n_trans + 2)[1:-1]
    phi_grad = [phi_aR]*N_half + list(phi_trans) + [phi_b]*N_half
    psi_grad = [psi_aR]*N_half + list(psi_trans) + [psi_b]*N_half
    ca_grad = pep.get_ca_coords(phi_grad, psi_grad)
    ha_grad = core.full_analysis(ca_grad)

    print(f"\n  [3b] alphaR(10)+Transition(5)+beta(10) Gradual Interface (N={len(ca_grad)})")
    if 'E' in ha_grad and len(ha_grad['E']) > 0:
        E = ha_grad['E']
        print(f"  E[n] = {np.array2string(E, precision=4, separator=', ')}")
        print(f"  E_max = {np.max(E):.4f} at position {np.argmax(E)}")
        results.append(('alphaR+beta gradual', ca_grad, ha_grad))

    N_total = 20
    mid = N_total // 2
    phi_defect = [phi_aR] * N_total
    psi_defect = [psi_aR] * N_total
    phi_defect[mid] = phi_b
    psi_defect[mid] = psi_b
    ca_defect = pep.get_ca_coords(phi_defect, psi_defect)
    ha_defect = core.full_analysis(ca_defect)

    print(f"\n  [3c] Single Beta defect in alphaR(20) (N={len(ca_defect)})")
    if 'E' in ha_defect and len(ha_defect['E']) > 0:
        E = ha_defect['E']
        print(f"  E[n] = {np.array2string(E, precision=4, separator=', ')}")
        print(f"  E_max = {np.max(E):.4f} at position {np.argmax(E)}")
        print(f"  Defect impact range (E > 0.01) = {np.where(E > 0.01)[0]}")
        results.append(('alphaR+beta defect', ca_defect, ha_defect))

    return results

def analysis_4_perturbation_sensitivity():
    print("\n" + "=" * 60)
    print("Analysis 4: E[n] Sensitivity to kappa/tau Perturbation")
    print("=" * 60)

    N = 20
    kappa0, tau0 = 1.5384, -0.8991  

    perturbation_levels = [0.001, 0.005, 0.01, 0.05, 0.1, 0.2]
    np.random.seed(123)

    print(f"\n  Baseline: kappa0={kappa0:.4f}, tau0={tau0:.4f}, N={N}")
    print(f"\n  {'Epsilon':>10s} | {'E_max(kappa)':>14s} | {'E_max(tau)':>14s} | {'E_max(both)':>14s}")
    print("  " + "-" * 60)

    results = {'eps': [], 'E_kappa': [], 'E_tau': [], 'E_both': []}

    for eps in perturbation_levels:
        noise_k = np.random.randn(N - 2)
        noise_t = np.random.randn(N - 3)

        kappa_p = kappa0 * (1 + eps * noise_k)
        tau_u = np.full(N - 3, tau0)
        E_k = E_analytic_perturbed(kappa_p, tau_u)

        kappa_u = np.full(N - 2, kappa0)
        tau_p = tau0 * (1 + eps * noise_t)
        E_t = E_analytic_perturbed(kappa_u, tau_p)

        E_kt = E_analytic_perturbed(kappa_p, tau_p)

        E_k_max = np.max(E_k) if len(E_k) > 0 else 0
        E_t_max = np.max(E_t) if len(E_t) > 0 else 0
        E_kt_max = np.max(E_kt) if len(E_kt) > 0 else 0

        results['eps'].append(eps)
        results['E_kappa'].append(E_k_max)
        results['E_tau'].append(E_t_max)
        results['E_both'].append(E_kt_max)

        print(f"  {eps:10.3f} | {E_k_max:14.6f} | {E_t_max:14.6f} | {E_kt_max:14.6f}")

    eps_arr = np.array(results['eps'])
    E_k_arr = np.array(results['E_kappa'])
    E_t_arr = np.array(results['E_tau'])

    mask = E_k_arr > 0
    if np.sum(mask) >= 2:
        slope_k = np.polyfit(np.log10(eps_arr[mask]), np.log10(E_k_arr[mask]), 1)[0]
        print(f"\n  E_max(kappa) proportional to eps^{slope_k:.2f}")
    mask = E_t_arr > 0
    if np.sum(mask) >= 2:
        slope_t = np.polyfit(np.log10(eps_arr[mask]), np.log10(E_t_arr[mask]), 1)[0]
        print(f"  E_max(tau) proportional to eps^{slope_t:.2f}")

    return results

def analysis_5_decomposition():
    print("\n" + "=" * 60)
    print("Analysis 5: E[n] Physical Decomposition (kappa vs tau)")
    print("=" * 60)

    N = 20
    mid = N // 2
    phi_aR, psi_aR = np.radians(-57.0), np.radians(-47.0)
    phi_b, psi_b = np.radians(-119.0), np.radians(113.0)

    phi_list = [phi_aR] * mid + [phi_b] * (N - mid)
    psi_list = [psi_aR] * mid + [psi_b] * (N - mid)
    ca = pep.get_ca_coords(phi_list, psi_list)
    ha = core.full_analysis(ca)

    kappa = ha['kappa']
    tau = ha['tau']

    L = min(len(kappa) - 2, len(tau) - 1)
    idx = np.arange(1, L + 1)

    r_plus = kappa[idx + 1] / kappa[idx]
    r_minus = kappa[idx - 1] / kappa[idx]
    delta_plus = r_plus - 1
    delta_minus = r_minus - 1

    tau_n = tau[idx - 1]
    tau_np1 = tau[idx]
    delta_tau = tau_np1 - tau_n

    E_exact = np.abs((2 - r_minus) * np.cos(tau_n) - r_plus * np.cos(tau_np1)) / 2.0
    E_kappa_only = np.abs((delta_minus - delta_plus) * np.cos(tau_n)) / 2.0
    E_tau_only = np.abs(np.sin(tau_n) * delta_tau) / 2.0
    E_first_order = np.abs((delta_minus - delta_plus) * np.cos(tau_n) / 2.0
                           + np.sin(tau_n) * delta_tau / 2.0)

    print(f"\n  alphaR(10)+beta(10) Interface:")
    print(f"  {'Pos':>4s} | {'E_exact':>10s} | {'E_kappa':>10s} | {'E_tau':>10s} | {'FirstOrder':>10s} | {'|d+|':>8s} | {'|d-|':>8s} | {'|dT|':>8s}")
    print("  " + "-" * 85)
    for i in range(L):
        print(f"  {i+1:4d} | {E_exact[i]:10.4f} | {E_kappa_only[i]:10.4f} | "
              f"{E_tau_only[i]:10.4f} | {E_first_order[i]:10.4f} | "
              f"{abs(delta_plus[i]):8.4f} | {abs(delta_minus[i]):8.4f} | {abs(delta_tau[i]):8.4f}")

    kappa_frac = np.sum(E_kappa_only) / (np.sum(E_kappa_only) + np.sum(E_tau_only) + 1e-30)
    tau_frac = 1 - kappa_frac
    print(f"\n  kappa contribution: {kappa_frac*100:.1f}%")
    print(f"  tau contribution: {tau_frac*100:.1f}%")
    print(f"  First-order vs Exact: max|diff| = {np.max(np.abs(E_exact - E_first_order)):.4f}")

    return {
        'E_exact': E_exact, 'E_kappa': E_kappa_only,
        'E_tau': E_tau_only, 'E_first_order': E_first_order,
        'kappa': kappa, 'tau': tau
    }

def analysis_6_integrability_map_preview():
    print("\n" + "=" * 60)
    print("Analysis 6: Integrability Tolerance Map (alphaR Helix + Mutation)")
    print("=" * 60)

    N = 10  
    mid = N // 2
    phi_aR, psi_aR = np.radians(-57.0), np.radians(-47.0)

    step = 10  
    phi_range = np.arange(-180, 180, step)
    psi_range = np.arange(-180, 180, step)
    E_map = np.full((len(phi_range), len(psi_range)), np.nan)

    for i, phi_d in enumerate(phi_range):
        for j, psi_d in enumerate(psi_range):
            phi_list = [phi_aR] * N
            psi_list = [psi_aR] * N
            phi_list[mid] = np.radians(phi_d)
            psi_list[mid] = np.radians(psi_d)

            ca = pep.get_ca_coords(phi_list, psi_list)
            ha = core.full_analysis(ca)
            if 'E' in ha and len(ha['E']) > 0:
                E_map[i, j] = np.max(ha['E'])

    valid = ~np.isnan(E_map)
    print(f"  Grid: {len(phi_range)}x{len(psi_range)} = {len(phi_range)*len(psi_range)} points")
    print(f"  E_max range: [{np.nanmin(E_map):.4f}, {np.nanmax(E_map):.4f}]")
    print(f"  E_max < 0.01 (High): {np.sum(E_map[valid] < 0.01)/np.sum(valid)*100:.1f}%")

    confs = {'alphaR': (-57, -47), 'alphaL': (57, 47), 'beta': (-119, 113),
             'PII': (-75, 145), '310': (-49, -26), 'pi': (-57, -70)}
    print(f"\n  E_max at standard conformations (mutation in alphaR):")
    for name, (phi_d, psi_d) in confs.items():
        i = np.argmin(np.abs(phi_range - phi_d))
        j = np.argmin(np.abs(psi_range - psi_d))
        print(f"    {name:>6s}: E_max = {E_map[i,j]:.4f}")

    return E_map, phi_range, psi_range

def plot_results(results_1, results_3, results_4, decomp, E_map, phi_range, psi_range):
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    ax = axes[0, 0]
    for label, ca, ha in results_3:
        if 'E' in ha and len(ha['E']) > 0:
            ax.plot(ha['E'], 'o-', label=label, markersize=3)
    ax.set_xlabel('Position n')
    ax.set_ylabel('E[n]')
    ax.set_title('(a) E[n] at conformation interfaces')
    ax.legend(fontsize=8)
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    eps = results_4['eps']
    ax.loglog(eps, results_4['E_kappa'], 's-', label='kappa perturbation only')
    ax.loglog(eps, results_4['E_tau'], 'o-', label='tau perturbation only')
    ax.loglog(eps, results_4['E_both'], '^-', label='kappa+tau perturbation')
    ax.set_xlabel('Perturbation amplitude epsilon')
    ax.set_ylabel('E_max')
    ax.set_title('(b) E[n] sensitivity to kappa/tau perturbation')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 2]
    L = len(decomp['E_exact'])
    x = np.arange(L) + 1
    ax.bar(x - 0.15, decomp['E_kappa'], 0.3, label='kappa contribution', alpha=0.7)
    ax.bar(x + 0.15, decomp['E_tau'], 0.3, label='tau contribution', alpha=0.7)
    ax.plot(x, decomp['E_exact'], 'k^-', label='E exact', markersize=5)
    ax.set_xlabel('Position n')
    ax.set_ylabel('E[n]')
    ax.set_title('(c) E[n] decomposition: kappa vs tau')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(decomp['kappa'], 'bo-', markersize=4)
    ax.axhline(y=decomp['kappa'][0], color='b', ls='--', alpha=0.5, label=f'alphaR: kappa={decomp["kappa"][0]:.3f}')
    ax.axhline(y=decomp['kappa'][-1], color='r', ls='--', alpha=0.5, label=f'beta: kappa={decomp["kappa"][-1]:.3f}')
    ax.set_xlabel('Position')
    ax.set_ylabel('kappa (rad)')
    ax.set_title('(d) kappa profile at alphaR->beta interface')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(decomp['tau'], 'rs-', markersize=4, alpha=0.7)
    ax2.set_ylabel('tau (rad)', color='r')

    ax = axes[1, 1]
    im = ax.pcolormesh(psi_range, phi_range, E_map, cmap='RdYlGn_r',
                       vmin=0, vmax=0.5, shading='auto')
    plt.colorbar(im, ax=ax, label='E_max')
    confs = {'alphaR': (-57, -47), 'alphaL': (57, 47), 'beta': (-119, 113),
             'PII': (-75, 145), '310': (-49, -26), 'pi': (-57, -70)}
    for name, (phi_d, psi_d) in confs.items():
        ax.plot(psi_d, phi_d, 'k*', markersize=8)
        ax.annotate(name, (psi_d, phi_d), fontsize=7, ha='left')
    ax.set_xlabel('psi (deg)')
    ax.set_ylabel('phi (deg)')
    ax.set_title('(e) Integrability tolerance map\n(single mutation in alphaR helix)')

    ax = axes[1, 2]
    levels = [0.01, 0.05, 0.1, 0.2, 0.5]
    cs = ax.contour(psi_range, phi_range, E_map, levels=levels, colors='k')
    ax.clabel(cs, inline=True, fontsize=8, fmt='%.2f')
    ax.contourf(psi_range, phi_range, E_map, levels=[0, 0.01, 0.05, 0.1, 0.5, 1.0],
                colors=['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c', '#8e44ad'], alpha=0.5)
    for name, (phi_d, psi_d) in confs.items():
        ax.plot(psi_d, phi_d, 'k*', markersize=8)
        ax.annotate(name, (psi_d, phi_d), fontsize=7, ha='left')
    ax.set_xlabel('psi (deg)')
    ax.set_ylabel('phi (deg)')
    ax.set_title('(f) Integrability zones')

    plt.tight_layout()
    plt.savefig('fig05_integrability_short.png', dpi=150, bbox_inches='tight')
    print(f"\n  Plot saved: fig05_integrability_short.png")
    plt.close()

if __name__ == '__main__':
    print("=" * 60)
    print("05_integrability_short.py - Short Peptide Integrability Analysis")
    print("=" * 60)

    results_1 = analysis_1_uniform_helix()
    E_num, E_ana, diff = analysis_2_analytic_verification()
    results_3 = analysis_3_mixed_conformations()
    results_4 = analysis_4_perturbation_sensitivity()
    decomp = analysis_5_decomposition()
    E_map, phi_range, psi_range = analysis_6_integrability_map_preview()

    plot_results(results_1, results_3, results_4, decomp, E_map, phi_range, psi_range)

    print("\n" + "=" * 60)
    print("Key Conclusions")
    print("=" * 60)
    print("""
1. Uniform conformations satisfy E[n] = 0 (Analytic identity).
   Integrability is a direct result of spatial uniformity.

2. Simplified E formula under constant beta:
   E = |(2 - r_minus)cos(tau[n]) - r_plus*cos(tau[n+1])| / 2
   If kappa is uniform: E = |cos(tau[n]) - cos(tau[n+1])| / 2

3. Conformational interfaces cause local E spikes (~2-3 residues).
   Integrability breaking is a localized event.

4. E[n] is more sensitive to tau variations than kappa variations.

5. Tolerance Map: alphaR helix tolerates mutations to similar helices (310, pi)
   but is highly sensitive to Beta/PII mutations.
""")
    print("=" * 60)
    print("Analysis Complete")
    print("=" * 60)