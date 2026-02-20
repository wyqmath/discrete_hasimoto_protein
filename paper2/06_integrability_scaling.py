import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

def load_dataset():
    with open('helical_dataset/helical_metadata.json') as f:
        meta = json.load(f)

    npz = np.load('helical_dataset/helical_dataset.npz', allow_pickle=True)

    records = []
    for rec in meta:
        key = f"{rec['pdb_id']}_{rec['chain']}"
        try:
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
            'source': rec['source'],
            'N': rec['length'],
            'helix_frac': rec['helix_frac'],
            'E_profile': E_profile,
            'E_mean': np.mean(E_profile) if len(E_profile) > 0 else np.nan,
            'E_max': np.max(E_profile) if len(E_profile) > 0 else np.nan,
            'E_median': np.median(E_profile) if len(E_profile) > 0 else np.nan,
            'kappa': kappa,
            'tau': tau,
            'bl': bl,
            'kappa_mean': np.mean(kappa),
            'kappa_std': np.std(kappa),
            'tau_mean': np.mean(tau),
            'tau_std': np.std(tau),
            'bl_std': np.std(bl),
        })

    return records

def compute_E_decomposition(kappa, tau, bl_const=3.8040):
    L = min(len(kappa) - 2, len(tau) - 1)
    if L <= 0:
        return np.array([]), np.array([]), np.array([])

    idx = np.arange(1, L + 1)

    r_plus = kappa[idx + 1] / np.where(kappa[idx] < 1e-15, 1e-15, kappa[idx])
    r_minus = kappa[idx - 1] / np.where(kappa[idx] < 1e-15, 1e-15, kappa[idx])

    tau_n = tau[idx - 1]
    tau_np1 = tau[idx]
    tau_mean = np.mean(tau)

    E_full = np.abs((2 - r_minus) * np.cos(tau_n) - r_plus * np.cos(tau_np1)) / 2
    E_tau_only = np.abs(np.cos(tau_n) - np.cos(tau_np1)) / 2
    E_kappa_only = np.abs((2 - r_minus) * np.cos(tau_mean) - r_plus * np.cos(tau_mean)) / 2

    return E_full, E_tau_only, E_kappa_only

def analyze_E_spatial_structure(E_profile, N):
    if len(E_profile) < 3:
        return np.nan, np.nan, np.nan

    frac_high = np.mean(E_profile > 0.3)

    sorted_E = np.sort(E_profile)
    n = len(sorted_E)
    index = np.arange(1, n + 1)
    gini = (2 * np.sum(index * sorted_E) / (n * np.sum(sorted_E)) - (n + 1) / n) if np.sum(sorted_E) > 1e-15 else 0.0

    E_centered = E_profile - np.mean(E_profile)
    var = np.var(E_profile)
    if var > 1e-15 and len(E_centered) > 1:
        autocorr_1 = np.sum(E_centered[:-1] * E_centered[1:]) / (len(E_centered) * var)
    else:
        autocorr_1 = 0.0

    return frac_high, gini, autocorr_1

def main():
    print("=" * 70)
    print("06_integrability_scaling.py — Integrability Scaling in Real PDB Helices")
    print("=" * 70)

    records = load_dataset()
    print(f"\nLoaded {len(records)} chains")

    N_arr = np.array([r['N'] for r in records])
    hf_arr = np.array([r['helix_frac'] for r in records])
    Em_arr = np.array([r['E_mean'] for r in records])
    Emax_arr = np.array([r['E_max'] for r in records])
    Emed_arr = np.array([r['E_median'] for r in records])
    ks_arr = np.array([r['kappa_std'] for r in records])
    ts_arr = np.array([r['tau_std'] for r in records])
    bls_arr = np.array([r['bl_std'] for r in records])

    print("\n" + "-" * 50)
    print("Analysis 1: E_mean vs Chain Length N")
    print("-" * 50)

    r_EN, p_EN = stats.pearsonr(N_arr, Em_arr)
    rho_EN, p_rho_EN = stats.spearmanr(N_arr, Em_arr)
    print(f"  Pearson r(N, E_mean) = {r_EN:.3f}, p = {p_EN:.2e}")
    print(f"  Spearman rho(N, E_mean) = {rho_EN:.3f}, p = {p_rho_EN:.2e}")

    short = N_arr <= 28
    medium = (N_arr > 28) & (N_arr <= 38)
    long_ = N_arr > 38
    print(f"  Short chains (N<=28, n={np.sum(short)}): E_mean = {np.mean(Em_arr[short]):.4f} +/- {np.std(Em_arr[short]):.4f}")
    print(f"  Medium chains (28<N<=38, n={np.sum(medium)}): E_mean = {np.mean(Em_arr[medium]):.4f} +/- {np.std(Em_arr[medium]):.4f}")
    print(f"  Long chains (N>38, n={np.sum(long_)}): E_mean = {np.mean(Em_arr[long_]):.4f} +/- {np.std(Em_arr[long_]):.4f}")

    print("\n" + "-" * 50)
    print("Analysis 2: E_mean vs helix_frac")
    print("-" * 50)

    r_EH, p_EH = stats.pearsonr(hf_arr, Em_arr)
    rho_EH, p_rho_EH = stats.spearmanr(hf_arr, Em_arr)
    print(f"  Pearson r(helix_frac, E_mean) = {r_EH:.3f}, p = {p_EH:.2e}")
    print(f"  Spearman rho(helix_frac, E_mean) = {rho_EH:.3f}, p = {p_rho_EH:.2e}")

    high_h = hf_arr >= 0.95
    low_h = hf_arr < 0.90
    print(f"  High helix (>=95%, n={np.sum(high_h)}): E_mean = {np.mean(Em_arr[high_h]):.4f} +/- {np.std(Em_arr[high_h]):.4f}")
    if np.sum(low_h) > 0:
        print(f"  Low helix (<90%, n={np.sum(low_h)}): E_mean = {np.mean(Em_arr[low_h]):.4f} +/- {np.std(Em_arr[low_h]):.4f}")

    print("\n" + "-" * 50)
    print("Analysis 3: kappa_std/tau_std vs Chain Length N")
    print("-" * 50)

    r_kN, p_kN = stats.pearsonr(N_arr, ks_arr)
    r_tN, p_tN = stats.pearsonr(N_arr, ts_arr)
    print(f"  Pearson r(N, kappa_std) = {r_kN:.3f}, p = {p_kN:.2e}")
    print(f"  Pearson r(N, tau_std) = {r_tN:.3f}, p = {p_tN:.2e}")

    print("\n" + "-" * 50)
    print("Analysis 4: E_mean vs kappa_std/tau_std (Validating tau dominance)")
    print("-" * 50)

    r_Ek, p_Ek = stats.pearsonr(ks_arr, Em_arr)
    r_Et, p_Et = stats.pearsonr(ts_arr, Em_arr)
    rho_Ek, _ = stats.spearmanr(ks_arr, Em_arr)
    rho_Et, _ = stats.spearmanr(ts_arr, Em_arr)
    print(f"  Pearson r(kappa_std, E_mean) = {r_Ek:.3f}, p = {p_Ek:.2e}")
    print(f"  Pearson r(tau_std, E_mean) = {r_Et:.3f}, p = {p_Et:.2e}")
    print(f"  Spearman rho(kappa_std, E_mean) = {rho_Ek:.3f}")
    print(f"  Spearman rho(tau_std, E_mean) = {rho_Et:.3f}")

    X = np.column_stack([ks_arr, ts_arr, np.ones(len(ks_arr))])
    beta, res, rank, sv = np.linalg.lstsq(X, Em_arr, rcond=None)
    Em_pred = X @ beta
    ss_res = np.sum((Em_arr - Em_pred) ** 2)
    ss_tot = np.sum((Em_arr - np.mean(Em_arr)) ** 2)
    R2_kt = 1 - ss_res / ss_tot
    print(f"\n  Multiple regression E_mean = {beta[0]:.4f}*kappa_std + {beta[1]:.4f}*tau_std + {beta[2]:.4f}")
    print(f"  R2 = {R2_kt:.4f}")

    beta_std_k = beta[0] * np.std(ks_arr) / np.std(Em_arr)
    beta_std_t = beta[1] * np.std(ts_arr) / np.std(Em_arr)
    total_beta = abs(beta_std_k) + abs(beta_std_t)
    print(f"  Standardized coeff: kappa_std -> {beta_std_k:.3f} ({abs(beta_std_k)/total_beta*100:.1f}%), "
          f"tau_std -> {beta_std_t:.3f} ({abs(beta_std_t)/total_beta*100:.1f}%)")

    X_full = np.column_stack([ks_arr, ts_arr, N_arr, hf_arr, np.ones(len(ks_arr))])
    beta_full, _, _, _ = np.linalg.lstsq(X_full, Em_arr, rcond=None)
    Em_pred_full = X_full @ beta_full
    R2_full = 1 - np.sum((Em_arr - Em_pred_full) ** 2) / ss_tot
    print(f"\n  Full regression E_mean = f(kappa_std, tau_std, N, helix_frac)")
    print(f"  R2 = {R2_full:.4f}")
    print(f"  Coeff: kappa_std={beta_full[0]:.4f}, tau_std={beta_full[1]:.4f}, "
          f"N={beta_full[2]:.6f}, helix_frac={beta_full[3]:.4f}")

    print("\n" + "-" * 50)
    print("Analysis 5: kappa/tau Decomposition of E[n] (Per chain)")
    print("-" * 50)

    tau_fracs = []
    for rec in records:
        E_full, E_tau, E_kappa = compute_E_decomposition(rec['kappa'], rec['tau'])
        if len(E_full) > 0 and np.mean(E_full) > 1e-10:
            tau_frac = np.mean(E_tau) / (np.mean(E_tau) + np.mean(E_kappa)) if (np.mean(E_tau) + np.mean(E_kappa)) > 1e-10 else np.nan
            tau_fracs.append(tau_frac)
            rec['tau_frac'] = tau_frac
            rec['E_tau_mean'] = np.mean(E_tau)
            rec['E_kappa_mean'] = np.mean(E_kappa)
        else:
            rec['tau_frac'] = np.nan
            rec['E_tau_mean'] = np.nan
            rec['E_kappa_mean'] = np.nan

    tau_fracs = np.array([f for f in tau_fracs if not np.isnan(f)])
    print(f"  tau contribution fraction: mean = {np.mean(tau_fracs):.3f}, median = {np.median(tau_fracs):.3f}")
    print(f"  tau contribution range: [{np.min(tau_fracs):.3f}, {np.max(tau_fracs):.3f}]")
    print(f"  Chains with tau contribution > 50%: {np.sum(tau_fracs > 0.5)}/{len(tau_fracs)} ({np.sum(tau_fracs > 0.5)/len(tau_fracs)*100:.0f}%)")

    print("\n" + "-" * 50)
    print("Analysis 6: Spatial Structure of E[n] Profile")
    print("-" * 50)

    frac_highs, ginis, autocorrs = [], [], []
    for rec in records:
        fh, gi, ac = analyze_E_spatial_structure(rec['E_profile'], rec['N'])
        rec['frac_high_E'] = fh
        rec['gini'] = gi
        rec['autocorr_1'] = ac
        if not np.isnan(fh):
            frac_highs.append(fh)
            ginis.append(gi)
            autocorrs.append(ac)

    frac_highs = np.array(frac_highs)
    ginis = np.array(ginis)
    autocorrs = np.array(autocorrs)

    print(f"  E > 0.3 site fraction: mean = {np.mean(frac_highs):.3f}, median = {np.median(frac_highs):.3f}")
    print(f"  Gini coefficient: mean = {np.mean(ginis):.3f} (0=uniform, 1=extreme concentration)")
    print(f"  First-order autocorrelation: mean = {np.mean(autocorrs):.3f} (>0 indicates spatial clustering)")
    print(f"  Chains with zero E>0.3 sites: {np.sum(frac_highs == 0)}/{len(frac_highs)}")

    print("\n" + "-" * 50)
    print("Analysis 7: Details of Core Systems")
    print("-" * 50)

    for rec in records:
        if rec['source'] == 'core':
            print(f"\n  {rec['pdb_id']} ({rec['name']}): N={rec['N']}, helix={rec['helix_frac']:.2f}")
            print(f"    kappa = {rec['kappa_mean']:.4f} +/- {rec['kappa_std']:.4f}")
            print(f"    tau = {rec['tau_mean']:.4f} +/- {rec['tau_std']:.4f}")
            print(f"    E_mean = {rec['E_mean']:.4f}, E_max = {rec['E_max']:.4f}, E_median = {rec['E_median']:.4f}")
            tau_val = rec.get('tau_frac', np.nan)
            print(f"    tau contribution = {tau_val:.1%}" if not np.isnan(tau_val) else "    tau contribution = N/A")
            print(f"    Gini = {rec.get('gini', np.nan):.3f}, autocorr = {rec.get('autocorr_1', np.nan):.3f}")

    print("\n" + "-" * 50)
    print("Generating Plots...")
    print("-" * 50)

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    ax = axes[0, 0]
    colors = ['red' if r['source'] == 'core' else 'steelblue' for r in records]
    ax.scatter(N_arr, Em_arr, c=colors, s=40, alpha=0.7, edgecolors='k', linewidths=0.5)
    for rec in records:
        if rec['source'] == 'core':
            ax.annotate(rec['name'], (rec['N'], rec['E_mean']),
                       fontsize=7, ha='left', va='bottom', color='red')
    ax.set_xlabel('Chain length N (C-alpha)')
    ax.set_ylabel('<E>')
    ax.set_title(f'(a) <E> vs N  (r={r_EN:.2f}, p={p_EN:.2e})')
    ax.axhline(y=np.median(Em_arr), color='gray', ls='--', alpha=0.5, label=f'median={np.median(Em_arr):.3f}')
    ax.legend(fontsize=7)

    ax = axes[0, 1]
    ax.scatter(hf_arr, Em_arr, c=colors, s=40, alpha=0.7, edgecolors='k', linewidths=0.5)
    for rec in records:
        if rec['source'] == 'core':
            ax.annotate(rec['name'], (rec['helix_frac'], rec['E_mean']),
                       fontsize=7, ha='left', va='bottom', color='red')
    ax.set_xlabel('Helix fraction')
    ax.set_ylabel('<E>')
    ax.set_title(f'(b) <E> vs helix frac  (r={r_EH:.2f})')

    ax = axes[0, 2]
    sc = ax.scatter(ts_arr, Em_arr, c=hf_arr, s=40, alpha=0.7, cmap='RdYlGn',
                    edgecolors='k', linewidths=0.5)
    plt.colorbar(sc, ax=ax, label='helix frac')
    slope_t, intercept_t, r_t, p_t, se_t = stats.linregress(ts_arr, Em_arr)
    x_fit = np.linspace(ts_arr.min(), ts_arr.max(), 100)
    ax.plot(x_fit, slope_t * x_fit + intercept_t, 'r-', lw=1.5, alpha=0.7)
    ax.set_xlabel('tau_std (rad)')
    ax.set_ylabel('<E>')
    ax.set_title(f'(c) <E> vs tau_std  (r={r_Et:.2f})')

    ax = axes[1, 0]
    sc2 = ax.scatter(ks_arr, Em_arr, c=hf_arr, s=40, alpha=0.7, cmap='RdYlGn',
                     edgecolors='k', linewidths=0.5)
    plt.colorbar(sc2, ax=ax, label='helix frac')
    slope_k, intercept_k, r_k, p_k, se_k = stats.linregress(ks_arr, Em_arr)
    x_fit_k = np.linspace(ks_arr.min(), ks_arr.max(), 100)
    ax.plot(x_fit_k, slope_k * x_fit_k + intercept_k, 'r-', lw=1.5, alpha=0.7)
    ax.set_xlabel('kappa_std (rad)')
    ax.set_ylabel('<E>')
    ax.set_title(f'(d) <E> vs kappa_std  (r={r_Ek:.2f})')

    ax = axes[1, 1]
    ax.hist(tau_fracs, bins=15, color='steelblue', edgecolor='k', alpha=0.7)
    ax.axvline(x=0.5, color='red', ls='--', label='50%')
    ax.axvline(x=np.median(tau_fracs), color='orange', ls='-', lw=2,
               label=f'median={np.median(tau_fracs):.2f}')
    ax.set_xlabel('tau contribution fraction')
    ax.set_ylabel('Count')
    ax.set_title(f'(e) tau vs kappa contribution to E')
    ax.legend(fontsize=7)

    ax = axes[1, 2]
    gini_arr = np.array([r.get('gini', np.nan) for r in records])
    valid = ~np.isnan(gini_arr)
    ax.scatter(Em_arr[valid], gini_arr[valid], c=colors, s=40, alpha=0.7,
               edgecolors='k', linewidths=0.5)
    if np.sum(valid) > 2:
        r_gini, p_gini = stats.pearsonr(Em_arr[valid], gini_arr[valid])
        ax.set_title(f'(f) Gini vs <E>  (r={r_gini:.2f})')
    else:
        ax.set_title('(f) Gini vs <E>')
    ax.set_xlabel('<E>')
    ax.set_ylabel('Gini coefficient')

    plt.tight_layout()
    fig_path = 'fig06_integrability_scaling.png'
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {fig_path}")

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"  1. E_mean vs N: r={r_EN:.3f} — {'Weak' if abs(r_EN)<0.3 else 'Moderate' if abs(r_EN)<0.6 else 'Strong'} correlation")
    print(f"  2. E_mean vs helix_frac: r={r_EH:.3f} — {'Weak' if abs(r_EH)<0.3 else 'Moderate' if abs(r_EH)<0.6 else 'Strong'} correlation")
    print(f"  3. E_mean vs tau_std: r={r_Et:.3f} — {'Weak' if abs(r_Et)<0.3 else 'Moderate' if abs(r_Et)<0.6 else 'Strong'} correlation")
    print(f"  4. E_mean vs kappa_std: r={r_Ek:.3f} — {'Weak' if abs(r_Ek)<0.3 else 'Moderate' if abs(r_Ek)<0.6 else 'Strong'} correlation")
    print(f"  5. Median tau contribution: {np.median(tau_fracs):.1%} (08 Prediction: ~74%)")
    print(f"  6. (kappa_std, tau_std) Regression R2: {R2_kt:.3f}")
    print(f"  7. Full Regression R2: {R2_full:.3f}")
    print(f"  8. E>0.3 Site Fraction: {np.mean(frac_highs):.1%} (Integrability breaking is highly localized)")
    print(f"  9. Gini Coefficient: {np.mean(ginis):.3f} (Non-uniform E distribution)")
    print(f"  10. First-order Autocorrelation: {np.mean(autocorrs):.3f}")

    return records

if __name__ == '__main__':
    main()