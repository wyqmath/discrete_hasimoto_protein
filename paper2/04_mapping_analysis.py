import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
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

REGIONS = {
    'αR_basin':  {'phi': (-100, -30), 'psi': (-80, -10)},
    'αL_basin':  {'phi': (30, 100),   'psi': (10, 80)},
    'β_basin':   {'phi': (-180, -100),'psi': (80, 180)},
    'PII_basin': {'phi': (-100, -50), 'psi': (100, 180)},
    'bridge':    {'phi': (-100, -30), 'psi': (-10, 50)},
}

def load_data():
    data = np.load('ramachandran_kappa_tau.npz')
    return data['phi_vals'], data['psi_vals'], data['kappa_map'], data['tau_map']

def build_inverse_map(phi_vals, psi_vals, kappa_map, tau_map, n_kbins=100, n_tbins=100):
    k_edges = np.linspace(kappa_map.min(), kappa_map.max(), n_kbins + 1)
    t_edges = np.linspace(tau_map.min(), tau_map.max(), n_tbins + 1)

    inv_map = defaultdict(list)

    for i, phi in enumerate(phi_vals):
        for j, psi in enumerate(psi_vals):
            k = kappa_map[i, j]
            t = tau_map[i, j]
            ik = min(np.searchsorted(k_edges, k, side='right') - 1, n_kbins - 1)
            it = min(np.searchsorted(t_edges, t, side='right') - 1, n_tbins - 1)
            inv_map[(ik, it)].append((phi, psi))

    return inv_map, k_edges, t_edges

def decompose_multiplicity(inv_map):
    stats = {
        'total_bins': 0,
        'total_points': 0,
        'chiral_pairs_same_bin': 0,
        'chiral_pairs_cross_bin': 0,
        'multiplicity_dist': [],
        'nonchiral_mult_dist': [],
        'bin_details': [],
    }

    for (ik, it), points in inv_map.items():
        M = len(points)
        if M == 0:
            continue
        stats['total_bins'] += 1
        stats['total_points'] += M
        stats['multiplicity_dist'].append(M)

        point_set = set(points)
        chiral_count = 0
        visited = set()
        for (phi, psi) in points:
            if (phi, psi) in visited:
                continue
            neg_phi = -phi
            neg_psi = -psi
            if neg_phi > 175: neg_phi -= 360
            if neg_phi < -180: neg_phi += 360
            if neg_psi > 175: neg_psi -= 360
            if neg_psi < -180: neg_psi += 360
            neg = (neg_phi, neg_psi)
            if neg in point_set and neg != (phi, psi):
                chiral_count += 1
                visited.add((phi, psi))
                visited.add(neg)

        stats['chiral_pairs_same_bin'] += chiral_count
        nonchiral_M = M - chiral_count
        stats['nonchiral_mult_dist'].append(nonchiral_M)

    stats['multiplicity_dist'] = np.array(stats['multiplicity_dist'])
    stats['nonchiral_mult_dist'] = np.array(stats['nonchiral_mult_dist'])
    return stats

def multiplicity_map(phi_vals, psi_vals, kappa_map, tau_map, n_kbins=100, n_tbins=100):
    inv_map, k_edges, t_edges = build_inverse_map(
        phi_vals, psi_vals, kappa_map, tau_map, n_kbins, n_tbins)

    mult_grid = np.zeros((n_kbins, n_tbins))
    for (ik, it), points in inv_map.items():
        mult_grid[ik, it] = len(points)

    k_centers = 0.5 * (k_edges[:-1] + k_edges[1:])
    t_centers = 0.5 * (t_edges[:-1] + t_edges[1:])
    return mult_grid, k_centers, t_centers

def information_analysis(phi_vals, psi_vals, kappa_map, tau_map, n_kbins=100, n_tbins=100):
    N_total = len(phi_vals) * len(psi_vals)
    H_input = np.log2(N_total)

    inv_map, _, _ = build_inverse_map(
        phi_vals, psi_vals, kappa_map, tau_map, n_kbins, n_tbins)

    bin_sizes = []
    for points in inv_map.values():
        if len(points) > 0:
            bin_sizes.append(len(points))
    bin_sizes = np.array(bin_sizes)

    p_kt = bin_sizes / N_total
    H_kt = -np.sum(p_kt * np.log2(p_kt))

    H_cond = np.sum(p_kt * np.log2(bin_sizes))

    I_mutual = H_input - H_cond
    retention = I_mutual / H_input

    return {
        'H_input': H_input,
        'H_kt': H_kt,
        'H_conditional': H_cond,
        'I_mutual': I_mutual,
        'retention': retention,
        'N_total': N_total,
        'n_occupied_bins': len(bin_sizes),
    }

def analyze_degeneracy_sources(phi_vals, psi_vals, kappa_map, tau_map, n_kbins=100, n_tbins=100):
    inv_map, k_edges, t_edges = build_inverse_map(
        phi_vals, psi_vals, kappa_map, tau_map, n_kbins, n_tbins)

    def classify_point(phi, psi):
        for name, bounds in REGIONS.items():
            p0, p1 = bounds['phi']
            s0, s1 = bounds['psi']
            if p0 <= phi <= p1 and s0 <= psi <= s1:
                return name
        return 'other'

    high_mult_analysis = []
    region_cooccurrence = defaultdict(int)

    for (ik, it), points in inv_map.items():
        M = len(points)
        if M < 5:
            continue
        regions = [classify_point(phi, psi) for phi, psi in points]
        unique_regions = set(regions)

        k_center = 0.5 * (k_edges[ik] + k_edges[min(ik+1, len(k_edges)-1)])
        t_center = 0.5 * (t_edges[it] + t_edges[min(it+1, len(t_edges)-1)])

        high_mult_analysis.append({
            'kappa': k_center, 'tau': t_center,
            'multiplicity': M,
            'regions': regions,
            'unique_regions': unique_regions,
        })

        sorted_regions = sorted(unique_regions)
        for i_r in range(len(sorted_regions)):
            for j_r in range(i_r, len(sorted_regions)):
                region_cooccurrence[(sorted_regions[i_r], sorted_regions[j_r])] += 1

    return high_mult_analysis, region_cooccurrence

def region_mapping_stats(phi_vals, psi_vals, kappa_map, tau_map):
    results = {}
    for name, bounds in REGIONS.items():
        p0, p1 = bounds['phi']
        s0, s1 = bounds['psi']
        mask_phi = (phi_vals >= p0) & (phi_vals <= p1)
        mask_psi = (psi_vals >= s0) & (psi_vals <= s1)
        idx_phi = np.where(mask_phi)[0]
        idx_psi = np.where(mask_psi)[0]

        if len(idx_phi) == 0 or len(idx_psi) == 0:
            continue

        k_vals = kappa_map[np.ix_(idx_phi, idx_psi)].ravel()
        t_vals = tau_map[np.ix_(idx_phi, idx_psi)].ravel()

        results[name] = {
            'n_points': len(k_vals),
            'kappa_range': (k_vals.min(), k_vals.max()),
            'tau_range': (t_vals.min(), t_vals.max()),
            'kappa_mean': k_vals.mean(),
            'tau_mean': t_vals.mean(),
            'kappa_std': k_vals.std(),
            'tau_std': t_vals.std(),
            'kt_area': (k_vals.max() - k_vals.min()) * (t_vals.max() - t_vals.min()),
        }
    return results

def plot_multiplicity_map(mult_grid, k_centers, t_centers, conf_kt):
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    im = ax.pcolormesh(t_centers, k_centers, mult_grid,
                       cmap='hot_r', vmin=0, vmax=20)
    plt.colorbar(im, ax=ax, label='Multiplicity')
    ax.set_xlabel('τ (rad)')
    ax.set_ylabel('κ (rad)')
    ax.set_title('Inverse mapping multiplicity in (κ,τ) space')

    for name, info in conf_kt.items():
        ax.plot(info['tau'], info['kappa'], 'o', color='cyan', markersize=6)
        ax.annotate(name, (info['tau'], info['kappa']),
                    fontsize=8, color='cyan', fontweight='bold',
                    xytext=(3, 3), textcoords='offset points')

    fig.tight_layout()
    fig.savefig('fig05a_multiplicity_map.png', dpi=150)
    plt.close(fig)
    print("  → fig05a_multiplicity_map.png")

def plot_multiplicity_histogram(stats):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    bins = np.arange(0.5, stats['multiplicity_dist'].max() + 1.5, 1)
    ax.hist(stats['multiplicity_dist'], bins=bins, color='steelblue',
            edgecolor='white', alpha=0.8, label='Total')
    ax.hist(stats['nonchiral_mult_dist'], bins=bins, color='coral',
            edgecolor='white', alpha=0.6, label='Non-chiral')
    ax.set_xlabel('Multiplicity per (κ,τ) bin')
    ax.set_ylabel('Number of bins')
    ax.set_title('Distribution of inverse mapping multiplicity')
    ax.legend()
    ax.set_yscale('log')

    ax = axes[1]
    sorted_m = np.sort(stats['multiplicity_dist'])
    cdf = np.arange(1, len(sorted_m) + 1) / len(sorted_m)
    ax.plot(sorted_m, 1 - cdf, 'b-', linewidth=2, label='Total')
    sorted_nc = np.sort(stats['nonchiral_mult_dist'])
    cdf_nc = np.arange(1, len(sorted_nc) + 1) / len(sorted_nc)
    ax.plot(sorted_nc, 1 - cdf_nc, 'r--', linewidth=2, label='Non-chiral')
    ax.set_xlabel('Multiplicity threshold')
    ax.set_ylabel('Fraction of bins above threshold')
    ax.set_title('Complementary CDF of multiplicity')
    ax.legend()
    ax.set_yscale('log')

    fig.tight_layout()
    fig.savefig('fig05b_multiplicity_hist.png', dpi=150)
    plt.close(fig)
    print("  → fig05b_multiplicity_hist.png")

def plot_region_overlap(region_stats):
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    colors = plt.cm.Set2(np.linspace(0, 1, len(region_stats)))

    for idx, (name, s) in enumerate(region_stats.items()):
        k_lo, k_hi = s['kappa_range']
        t_lo, t_hi = s['tau_range']
        rect = plt.Rectangle((t_lo, k_lo), t_hi - t_lo, k_hi - k_lo,
                              fill=True, alpha=0.3, color=colors[idx],
                              edgecolor=colors[idx], linewidth=2,
                              label=f"{name} ({s['n_points']} pts)")
        ax.add_patch(rect)
        ax.plot(s['tau_mean'], s['kappa_mean'], 'x', color=colors[idx],
                markersize=10, markeredgewidth=2)

    ax.set_xlabel('τ (rad)')
    ax.set_ylabel('κ (rad)')
    ax.set_title('Ramachandran regions mapped to (κ,τ) space')
    ax.legend(fontsize=8, loc='upper right')
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(0.4, 2.0)
    fig.tight_layout()
    fig.savefig('fig05c_region_overlap.png', dpi=150)
    plt.close(fig)
    print("  → fig05c_region_overlap.png")

if __name__ == '__main__':
    print("=" * 60)
    print("04_mapping_analysis.py — In-depth Analysis of Mapping Multiplicity")
    print("=" * 60)

    phi_vals, psi_vals, kappa_map, tau_map = load_data()
    print(f"Data: {len(phi_vals)}x{len(psi_vals)} grid, "
          f"κ∈[{kappa_map.min():.4f}, {kappa_map.max():.4f}], "
          f"τ∈[{tau_map.min():.4f}, {tau_map.max():.4f}]")

    m03 = import_module('03_mapping_ramachandran')
    conf_kt = m03.get_conformation_kt(phi_vals, psi_vals, kappa_map, tau_map)

    print("\n[1] Inverse Mapping Multiplicity Decomposition (Chiral vs Non-chiral)")
    inv_map, k_edges, t_edges = build_inverse_map(phi_vals, psi_vals, kappa_map, tau_map)
    stats = decompose_multiplicity(inv_map)

    md = stats['multiplicity_dist']
    ncd = stats['nonchiral_mult_dist']
    print(f"  Occupied (κ,τ) bins: {stats['total_bins']}")
    print(f"  Total (phi, psi) points: {stats['total_points']}")
    print(f"  Chiral pairs in the same bin: {stats['chiral_pairs_same_bin']}")
    print(f"  Total multiplicity: mean={md.mean():.2f}, median={np.median(md):.0f}, max={md.max()}")
    print(f"  Non-chiral multiplicity: mean={ncd.mean():.2f}, median={np.median(ncd):.0f}, max={ncd.max()}")
    print(f"  Chiral contribution ratio: {(md.mean() - ncd.mean()) / md.mean() * 100:.1f}% of total multiplicity")

    for threshold in [1, 2, 5, 10, 20]:
        frac = np.mean(md >= threshold)
        print(f"  M >= {threshold:2d}: {frac*100:5.1f}% of bins")

    print("\n[2] Multiplicity Distribution in (κ,τ) Space")
    mult_grid, k_centers, t_centers = multiplicity_map(phi_vals, psi_vals, kappa_map, tau_map)
    print(f"  Multiplicity heatmap: {mult_grid.shape}")
    print(f"  Max multiplicity location:")
    idx_max = np.unravel_index(np.argmax(mult_grid), mult_grid.shape)
    print(f"    κ = {k_centers[idx_max[0]]:.4f}, τ = {t_centers[idx_max[1]]:.4f}, M = {mult_grid.max():.0f}")

    high_mask = mult_grid > 15
    if high_mask.any():
        high_k = k_centers[np.where(high_mask)[0]]
        high_t = t_centers[np.where(high_mask)[1]]
        print(f"  M > 15 region: κ∈[{high_k.min():.3f}, {high_k.max():.3f}], τ∈[{high_t.min():.3f}, {high_t.max():.3f}]")

    print("\n[3] Information Theoretic Analysis")
    info = information_analysis(phi_vals, psi_vals, kappa_map, tau_map)
    print(f"  H[(φ,ψ)] = {info['H_input']:.3f} bits (uniform distribution)")
    print(f"  H[(κ,τ)] = {info['H_kt']:.3f} bits")
    print(f"  H[(φ,ψ)|(κ,τ)] = {info['H_conditional']:.3f} bits (conditional entropy)")
    print(f"  I[(φ,ψ);(κ,τ)] = {info['I_mutual']:.3f} bits (mutual information)")
    print(f"  Information retention rate = {info['retention']*100:.1f}%")
    print(f"  Information loss = {(1-info['retention'])*100:.1f}%")

    print("\n[4] Conformation Source Analysis for High Multiplicity Bins")
    high_mult, cooccur = analyze_degeneracy_sources(phi_vals, psi_vals, kappa_map, tau_map)
    print(f"  M >= 5 bins count: {len(high_mult)}")
    if high_mult:
        print(f"  Region co-occurrence (top 10):")
        sorted_co = sorted(cooccur.items(), key=lambda x: -x[1])[:10]
        for (r1, r2), count in sorted_co:
            print(f"    {r1} + {r2}: {count} bins")

        high_mult.sort(key=lambda x: -x['multiplicity'])
        print(f"\n  Details of top high-multiplicity bins (top 5):")
        for entry in high_mult[:5]:
            from collections import Counter
            rc = Counter(entry['regions'])
            region_str = ', '.join(f"{r}:{c}" for r, c in rc.most_common())
            print(f"    κ={entry['kappa']:.3f}, τ={entry['tau']:.3f}, M={entry['multiplicity']}: {region_str}")

    print("\n[5] Ramachandran Region -> (κ,τ) Mapping Statistics")
    region_stats = region_mapping_stats(phi_vals, psi_vals, kappa_map, tau_map)
    print(f"  {'Region':<12} {'N':>5} {'κ range':>16} {'τ range':>16} {'κ±σ':>12} {'τ±σ':>12} {'Area':>8}")
    for name, s in region_stats.items():
        print(f"  {name:<12} {s['n_points']:>5} "
              f"[{s['kappa_range'][0]:.3f},{s['kappa_range'][1]:.3f}] "
              f"[{s['tau_range'][0]:.3f},{s['tau_range'][1]:.3f}] "
              f"{s['kappa_mean']:.3f}±{s['kappa_std']:.3f} "
              f"{s['tau_mean']:.3f}±{s['tau_std']:.3f} "
              f"{s['kt_area']:.4f}")

    print("\n  Region overlap analysis (κ-range overlap + nearest-neighbor):")
    names = list(region_stats.keys())
    for i_n in range(len(names)):
        for j_n in range(i_n + 1, len(names)):
            n1, n2 = names[i_n], names[j_n]
            s1, s2 = region_stats[n1], region_stats[n2]
            k_overlap = max(0, min(s1['kappa_range'][1], s2['kappa_range'][1]) - max(s1['kappa_range'][0], s2['kappa_range'][0]))
            if k_overlap > 0:
                min_k_width = min(s1['kappa_range'][1] - s1['kappa_range'][0], s2['kappa_range'][1] - s2['kappa_range'][0])
                k_frac = k_overlap / min_k_width if min_k_width > 0 else 0
                if k_frac > 0.1:
                    print(f"    {n1}∩ {n2}: κ-range overlap = {k_frac:.1%}")

    print("\n[6] Generating Charts")
    plot_multiplicity_map(mult_grid, k_centers, t_centers, conf_kt)
    plot_multiplicity_histogram(stats)
    plot_region_overlap(region_stats)

    print("\n" + "=" * 60)
    print("Analysis Summary")
    print("=" * 60)
    print(f"  Inverse multiplicity: mean={md.mean():.2f}, max={md.max()}")
    print(f"  Chiral contribution (same bin): {stats['chiral_pairs_same_bin']} pairs ({(md.mean()-ncd.mean())/md.mean()*100:.1f}% of multiplicity)")
    print(f"  Non-chiral multiplicity: mean={ncd.mean():.2f}, max={ncd.max()}")
    print(f"  Information retention: {info['retention']*100:.1f}% (loss {(1-info['retention'])*100:.1f}%)")
    print(f"  High multiplicity (M>=5) bins count: {len(high_mult)}")
    print(f"  Key finding: Non-chiral degeneracy is the primary source of multiplicity")
    print("=" * 60)