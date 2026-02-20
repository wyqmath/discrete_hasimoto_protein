import json, os, sys, random, time
import numpy as np
from collections import defaultdict
from itertools import combinations
from scipy.stats import pearsonr, mannwhitneyu
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tmtools

sys.path.insert(0, os.path.dirname(__file__))
from phase2_forward import parse_pdb, compute_geometry, BETA
from pipeline import exact_decomposition, get_ss_per_residue

plt.rcParams.update({
    'font.size': 9, 'axes.labelsize': 10, 'axes.titlesize': 10,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 8, 'figure.dpi': 600,
    'font.family': 'sans-serif',
    'savefig.dpi': 600,
})
SCOP_COLORS = {'a': '#E74C3C', 'b': '#3498DB', 'c': '#2ECC71', 'd': '#F39C12'}
SCOP_NAMES  = {'a': 'all-α', 'b': 'all-β', 'c': 'α/β', 'd': 'α+β'}
OUT_DIR     = 'figures'
PDB_DIR     = 'pdb_files'
SCOPE_FILE  = 'dir.cla.scope.2.08.txt'
RESULTS_JSON = 'results_all.json'

def load_scop_hierarchy():
    scope = {}
    with open(SCOPE_FILE, encoding='utf-8') as f:
        for ln in f:
            if ln.startswith('#') or not ln.strip():
                continue
            tab = ln.split('\t')
            if len(tab) < 4:
                continue
            pdb = tab[1].strip().upper()
            ch = tab[2].strip().split(':')[0]
            scop_id = tab[3].strip()
            parts = scop_id.split('.')
            if len(parts) >= 3:
                key = pdb + ch
                if key not in scope:
                    scope[key] = {
                        'sf': '.'.join(parts[:3]),
                        'fold': '.'.join(parts[:2]),
                        'full': scop_id,
                    }
    return scope

def load_proteins():
    with open(RESULTS_JSON, encoding='utf-8') as f:
        data = json.load(f)
    scop_hier = load_scop_hierarchy()

    proteins = []
    for d in data:
        key = d['pdb_id'] + d['chain']
        if key not in scop_hier:
            continue
        h = scop_hier[key]
        pdb_path = os.path.join(PDB_DIR, f"{d['pdb_id']}.pdb")
        if not os.path.exists(pdb_path):
            continue
        d['sf'] = h['sf']
        d['fold'] = h['fold']
        d['scop_full'] = h['full']
        d['pdb_path'] = pdb_path
        proteins.append(d)
    return proteins

def build_pairs(proteins, n_neg=5000, seed=42):
    sf_groups = defaultdict(list)
    for i, p in enumerate(proteins):
        sf_groups[p['sf']].append(i)

    pos_pairs = []
    for sf, indices in sf_groups.items():
        if len(indices) < 2:
            continue
        for i, j in combinations(indices, 2):
            pos_pairs.append((i, j))

    fold_map = {}
    for i, p in enumerate(proteins):
        fold_map[i] = p['fold']

    rng = random.Random(seed)
    idx_list = list(range(len(proteins)))
    lengths = {i: proteins[i]['N'] for i in idx_list}

    attempts = 0
    neg_pairs = []
    max_attempts = n_neg * 50
    while len(neg_pairs) < n_neg and attempts < max_attempts:
        i = rng.choice(idx_list)
        j = rng.choice(idx_list)
        if i >= j:
            attempts += 1
            continue
        if fold_map[i] == fold_map[j]:
            attempts += 1
            continue
        if abs(lengths[i] - lengths[j]) > 20:
            attempts += 1
            continue
        neg_pairs.append((i, j))
        attempts += 1

    neg_pairs = list(set(neg_pairs))
    if len(neg_pairs) > n_neg:
        neg_pairs = rng.sample(neg_pairs, n_neg)

    return pos_pairs, neg_pairs

def get_ca_coords_and_seq(pdb_path, chain):
    aa3to1 = {
        'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C',
        'GLN':'Q','GLU':'E','GLY':'G','HIS':'H','ILE':'I',
        'LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P',
        'SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V',
    }
    coords = []
    seq = []
    seen = set()
    with open(pdb_path) as f:
        for ln in f:
            if ln.startswith('ATOM') and ln[12:16].strip() == 'CA':
                if chain and ln[21] != chain:
                    continue
                res_seq = int(ln[22:26])
                if res_seq in seen:
                    continue
                seen.add(res_seq)
                coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                resname = ln[17:20].strip()
                seq.append(aa3to1.get(resname, 'X'))
    return np.array(coords), ''.join(seq)

def compute_pair_stats(p1, p2, proteins):
    d1, d2 = proteins[p1], proteins[p2]

    coords1, seq1 = get_ca_coords_and_seq(d1['pdb_path'], d1['chain'])
    coords2, seq2 = get_ca_coords_and_seq(d2['pdb_path'], d2['chain'])

    if len(coords1) < 5 or len(coords2) < 5:
        return None

    try:
        result = tmtools.tm_align(coords1, coords2, seq1, seq2)
    except Exception:
        return None

    tm_score = max(result.tm_norm_chain1, result.tm_norm_chain2)
    seqM = result.seqM 

    seqxA = result.seqxA
    seqyA = result.seqyA

    idx1, idx2 = [], []
    pos1, pos2 = 0, 0
    for k in range(len(seqxA)):
        is_gap1 = (seqxA[k] == '-')
        is_gap2 = (seqyA[k] == '-')
        if not is_gap1 and not is_gap2 and k < len(seqM) and seqM[k] == ':':
            idx1.append(pos1)
            idx2.append(pos2)
        if not is_gap1:
            pos1 += 1
        if not is_gap2:
            pos2 += 1

    L_ali = len(idx1)
    if L_ali < 10:
        return None

    vre1 = np.array(d1['V_re'])
    vre2 = np.array(d2['V_re'])

    ali_vre1, ali_vre2 = [], []
    for r1, r2 in zip(idx1, idx2):
        vi1 = r1 - 1 
        vi2 = r2 - 1
        if 0 <= vi1 < len(vre1) and 0 <= vi2 < len(vre2):
            ali_vre1.append(vre1[vi1])
            ali_vre2.append(vre2[vi2])

    if len(ali_vre1) < 10:
        return None

    ali_vre1 = np.array(ali_vre1)
    ali_vre2 = np.array(ali_vre2)

    rho, pval = pearsonr(ali_vre1, ali_vre2)

    n_identical = 0
    pos1, pos2 = 0, 0
    for k in range(len(seqxA)):
        is_gap1 = (seqxA[k] == '-')
        is_gap2 = (seqyA[k] == '-')
        if not is_gap1 and not is_gap2:
            if seqxA[k] == seqyA[k]:
                n_identical += 1
        if not is_gap1:
            pos1 += 1
        if not is_gap2:
            pos2 += 1
    seq_id = n_identical / L_ali if L_ali > 0 else 0.0

    return {
        'rho_V': float(rho),
        'tm_score': float(tm_score),
        'seq_id': float(seq_id),
        'L_ali': L_ali,
        'pdb1': d1['pdb_id'],
        'pdb2': d2['pdb_id'],
    }

def run_all_pairs(proteins, pos_pairs, neg_pairs):
    print(f"\n  Calculating positive group ({len(pos_pairs)} pairs)...")
    pos_results = []
    for k, (i, j) in enumerate(pos_pairs):
        r = compute_pair_stats(i, j, proteins)
        if r is not None:
            r['group'] = 'positive'
            r['sf'] = proteins[i]['sf']
            pos_results.append(r)
        if (k + 1) % 200 == 0:
            print(f"    [{k+1}/{len(pos_pairs)}] ok={len(pos_results)}")
    print(f"    Positive group finished: {len(pos_results)}/{len(pos_pairs)} valid")

    print(f"\n  Calculating negative group ({len(neg_pairs)} pairs)...")
    neg_results = []
    for k, (i, j) in enumerate(neg_pairs):
        r = compute_pair_stats(i, j, proteins)
        if r is not None:
            r['group'] = 'negative'
            neg_results.append(r)
        if (k + 1) % 500 == 0:
            print(f"    [{k+1}/{len(neg_pairs)}] ok={len(neg_results)}")
    print(f"    Negative group finished: {len(neg_results)}/{len(neg_pairs)} valid")

    return pos_results, neg_results

def plot_figure(pos_results, neg_results):
    os.makedirs(OUT_DIR, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.2))

    neg_tm = [r['tm_score'] for r in neg_results]
    neg_rho = [r['rho_V'] for r in neg_results]
    pos_tm = [r['tm_score'] for r in pos_results]
    pos_rho = [r['rho_V'] for r in pos_results]

    ax1.scatter(neg_tm, neg_rho, s=4, alpha=0.15, color='#95A5A6',
                label=f'Diff. fold (n={len(neg_results)})', zorder=1, rasterized=True)
    ax1.scatter(pos_tm, pos_rho, s=8, alpha=0.5, color='#E74C3C',
                label=f'Same SF (n={len(pos_results)})', zorder=2, edgecolors='none')

    ax1.set_xlabel('TM-score')
    ax1.set_ylabel(r'$\rho_V$ (Pearson corr. of $V_{re}$)')
    ax1.set_title('(a)', fontsize=10)
    ax1.legend(fontsize=7, loc='upper left', framealpha=0.9, markerscale=2)
    ax1.set_xlim(-0.05, 1.05)
    ax1.set_ylim(-1.05, 1.05)
    ax1.axhline(0, color='gray', lw=0.3, ls='--')
    ax1.axvline(0.5, color='gray', lw=0.3, ls=':')

    bins = np.linspace(-1, 1, 40)
    ax2.hist(neg_rho, bins=bins, alpha=0.5, color='#95A5A6',
             label='Diff. fold', edgecolor='white', lw=0.3, density=True)
    ax2.hist(pos_rho, bins=bins, alpha=0.6, color='#E74C3C',
             label='Same SF', edgecolor='white', lw=0.3, density=True)

    pos_mean, pos_std = np.mean(pos_rho), np.std(pos_rho)
    neg_mean, neg_std = np.mean(neg_rho), np.std(neg_rho)
    ax2.axvline(pos_mean, color='#C0392B', ls='--', lw=1.0)
    ax2.axvline(neg_mean, color='#7F8C8D', ls='--', lw=1.0)
    ax2.text(0.97, 0.97,
             f'Same SF: $\\mu$={pos_mean:.2f}±{pos_std:.2f}\n'
             f'Diff. fold: $\\mu$={neg_mean:.2f}±{neg_std:.2f}',
             transform=ax2.transAxes, fontsize=6.5, va='top', ha='right',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.6))

    stat, pval = mannwhitneyu(pos_rho, neg_rho, alternative='greater')
    if pval == 0.0:
        pval_str = r'$p \approx 0$'
    elif pval < 1e-10:
        exp = int(np.floor(np.log10(pval)))
        pval_str = f'$p < 10^{{{exp}}}$'
    else:
        pval_str = f'$p = {pval:.2e}$'
    ax2.text(0.97, 0.72, f'Mann-Whitney U\n{pval_str}',
             transform=ax2.transAxes, fontsize=7, va='top', ha='right',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.6))

    ax2.set_xlabel(r'$\rho_V$ (Pearson corr. of $V_{re}$)')
    ax2.set_ylabel('Density')
    ax2.set_title('(b)', fontsize=10)
    ax2.legend(fontsize=7, loc='upper left', framealpha=0.9)

    fig.tight_layout()
    out_path = f'{OUT_DIR}/fig_vre_follows_fold.png'
    fig.savefig(out_path, bbox_inches='tight')
    print(f"\n  Figure saved: {out_path}")
    plt.close(fig)

    return stat, pval

def print_report(pos_results, neg_results, stat, pval):
    pos_rho = [r['rho_V'] for r in pos_results]
    neg_rho = [r['rho_V'] for r in neg_results]
    pos_tm = [r['tm_score'] for r in pos_results]
    pos_seq = [r['seq_id'] for r in pos_results]

    print(f"\n{'='*60}")
    print(f"  Supplementary Experiment Results: V_re follows fold")
    print(f"{'='*60}")
    print(f"  Positive group (same superfamily) pairs: {len(pos_results)}")
    print(f"  Negative group (different fold) pairs:      {len(neg_results)}")
    print(f"  Positive group ρ_V: {np.mean(pos_rho):.3f}± {np.std(pos_rho):.3f}")
    print(f"  Negative group ρ_V: {np.mean(neg_rho):.3f}± {np.std(neg_rho):.3f}")
    print(f"  Mann-Whitney U = {stat:.0f}, p = {pval:.2e}")
    print(f"  Positive group TM-score: {np.min(pos_tm):.3f} - {np.max(pos_tm):.3f}"
          f" (mean={np.mean(pos_tm):.3f})")
    print(f"  Positive group seq_id: {np.min(pos_seq):.3f} - {np.max(pos_seq):.3f}"
          f" (mean={np.mean(pos_seq):.3f})")
    print(f"{'='*60}")

def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    print("="*60)
    print("  Supplementary Experiment: V_re follows fold, not sequence")
    print("="*60)

    print("\n  [1] Loading protein data...")
    proteins = load_proteins()
    print(f"      {len(proteins)} proteins (including SCOP hierarchy)")

    print("\n  [2] Constructing protein pairs...")
    pos_pairs, neg_pairs = build_pairs(proteins, n_neg=5000)
    print(f"      Positive: {len(pos_pairs)} pairs (same superfamily)")
    print(f"      Negative: {len(neg_pairs)} pairs (diff fold, |ΔL|≤20)")

    print("\n  [3] TM-align + V_re calculation...")
    pos_results, neg_results = run_all_pairs(proteins, pos_pairs, neg_pairs)

    all_results = pos_results + neg_results
    cache_path = os.path.join(OUT_DIR, 'vre_fold_pairs.json')
    with open(cache_path, 'w') as f:
        json.dump(all_results, f, indent=1)
    print(f"  Intermediate results saved: {cache_path}")

    print("\n  [4] Plotting...")
    stat, pval = plot_figure(pos_results, neg_results)

    print_report(pos_results, neg_results, stat, pval)

    dt = time.time() - t0
    print(f"\n  Total time: {dt:.1f}s")

if __name__ == '__main__':
    main()