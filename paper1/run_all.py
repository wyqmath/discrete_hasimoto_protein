import numpy as np
import json, os, sys, random, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlretrieve
from urllib.error import URLError

sys.path.insert(0, os.path.dirname(__file__))
from pipeline import (parse_ss_from_pdb, get_ss_per_residue,
                       exact_decomposition, geometry_dominance,
                       dispersion_rmse_by_ss, vre_only_recursion)
from phase2_forward import (parse_pdb, compute_geometry, BETA)

PISCES_FILE = 'cullpdb_pc25.0_res0.0-2.0_noBrks_noDsdr_len40-300_R0.2_Xray_d2026_02_12_chains2004'
SCOPE_FILE  = 'dir.cla.scope.2.08.txt'
PDB_DIR     = 'pdb_files'
OUTPUT_JSON = 'results_all.json'
SCOP_LABELS = {'a': 'all-alpha', 'b': 'all-beta', 'c': 'alpha/beta', 'd': 'alpha+beta'}
NUM_THREADS = 32

def load_scope_fixed(filepath):
    scope = {}
    with open(filepath, encoding='utf-8') as f:
        for ln in f:
            if ln.startswith('#') or not ln.strip(): continue
            tab = ln.split('\t')
            if len(tab) < 4: continue
            pdb = tab[1].strip().upper()
            chain_field = tab[2].strip()
            ch = chain_field.split(':')[0] if ':' in chain_field else chain_field
            cls = tab[3].strip()[0] if tab[3].strip() else ''
            if cls in SCOP_LABELS:
                key = pdb + ch
                if key not in scope:
                    scope[key] = cls
    return scope

def load_pisces(filepath):
    entries = []
    with open(filepath, encoding='utf-8') as f:
        f.readline()
        for ln in f:
            parts = ln.split()
            if not parts: continue
            cid = parts[0]
            pdb_id = cid[:4].upper()
            chain  = cid[4:]
            length = int(parts[1])
            resol  = float(parts[3])
            entries.append({'chain_id': cid, 'pdb_id': pdb_id, 'chain': chain,
                            'length': length, 'resolution': resol})
    return entries

def match_all(pisces, scope):
    matched = []
    for e in pisces:
        key = e['pdb_id'] + e['chain']
        if key in scope:
            e['scop_class'] = scope[key]
            e['label'] = SCOP_LABELS[scope[key]]
            matched.append(e)
    return matched

def download_one(pdb_id):
    path = os.path.join(PDB_DIR, f'{pdb_id}.pdb')
    if os.path.exists(path):
        return 'skip'
    url = f'https://files.rcsb.org/download/{pdb_id}.pdb'
    try:
        urlretrieve(url, path)
        return 'ok'
    except Exception:
        return 'fail'

def download_missing(pdb_ids):
    missing = [p for p in pdb_ids if not os.path.exists(os.path.join(PDB_DIR, f'{p}.pdb'))]
    if not missing:
        print(f"  All {len(pdb_ids)} PDB files already exist")
        return
    print(f"  Downloading {len(missing)} missing PDB files...")
    ok = fail = 0
    with ThreadPoolExecutor(max_workers=NUM_THREADS) as ex:
        for r in ex.map(download_one, missing):
            if r == 'ok': ok += 1
            elif r == 'fail': fail += 1
    print(f"  Download complete: ok={ok} fail={fail}")

def analyze_one_safe(entry):
    pdb_id = entry['pdb_id']
    chain  = entry['chain']
    pdb_path = os.path.join(PDB_DIR, f'{pdb_id}.pdb')
    if not os.path.exists(pdb_path):
        return None
    try:
        coords, resnames = parse_pdb(pdb_path, chain)
        N = len(resnames)
        if N < 10:
            return None
        kappa, tau, bl = compute_geometry(coords)
        L = min(len(kappa), len(tau))
        if L < 6:
            return None
        beta_arr = np.array([BETA.get(r, 1.0) for r in resnames])
        beta_inner = beta_arr[1:N-1][:L]

        V_re, V_im, bp_a, bm_a, err = exact_decomposition(kappa, tau, beta_inner, L)

        mean_vim = np.mean(np.abs(V_im))
        mean_vre = np.mean(np.abs(V_re))
        ratio = mean_vim / mean_vre if mean_vre > 1e-15 else np.nan

        corr_geom = geometry_dominance(kappa, tau, resnames, V_re)

        ss = get_ss_per_residue(pdb_path, chain, N)
        n_h = ss.count('H'); n_e = ss.count('E'); n_c = ss.count('C')
        disp = dispersion_rmse_by_ss(kappa, tau, V_re, bp_a, bm_a, ss, L)

        rmsd_vre = vre_only_recursion(kappa, tau, bl, coords, resnames, L)

        result = {
            'pdb_id': pdb_id,
            'chain': chain,
            'chain_id': entry['chain_id'],
            'scop_class': entry['scop_class'],
            'label': entry['label'],
            'N': N,
            'L': L,
            'length': entry['length'],
            'resolution': entry['resolution'],
            'decomp_err': float(err),
            'vim_vre_ratio': float(ratio),
            'mean_vim': float(mean_vim),
            'mean_vre': float(mean_vre),
            'geom_corr': float(corr_geom),
            'disp_H': float(disp['H'][0]) if not np.isnan(disp['H'][0]) else None,
            'disp_E': float(disp['E'][0]) if not np.isnan(disp['E'][0]) else None,
            'disp_C': float(disp['C'][0]) if not np.isnan(disp['C'][0]) else None,
            'disp_ALL': float(disp['ALL'][0]) if not np.isnan(disp['ALL'][0]) else None,
            'n_H': n_h, 'n_E': n_e, 'n_C': n_c,
            'disp_nH': disp['H'][1], 'disp_nE': disp['E'][1],
            'disp_nC': disp['C'][1],
            'vre_rmsd': float(rmsd_vre),
            'V_re': V_re.tolist(),
            'V_im': V_im.tolist(),
            'kappa_deg': np.degrees(kappa[:L]).tolist(),
            'tau_deg': np.degrees(tau[:L]).tolist(),
            'ss': ss,
        }
        return result
    except Exception as e:
        return None

def main():
    t0 = time.time()
    os.makedirs(PDB_DIR, exist_ok=True)

    print("=" * 70)
    print("  Step 1: Loading PISCES + SCOPe (Corrected Match)")
    print("=" * 70)
    scope = load_scope_fixed(SCOPE_FILE)
    pisces = load_pisces(PISCES_FILE)
    matched = match_all(pisces, scope)
    cls_cnt = Counter(e['scop_class'] for e in matched)
    print(f"  PISCES: {len(pisces)} SCOPe keys: {len(scope)}")
    print(f"  Matched: {len(matched)} (a={cls_cnt['a']} b={cls_cnt['b']} "
          f"c={cls_cnt['c']} d={cls_cnt['d']})")

    print("\n" + "=" * 70)
    print("  Step 2: Downloading Missing PDBs")
    print("=" * 70)
    pdb_ids = list(set(e['pdb_id'] for e in matched))
    download_missing(pdb_ids)

    print("\n" + "=" * 70)
    print(f"  Step 3: Analyzing {len(matched)} proteins")
    print("=" * 70)
    results = []
    fail = 0
    for i, entry in enumerate(matched):
        r = analyze_one_safe(entry)
        if r is not None:
            results.append(r)
        else:
            fail += 1
        if (i + 1) % 100 == 0 or i + 1 == len(matched):
            print(f"  [{i+1}/{len(matched)}] ok={len(results)} fail={fail}")

    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

    dt = time.time() - t0
    cls_ok = Counter(r['scop_class'] for r in results)
    print(f"\n{'=' * 70}")
    print(f"  Done! {len(results)} proteins, time taken: {dt:.1f}s")
    print(f"  a={cls_ok.get('a',0)} b={cls_ok.get('b',0)} "
          f"c={cls_ok.get('c',0)} d={cls_ok.get('d',0)}")
    print(f"  Saved to: {OUTPUT_JSON}")
    print(f"{'=' * 70}")

if __name__ == '__main__':
    main()