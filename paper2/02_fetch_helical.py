import os
import sys
import json
import numpy as np
import requests
import time
from importlib import import_module

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_core = import_module('00_core_math')
parse_pdb = _core.parse_pdb
compute_geometry = _core.compute_geometry
full_analysis = _core.full_analysis

CORE_SYSTEMS = {
    '2MLT': {'name': 'Melittin',    'chain': 'A', 'expected_len': 26, 'method': 'XRAY'},
    '2MAG': {'name': 'Magainin-2',  'chain': 'A', 'expected_len': 23, 'method': 'NMR'},
    '2K6O': {'name': 'LL-37',       'chain': 'A', 'expected_len': 37, 'method': 'NMR'},
}

EXISTING_PDB_DIR = 'helical_dataset'
OUTPUT_DIR = 'helical_dataset'
PDB_URL = "https://files.rcsb.org/download/{}.pdb"

MIN_LEN = 20
MAX_LEN = 50
MIN_HELIX_FRAC = 0.85
MAX_RESOLUTION = 2.0

def download_pdb(pdb_id, dest_dir):
    path = os.path.join(dest_dir, f'{pdb_id}.pdb')
    if os.path.exists(path):
        return path
    url = PDB_URL.format(pdb_id)
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200:
                with open(path, 'w') as f:
                    f.write(r.text)
                return path
        except Exception as e:
            if attempt == 2:
                print(f"  FAILED to download {pdb_id}: {e}")
                return None
            time.sleep(2)
    return None

def parse_pdb_extended(path, chain=None, model=1):
    coords, resnames, res_seqs = [], [], []
    helix_ranges = []
    sheet_ranges = []

    current_model = 0 if model else None
    in_target_model = (model is None)
    seen_model = False
    seen_res = set()

    with open(path) as f:
        for ln in f:
            if ln.startswith('HELIX'):
                ch = ln[19].strip()
                if chain is None or ch == chain:
                    try:
                        s = int(ln[21:25])
                        e = int(ln[33:37])
                        helix_ranges.append((s, e))
                    except ValueError:
                        pass
            elif ln.startswith('SHEET'):
                ch = ln[21].strip()
                if chain is None or ch == chain:
                    try:
                        s = int(ln[22:26])
                        e = int(ln[33:37])
                        sheet_ranges.append((s, e))
                    except ValueError:
                        pass
            elif ln.startswith('MODEL'):
                seen_model = True
                current_model = int(ln[6:].strip())
                in_target_model = (current_model == model)
            elif ln.startswith('ENDMDL'):
                if in_target_model and seen_model:
                    break
            elif ln.startswith('ATOM') and ln[12:16].strip() == 'CA':
                if not in_target_model and seen_model:
                    continue
                if chain and ln[21] != chain:
                    continue
                alt = ln[16]
                res_seq = int(ln[22:26])
                if res_seq in seen_res:
                    continue
                if alt not in (' ', 'A', ''):
                    continue
                seen_res.add(res_seq)
                coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
                resnames.append(ln[17:20].strip())
                res_seqs.append(res_seq)

    if not coords:
        return None, None, None, [], []
    return np.array(coords), resnames, res_seqs, helix_ranges, sheet_ranges

def compute_helix_fraction(res_seqs, helix_ranges):
    if not res_seqs:
        return 0.0
    n_helix = 0
    for r in res_seqs:
        for s, e in helix_ranges:
            if s <= r <= e:
                n_helix += 1
                break
    return n_helix / len(res_seqs)

def get_chains_from_pdb(path):
    chains = set()
    with open(path) as f:
        for ln in f:
            if ln.startswith('ATOM') and ln[12:16].strip() == 'CA':
                chains.add(ln[21])
    return sorted(chains)

def screen_existing_pdbs(pdb_dir, min_len=MIN_LEN, max_len=MAX_LEN, min_helix=MIN_HELIX_FRAC):
    results = []
    pdb_files = sorted([f for f in os.listdir(pdb_dir) if f.endswith('.pdb')])
    print(f"  Scanning {len(pdb_files)} PDB files in {pdb_dir}...")

    for i, fname in enumerate(pdb_files):
        path = os.path.join(pdb_dir, fname)
        pdb_id = fname.replace('.pdb', '')
        chains = get_chains_from_pdb(path)

        for ch in chains:
            coords, resnames, res_seqs, helices, sheets = parse_pdb_extended(path, chain=ch, model=1)
            if coords is None:
                continue
            n = len(coords)
            if n < min_len or n > max_len:
                continue
            hfrac = compute_helix_fraction(res_seqs, helices)
            if hfrac < min_helix:
                continue
            results.append({
                'pdb_id': pdb_id,
                'chain': ch,
                'length': n,
                'helix_frac': hfrac,
                'source': 'existing',
                'path': path,
            })

        if (i + 1) % 100 == 0:
            print(f"    ... {i+1}/{len(pdb_files)} scanned, {len(results)} hits so far")

    print(f"  Found {len(results)} chains with helix >{min_helix*100:.0f}% and length {min_len}-{max_len}")
    return results

def search_rcsb_helical(min_len=20, max_len=50, max_results=100):
    query = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "entity_poly.rcsb_entity_polymer_type",
                        "operator": "exact_match",
                        "value": "Protein"
                    }
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.polymer_entity_count_protein",
                        "operator": "equals",
                        "value": 1
                    }
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "entity_poly.rcsb_sample_sequence_length",
                        "operator": "range",
                        "value": {"from": min_len, "to": max_len}
                    }
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "less_or_equal",
                        "value": 2.0
                    }
                }
            ]
        },
        "return_type": "entry",
        "request_options": {
            "results_content_type": ["experimental"],
            "paginate": {"start": 0, "rows": max_results},
            "sort": [{"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}]
        }
    }

    url = "https://search.rcsb.org/rcsbsearch/v2/query"
    try:
        r = requests.post(url, json=query, timeout=30)
        if r.status_code == 200:
            data = r.json()
            pdb_ids = [hit['identifier'] for hit in data.get('result_set', [])]
            total = data.get('total_count', 0)
            print(f"  RCSB search: {total} total hits, retrieved {len(pdb_ids)}")
            return pdb_ids
        else:
            print(f"  RCSB search failed: {r.status_code}")
            return []
    except Exception as e:
        print(f"  RCSB search error: {e}")
        return []

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    dataset = []

    print("=" * 70)
    print("Step 1: Download core helical peptides")
    print("=" * 70)

    for pdb_id, info in CORE_SYSTEMS.items():
        path = download_pdb(pdb_id, OUTPUT_DIR)
        if path is None:
            print(f"  ERROR: Cannot download {pdb_id}")
            continue

        coords, resnames, res_seqs, helices, sheets = parse_pdb_extended(path, chain=info['chain'], model=1)
        if coords is None:
            print(f"  ERROR: Cannot parse {pdb_id} chain {info['chain']}")
            continue

        n = len(coords)
        hfrac = compute_helix_fraction(res_seqs, helices)

        print(f"  {pdb_id} ({info['name']}): {n} residues, helix={hfrac*100:.1f}%, method={info['method']}")

        dataset.append({
            'pdb_id': pdb_id,
            'chain': info['chain'],
            'name': info['name'],
            'length': n,
            'helix_frac': hfrac,
            'method': info['method'],
            'source': 'core',
            'path': path,
        })

    print("\n" + "=" * 70)
    print("Step 2: Screen existing PDB files for helical chains")
    print("=" * 70)

    if os.path.isdir(EXISTING_PDB_DIR):
        existing_hits = screen_existing_pdbs(EXISTING_PDB_DIR)
        core_ids = set(CORE_SYSTEMS.keys())
        existing_hits = [h for h in existing_hits if h['pdb_id'] not in core_ids]
        print(f"  After excluding core systems: {len(existing_hits)} chains")
        dataset.extend(existing_hits)
    else:
        print(f"  {EXISTING_PDB_DIR} not found, skipping")

    current_count = len(dataset)
    target = 50
    print(f"\n{'=' * 70}")
    print(f"Step 3: RCSB search for additional helical peptides")
    print(f"  Current: {current_count} chains, target: {target}")
    print("=" * 70)

    if current_count < target:
        rcsb_ids = search_rcsb_helical(max_results=200)
        have_ids = set(d['pdb_id'] for d in dataset)
        new_ids = [pid for pid in rcsb_ids if pid not in have_ids]
        print(f"  New PDB IDs to check: {len(new_ids)}")

        added = 0
        for pdb_id in new_ids:
            if current_count + added >= target:
                break
            path = download_pdb(pdb_id, OUTPUT_DIR)
            if path is None:
                continue
            chains = get_chains_from_pdb(path)
            for ch in chains:
                coords, resnames, res_seqs, helices, sheets = parse_pdb_extended(path, chain=ch, model=1)
                if coords is None:
                    continue
                n = len(coords)
                if n < MIN_LEN or n > MAX_LEN:
                    continue
                hfrac = compute_helix_fraction(res_seqs, helices)
                if hfrac < MIN_HELIX_FRAC:
                    continue
                dataset.append({
                    'pdb_id': pdb_id,
                    'chain': ch,
                    'length': n,
                    'helix_frac': hfrac,
                    'source': 'rcsb_search',
                    'path': path,
                })
                added += 1
                print(f"    + {pdb_id}:{ch} len={n} helix={hfrac*100:.1f}%")
                if current_count + added >= target:
                    break

        print(f"  Added {added} chains from RCSB search")

    print(f"\n{'=' * 70}")
    print(f"Step 4: Extract Cα coordinates and compute Hasimoto quantities")
    print(f"  Total chains in dataset: {len(dataset)}")
    print("=" * 70)

    final_data = []
    for i, entry in enumerate(dataset):
        path = entry['path']
        ch = entry.get('chain', 'A')
        coords, resnames, res_seqs, helices, sheets = parse_pdb_extended(path, chain=ch, model=1)
        if coords is None or len(coords) < 5:
            print(f"  SKIP {entry['pdb_id']}:{ch} — too few atoms")
            continue

        analysis = full_analysis(coords)

        record = {
            'pdb_id': entry['pdb_id'],
            'chain': ch,
            'name': entry.get('name', ''),
            'length': len(coords),
            'helix_frac': entry['helix_frac'],
            'source': entry['source'],
            'method': entry.get('method', ''),
            'coords': coords,
            'resnames': resnames,
            'res_seqs': res_seqs,
            'kappa': analysis['kappa'],
            'tau': analysis['tau'],
            'bond_lengths': analysis['bond_lengths'],
        }

        if 'E' in analysis:
            record['E'] = analysis['E']
            record['E_mean'] = float(np.mean(analysis['E']))
            record['E_max'] = float(np.max(analysis['E']))
            record['V_re'] = analysis['V_re']
            record['V_im'] = analysis['V_im']
            record['psi'] = analysis['psi']

        record['kappa_mean'] = float(np.mean(analysis['kappa']))
        record['kappa_std'] = float(np.std(analysis['kappa']))
        record['tau_mean'] = float(np.mean(analysis['tau']))
        record['tau_std'] = float(np.std(analysis['tau']))
        record['bl_mean'] = float(np.mean(analysis['bond_lengths']))
        record['bl_std'] = float(np.std(analysis['bond_lengths']))

        final_data.append(record)

        if (i + 1) % 10 == 0 or entry['source'] == 'core':
            E_info = f"E_mean={record.get('E_mean', 'N/A'):.4f}" if 'E_mean' in record else "N/A"
            print(f"  [{i+1}/{len(dataset)}] {entry['pdb_id']}:{ch} "
                  f"N={record['length']} helix={record['helix_frac']*100:.0f}% "
                  f"κ={record['kappa_mean']:.3f}±{record['kappa_std']:.3f} "
                  f"τ={record['tau_mean']:.3f}±{record['tau_std']:.3f} "
                  f"{E_info}")

    print(f"\n{'=' * 70}")
    print(f"Step 5: Save dataset")
    print("=" * 70)

    save_dict = {}
    metadata = []
    for i, rec in enumerate(final_data):
        prefix = f"{rec['pdb_id']}_{rec['chain']}"
        save_dict[f'{prefix}_coords'] = rec['coords']
        save_dict[f'{prefix}_kappa'] = rec['kappa']
        save_dict[f'{prefix}_tau'] = rec['tau']
        save_dict[f'{prefix}_bl'] = rec['bond_lengths']
        if 'E' in rec:
            save_dict[f'{prefix}_E'] = rec['E']
            save_dict[f'{prefix}_V_re'] = rec['V_re']
            save_dict[f'{prefix}_V_im'] = rec['V_im']

        metadata.append({
            'pdb_id': rec['pdb_id'],
            'chain': rec['chain'],
            'name': rec['name'],
            'length': rec['length'],
            'helix_frac': rec['helix_frac'],
            'source': rec['source'],
            'method': rec['method'],
            'kappa_mean': rec['kappa_mean'],
            'kappa_std': rec['kappa_std'],
            'tau_mean': rec['tau_mean'],
            'tau_std': rec['tau_std'],
            'bl_mean': rec['bl_mean'],
            'bl_std': rec['bl_std'],
            'E_mean': rec.get('E_mean', None),
            'E_max': rec.get('E_max', None),
        })

    npz_path = os.path.join(OUTPUT_DIR, 'helical_dataset.npz')
    np.savez_compressed(npz_path, **save_dict)
    print(f"  Saved coordinates/quantities to {npz_path}")

    json_path = os.path.join(OUTPUT_DIR, 'helical_metadata.json')
    with open(json_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"  Saved metadata to {json_path}")

    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print("=" * 70)
    print(f"  Total chains: {len(final_data)}")
    by_source = {}
    for rec in final_data:
        by_source.setdefault(rec['source'], []).append(rec)
    for src, recs in by_source.items():
        print(f"    {src}: {len(recs)} chains")

    print(f"\n  Length range: {min(r['length'] for r in final_data)}-{max(r['length'] for r in final_data)} AA")
    print(f"  Helix fraction: {min(r['helix_frac'] for r in final_data)*100:.0f}%-{max(r['helix_frac'] for r in final_data)*100:.0f}%")

    e_vals = [r['E_mean'] for r in final_data if r.get('E_mean') is not None]
    if e_vals:
        print(f"  E_mean range: {min(e_vals):.4f}-{max(e_vals):.4f}")
        print(f"  E_mean median: {np.median(e_vals):.4f}")

    print(f"\n  Core systems:")
    for rec in final_data:
        if rec['source'] == 'core':
            print(f"    {rec['pdb_id']} ({rec['name']}): N={rec['length']}, "
                  f"helix={rec['helix_frac']*100:.0f}%, "
                  f"κ={rec['kappa_mean']:.3f}±{rec['kappa_std']:.3f}, "
                  f"τ={rec['tau_mean']:.3f}±{rec['tau_std']:.3f}, "
                  f"E_mean={rec.get('E_mean', 'N/A')}")

    return final_data

if __name__ == '__main__':
    main()