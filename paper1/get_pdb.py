import os
import sys
import time
import random
import requests
import concurrent.futures
from tqdm import tqdm

PISCES_FILE = 'cullpdb_pc25.0_res0.0-2.0_noBrks_noDsdr_len40-300_R0.2_Xray_d2026_02_12_chains2004'
SCOPE_FILE  = 'dir.cla.scope.2.08.txt'

PDB_DOWNLOAD_DIR = 'pdb_files'
SELECTED_LIST    = 'selected_100.txt'
FAILED_LOG_FILE  = 'failed_pdb_downloads.txt'

API_URL_TEMPLATE = "https://files.rcsb.org/download/{pdb_id}.pdb"

PER_CLASS    = 25
RANDOM_SEED  = 42
MAX_RETRIES  = 3
NUM_THREADS  = 32
TIMEOUT      = 45

SCOP_LABELS = {
    'a': 'all-alpha',
    'b': 'all-beta',
    'c': 'alpha/beta',
    'd': 'alpha+beta',
}

def load_scope(filepath):
    scope = {}
    with open(filepath, encoding='utf-8') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            pdb_id = parts[1].upper()
            chain  = parts[2].rstrip(':')
            cls    = parts[3][0]
            if cls in SCOP_LABELS:
                key = pdb_id + chain
                if key not in scope:
                    scope[key] = cls
    return scope

def load_pisces(filepath):
    entries = []
    with open(filepath, encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i == 0:
                continue
            parts = line.split()
            if not parts:
                continue
            chain_id = parts[0]
            length   = int(parts[1])
            resol    = float(parts[3])
            entries.append((chain_id, length, resol))
    return entries

def match_and_sample(pisces_entries, scope_dict, per_class=25, seed=42):
    buckets = {k: [] for k in SCOP_LABELS}
    for chain_id, length, resol in pisces_entries:
        pdb_id = chain_id[:4].upper()
        chain  = chain_id[4:]
        key    = pdb_id + chain
        if key in scope_dict:
            cls = scope_dict[key]
            buckets[cls].append({
                'chain_id': chain_id, 'pdb_id': pdb_id, 'chain': chain,
                'scop_class': cls, 'label': SCOP_LABELS[cls],
                'length': length, 'resolution': resol,
            })

    print("\n===== PISCES x SCOPe Cross-matching =====")
    for cls in ('a', 'b', 'c', 'd'):
        print(f"  {SCOP_LABELS[cls]:12s}(class {cls}): {len(buckets[cls]):4d}")

    rng = random.Random(seed)
    selected = []
    for cls in ('a', 'b', 'c', 'd'):
        pool = buckets[cls]
        if len(pool) < per_class:
            print(f"  [Warning] class {cls} only has {len(pool)} entries, selecting all")
            selected.extend(pool)
        else:
            selected.extend(rng.sample(pool, per_class))

    print(f"\nTotal selected {len(selected)} proteins ({per_class} per class)")
    return selected

def save_selected_list(selected, filepath):
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("chain_id\tpdb_id\tchain\tscop_class\tlabel\tlength\tresolution\n")
        for s in selected:
            f.write(f"{s['chain_id']}\t{s['pdb_id']}\t{s['chain']}\t"
                    f"{s['scop_class']}\t{s['label']}\t{s['length']}\t{s['resolution']}\n")
    print(f"Selected list saved to: {filepath}")

def download_one_pdb(session, pdb_id):
    output_path = os.path.join(PDB_DOWNLOAD_DIR, f"{pdb_id}.pdb")
    url = API_URL_TEMPLATE.format(pdb_id=pdb_id)
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        return "skipped"
    for attempt in range(MAX_RETRIES):
        try:
            response = session.get(url, timeout=TIMEOUT)
            response.raise_for_status()
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(response.text)
            return "success"
        except requests.exceptions.RequestException as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(1.5 ** attempt)
            else:
                tqdm.write(f"  FAIL: {pdb_id} - {e}")
                with open(FAILED_LOG_FILE, "a") as f:
                    f.write(f"{pdb_id}\n")
                return "failed"
    return "failed"

def download_all(pdb_ids):
    print(f"\nDownloading {len(pdb_ids)} PDB files (threads={NUM_THREADS})...")
    os.makedirs(PDB_DOWNLOAD_DIR, exist_ok=True)
    s_cnt = k_cnt = f_cnt = 0
    with requests.Session() as session:
        with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_THREADS) as ex:
            futs = {ex.submit(download_one_pdb, session, pid): pid for pid in pdb_ids}
            pbar = tqdm(concurrent.futures.as_completed(futs), total=len(pdb_ids),
                        desc="Download", unit="file")
            for fut in pbar:
                r = fut.result()
                if r == "success": s_cnt += 1
                elif r == "skipped": k_cnt += 1
                else: f_cnt += 1
                pbar.set_postfix_str(f"ok:{s_cnt} skip:{k_cnt} fail:{f_cnt}")
    return s_cnt, k_cnt, f_cnt

if __name__ == "__main__":
    t0 = time.time()

    print("=" * 60)
    print("Step 1: Load PISCES + SCOPe")
    print("=" * 60)
    scope_dict     = load_scope(SCOPE_FILE)
    pisces_entries = load_pisces(PISCES_FILE)
    print(f"  SCOPe entries: {len(scope_dict)}")
    print(f"  PISCES chains: {len(pisces_entries)}")

    print("\n" + "=" * 60)
    print("Step 2: Cross-match + sample 25 per class")
    print("=" * 60)
    selected = match_and_sample(pisces_entries, scope_dict,
                                per_class=PER_CLASS, seed=RANDOM_SEED)
    save_selected_list(selected, SELECTED_LIST)

    print("\nSelected proteins:")
    for cls in ('a', 'b', 'c', 'd'):
        items = [s for s in selected if s['scop_class'] == cls]
        ids = [s['pdb_id'] for s in items]
        print(f"  {SCOP_LABELS[cls]:12s}: {', '.join(ids)}")

    print("\n" + "=" * 60)
    print("Step 3: Download PDB files")
    print("=" * 60)
    unique_pdb_ids = sorted(set(s['pdb_id'] for s in selected))
    print(f"  Unique PDB IDs: {len(unique_pdb_ids)}")

    s, k, f = download_all(unique_pdb_ids)

    duration = time.time() - t0
    print(f"\nDone in {duration:.1f}s (new:{s} skip:{k} fail:{f})")
    print(f"  PDB dir:  {PDB_DOWNLOAD_DIR}/")
    print(f"  List:     {SELECTED_LIST}")