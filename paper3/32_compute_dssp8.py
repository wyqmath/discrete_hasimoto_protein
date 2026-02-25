"""
32_compute_dssp8.py — 批量提取 DSSP 8-class 二级结构标签

输入:
  - 3.0/data/dssp/{chain_id}.npy  (3-class, 用于确定成功链列表)
  - 3.0/data/pdb_files/{PDB_ID}.pdb 或 .cif
  - 3.0/data/geometry/{chain_id}.npz  (用于对齐验证)

输出:
  - 3.0/data/dssp8/{chain_id}.npy  (每条链一个文件)
      dtype: 'U1', 长度 = N (Cα 原子数)
      值为原始 DSSP 8-class: H(α-helix), G(3₁₀-helix), I(π-helix),
      E(β-strand), B(β-bridge), T(turn), S(bend), C(coil)
      空格 ' ' 映射为 'C'

功能: 复用 04_compute_dssp.py 的 mkdssp 调用和解析逻辑，
      但保留原始 8-class 标签而不做 8→3 简化。
      只处理 3.0/data/dssp/ 中已有 3-class 标签的 1986 条链。
"""

import os
import subprocess
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# ============ 配置 ============
PDB_DIR = "3.0/data/pdb_files"
GEOM_DIR = "3.0/data/geometry"
DSSP3_DIR = "3.0/data/dssp"
OUTPUT_DIR = "3.0/data/dssp8"
MKDSSP_BIN = "mkdssp"
N_WORKERS = 8


def run_dssp(pdb_path):
    """调用 mkdssp，返回原始 DSSP 输出文本。"""
    try:
        result = subprocess.run(
            [MKDSSP_BIN, "--output-format", "dssp", pdb_path],
            capture_output=True, text=True, timeout=60
        )
        if result.returncode != 0 and not result.stdout:
            return None
        return result.stdout if result.stdout else None
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return None


def parse_dssp_8class(dssp_text, chain_id):
    """解析 DSSP 输出，返回 8-class 标签列表。"""
    lines = dssp_text.split('\n')
    data_start = None
    for i, ln in enumerate(lines):
        if ln.strip().startswith('#  RESIDUE AA'):
            data_start = i + 1
            break
    if data_start is None:
        return []

    residues = []
    for ln in lines[data_start:]:
        if len(ln) < 17:
            continue
        aa = ln[13] if len(ln) > 13 else ''
        if aa == '!':
            continue
        ch = ln[11]
        if ch != chain_id:
            continue
        ss8 = ln[16] if len(ln) > 16 else ' '
        if ss8 == ' ':
            ss8 = 'C'
        residues.append(ss8)
    return residues


def process_chain(chain_id):
    """处理单条链，返回 (chain_id, status, message)。"""
    pdb_id = chain_id.split('_')[0]
    ch = chain_id.split('_')[1]

    out_path = os.path.join(OUTPUT_DIR, f"{chain_id}.npy")
    if os.path.exists(out_path):
        return chain_id, "skip", "already exists"

    # 找结构文件
    pdb_path = os.path.join(PDB_DIR, f"{pdb_id}.pdb")
    cif_path = os.path.join(PDB_DIR, f"{pdb_id}.cif")
    if os.path.exists(pdb_path):
        struct_path = pdb_path
    elif os.path.exists(cif_path):
        struct_path = cif_path
    else:
        return chain_id, "fail", "structure file not found"

    # 加载 geometry 获取 Cα 数量
    geom_path = os.path.join(GEOM_DIR, f"{chain_id}.npz")
    if not os.path.exists(geom_path):
        return chain_id, "fail", "geometry file not found"
    n_ca = np.load(geom_path)['ca_coords'].shape[0]

    # 运行 DSSP
    dssp_text = run_dssp(struct_path)
    if dssp_text is None:
        return chain_id, "fail", "mkdssp failed"

    # 解析 8-class
    ss8_list = parse_dssp_8class(dssp_text, ch)
    if len(ss8_list) == 0:
        return chain_id, "fail", f"no residues parsed for chain {ch}"

    n_dssp = len(ss8_list)
    ss8_arr = np.array(ss8_list, dtype='U1')

    # 对齐: 与 04_compute_dssp.py 相同逻辑
    if n_dssp == n_ca:
        pass
    elif n_dssp > n_ca:
        ss8_arr = ss8_arr[:n_ca]
    else:
        pad = np.array(['C'] * (n_ca - n_dssp), dtype='U1')
        ss8_arr = np.concatenate([ss8_arr, pad])

    np.save(out_path, ss8_arr)

    # 验证与 3-class 一致性
    dssp3_path = os.path.join(DSSP3_DIR, f"{chain_id}.npy")
    if os.path.exists(dssp3_path):
        ss3 = np.load(dssp3_path, allow_pickle=True)
        # 映射 8→3 验证
        map83 = {'H': 'H', 'G': 'H', 'I': 'H',
                 'E': 'E', 'B': 'E',
                 'T': 'C', 'S': 'C', 'C': 'C'}
        ss3_from8 = np.array([map83.get(s, 'C') for s in ss8_arr], dtype='U1')
        n_match = np.sum(ss3_from8 == ss3)
        if n_match < len(ss3):
            n_diff = len(ss3) - n_match
            return chain_id, "ok", f"8→3 mismatch: {n_diff}/{len(ss3)}"

    return chain_id, "ok", ""


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 获取已有 3-class DSSP 的链列表
    chain_ids = sorted([f.replace('.npy', '') for f in os.listdir(DSSP3_DIR)
                        if f.endswith('.npy')])
    print(f"Total chains to process: {len(chain_ids)}")

    n_ok, n_skip, n_fail = 0, 0, 0
    n_mismatch = 0
    failures = []

    with ThreadPoolExecutor(max_workers=N_WORKERS) as executor:
        futures = {executor.submit(process_chain, cid): cid for cid in chain_ids}
        for i, future in enumerate(as_completed(futures)):
            cid, status, msg = future.result()
            if status == "ok":
                n_ok += 1
                if "mismatch" in msg:
                    n_mismatch += 1
            elif status == "skip":
                n_skip += 1
            else:
                n_fail += 1
                failures.append(f"{cid}: {msg}")

            if (i + 1) % 200 == 0:
                print(f"  [{i+1}/{len(chain_ids)}] ok={n_ok} skip={n_skip} fail={n_fail}")

    print(f"\n{'='*60}")
    print(f"DSSP 8-class extraction complete")
    print(f"{'='*60}")
    print(f"  New:     {n_ok}")
    print(f"  Skipped: {n_skip}")
    print(f"  Failed:  {n_fail}")
    print(f"  8→3 mismatches: {n_mismatch}")

    if failures:
        print(f"\nFailures:")
        for f in failures[:20]:
            print(f"  {f}")

    # 统计 8-class 分布
    all_labels = []
    for f in os.listdir(OUTPUT_DIR):
        if f.endswith('.npy'):
            arr = np.load(os.path.join(OUTPUT_DIR, f), allow_pickle=True)
            all_labels.extend(arr.tolist())

    print(f"\n8-class distribution ({len(all_labels)} residues):")
    from collections import Counter
    counts = Counter(all_labels)
    for label in ['H', 'G', 'I', 'E', 'B', 'T', 'S', 'C']:
        c = counts.get(label, 0)
        pct = 100.0 * c / len(all_labels) if all_labels else 0
        print(f"  {label}: {c:>8d} ({pct:5.1f}%)")


if __name__ == "__main__":
    main()
