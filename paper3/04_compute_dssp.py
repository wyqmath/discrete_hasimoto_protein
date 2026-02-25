"""
04_compute_dssp.py — 批量计算 DSSP 二级结构标注

输入:
  - 3.0/data/cullpdb_chain_list.csv   (任务 1.1 产出)
  - 3.0/data/pdb_files/{PDB_ID}.pdb 或 .cif  (任务 1.2 产出)
  - 3.0/data/geometry/{pdb_id}_{chain_id}.npz  (任务 1.3 产出, 用于对齐验证)

输出:
  - 3.0/data/dssp/{pdb_id}_{chain_id}.npy  (每条链一个文件)
      dtype: 'U1', 长度 = N (Cα 原子数), 值为 'H'/'E'/'C'
      简化规则: H,G,I → 'H' (螺旋); E,B → 'E' (折叠); 其余 → 'C' (卷曲)
  - 3.0/data/dssp_failures.txt  (DSSP 计算失败的链及原因)

对齐规则:
  DSSP 标注长度 = N (每个 Cα 残基一个标签)
  与 geometry 数组的对应关系:
    kappa[i]  对应 Cα 索引 i+1  (i=0..N-3)
    tau[i]    对应 Cα 索引 i+1  (i=0..N-4)  [实际跨 i..i+3]
    V_re[i]   对应 Cα 索引 i+2  (i=0..N-5)  [即 kappa 索引 i+1]
    E[i]      对应 Cα 索引 i+2  (i=0..N-5)
  因此 dssp_labels[2:N-2] 与 V_re/E 一一对应
"""

import os
import csv
import subprocess
import numpy as np
from pathlib import Path

# ============ 配置 ============
CSV_PATH = "3.0/data/cullpdb_chain_list.csv"
PDB_DIR = "3.0/data/pdb_files"
GEOM_DIR = "3.0/data/geometry"
OUTPUT_DIR = "3.0/data/dssp"
FAILURE_LOG = "3.0/data/dssp_failures.txt"
MKDSSP_BIN = "mkdssp"


# ============ DSSP 8→3 简化映射 ============
# H = α-helix, G = 3_10-helix, I = π-helix → 'H'
# E = β-strand, B = β-bridge → 'E'
# T = turn, S = bend, ' ' = coil → 'C'
SS_MAP = {
    'H': 'H', 'G': 'H', 'I': 'H',
    'E': 'E', 'B': 'E',
    'T': 'C', 'S': 'C', ' ': 'C', '': 'C',
}


def run_dssp(pdb_path):
    """调用 mkdssp，返回原始 DSSP 输出文本。失败返回 None。"""
    try:
        result = subprocess.run(
            [MKDSSP_BIN, "--output-format", "dssp", pdb_path],
            capture_output=True, text=True, timeout=60
        )
        if result.returncode != 0 and not result.stdout:
            return None
        # mkdssp v4 有时 returncode!=0 但仍有输出 (如 CIF 警告)
        return result.stdout if result.stdout else None
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        return None


def parse_dssp_output(dssp_text, chain_id):
    """解析 DSSP 经典格式输出，提取指定链的逐残基二级结构标注。

    返回: list of (resSeq_str, aa, ss_3class)
    """
    lines = dssp_text.split('\n')

    # 找到数据起始行 (以 "  #  RESIDUE AA" 开头的表头之后)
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

        # 链断裂标记行: 残基号列为 "!"
        aa = ln[13] if len(ln) > 13 else ''
        if aa == '!':
            continue

        # 链 ID 在列 11
        ch = ln[11]
        if ch != chain_id:
            continue

        # 残基序号: 列 5:10 (可能包含插入码)
        resseq_str = ln[5:11].strip()

        # 二级结构: 列 16
        ss8 = ln[16] if len(ln) > 16 else ' '
        ss3 = SS_MAP.get(ss8, 'C')

        residues.append((resseq_str, aa, ss3))

    return residues


def compute_dssp_for_chain(pdb_id, chain_id):
    """对一条链计算 DSSP 标注。

    返回: (ss_labels, n_ca_geom, message)
      ss_labels: np.array of 'U1', 长度 = N (Cα 数), 或 None
      n_ca_geom: geometry 文件中的 Cα 数
      message: 错误信息或 None
    """
    # 找到结构文件
    pdb_path = os.path.join(PDB_DIR, f"{pdb_id}.pdb")
    cif_path = os.path.join(PDB_DIR, f"{pdb_id}.cif")

    if os.path.exists(pdb_path):
        struct_path = pdb_path
    elif os.path.exists(cif_path):
        struct_path = cif_path
    else:
        return None, 0, "structure file not found"

    # 加载 geometry 获取 Cα 数量
    geom_path = os.path.join(GEOM_DIR, f"{pdb_id}_{chain_id}.npz")
    if not os.path.exists(geom_path):
        return None, 0, "geometry file not found"

    geom = np.load(geom_path)
    n_ca = geom['ca_coords'].shape[0]

    # 运行 DSSP
    dssp_text = run_dssp(struct_path)
    if dssp_text is None:
        return None, n_ca, "mkdssp failed"

    # 解析 DSSP 输出
    residues = parse_dssp_output(dssp_text, chain_id)
    if len(residues) == 0:
        return None, n_ca, f"no DSSP residues found for chain {chain_id}"

    n_dssp = len(residues)

    # 对齐检查: DSSP 残基数应等于 Cα 数
    # 允许小偏差 (DSSP 可能跳过某些残基或包含额外残基)
    if n_dssp == n_ca:
        ss_labels = np.array([r[2] for r in residues], dtype='U1')
        return ss_labels, n_ca, None
    elif n_dssp > n_ca:
        # DSSP 多于 geometry: 截取前 n_ca 个 (通常不应发生)
        # 但更安全的做法是报告不匹配
        ss_labels = np.array([r[2] for r in residues[:n_ca]], dtype='U1')
        return ss_labels, n_ca, f"WARN: dssp={n_dssp} > ca={n_ca}, truncated"
    else:
        # DSSP 少于 geometry: 可能 DSSP 跳过了某些残基
        # 尝试用 'C' 填充末尾
        ss_list = [r[2] for r in residues]
        ss_list.extend(['C'] * (n_ca - n_dssp))
        ss_labels = np.array(ss_list, dtype='U1')
        return ss_labels, n_ca, f"WARN: dssp={n_dssp} < ca={n_ca}, padded with C"


def _run_dssp_for_pdb(pdb_id):
    """Worker: 对一个 PDB ID 运行 mkdssp，返回 (pdb_id, dssp_text)。"""
    pdb_path = os.path.join(PDB_DIR, f"{pdb_id}.pdb")
    cif_path = os.path.join(PDB_DIR, f"{pdb_id}.cif")
    struct_path = pdb_path if os.path.exists(pdb_path) else (
        cif_path if os.path.exists(cif_path) else None)
    if struct_path is None:
        return pdb_id, None
    return pdb_id, run_dssp(struct_path)


def main():
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor, as_completed

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 读取链列表
    chains = []
    with open(CSV_PATH) as f:
        reader = csv.DictReader(f)
        for row in reader:
            chains.append((row['pdb_id'], row['chain_id']))

    print(f"Total chains in list: {len(chains)}")

    # 只处理有 geometry 文件的链
    chains_with_geom = []
    for pdb_id, chain_id in chains:
        geom_path = os.path.join(GEOM_DIR, f"{pdb_id}_{chain_id}.npz")
        if os.path.exists(geom_path):
            chains_with_geom.append((pdb_id, chain_id))

    print(f"Chains with geometry: {len(chains_with_geom)}")

    # 统计
    n_success = 0
    n_fail = 0
    n_warn = 0
    failures = []
    total_residues = 0
    ss_counts = {'H': 0, 'E': 0, 'C': 0}

    # 先统计已完成的
    todo_chains = []
    for pdb_id, chain_id in chains_with_geom:
        out_path = os.path.join(OUTPUT_DIR, f"{pdb_id}_{chain_id}.npy")
        if os.path.exists(out_path):
            ss = np.load(out_path)
            total_residues += len(ss)
            for label in ss:
                ss_counts[label] = ss_counts.get(label, 0) + 1
            n_success += 1
        else:
            todo_chains.append((pdb_id, chain_id))

    print(f"Already completed: {n_success}")
    print(f"Remaining: {len(todo_chains)}")

    if not todo_chains:
        print("Nothing to do.")
    else:
        # 按 PDB ID 分组
        pdb_to_chains = defaultdict(list)
        for pdb_id, chain_id in todo_chains:
            pdb_to_chains[pdb_id].append(chain_id)

        unique_pdbs = list(pdb_to_chains.keys())
        print(f"Unique PDB IDs to process: {len(unique_pdbs)}")

        # 并行运行 mkdssp (I/O bound, 用线程池)
        dssp_results = {}
        n_workers = min(8, len(unique_pdbs))
        print(f"Running mkdssp with {n_workers} threads...")

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(_run_dssp_for_pdb, pid): pid
                       for pid in unique_pdbs}
            done_count = 0
            for future in as_completed(futures):
                pdb_id, dssp_text = future.result()
                dssp_results[pdb_id] = dssp_text
                done_count += 1
                if done_count % 200 == 0:
                    print(f"  mkdssp done: {done_count}/{len(unique_pdbs)}")

        print(f"  mkdssp complete: {done_count}/{len(unique_pdbs)}")

        # 分配标签
        for pdb_id, chain_id in todo_chains:
            out_path = os.path.join(OUTPUT_DIR, f"{pdb_id}_{chain_id}.npy")
            geom_path = os.path.join(GEOM_DIR, f"{pdb_id}_{chain_id}.npz")
            n_ca = np.load(geom_path)['ca_coords'].shape[0]

            dssp_text = dssp_results.get(pdb_id)
            if dssp_text is None:
                n_fail += 1
                failures.append(f"{pdb_id}_{chain_id}: mkdssp failed or structure not found")
                continue

            residues = parse_dssp_output(dssp_text, chain_id)
            if len(residues) == 0:
                n_fail += 1
                failures.append(f"{pdb_id}_{chain_id}: no DSSP residues for chain {chain_id}")
                continue

            n_dssp = len(residues)
            msg = None
            if n_dssp == n_ca:
                ss_labels = np.array([r[2] for r in residues], dtype='U1')
            elif n_dssp > n_ca:
                ss_labels = np.array([r[2] for r in residues[:n_ca]], dtype='U1')
                msg = f"WARN: dssp={n_dssp} > ca={n_ca}, truncated"
            else:
                ss_list = [r[2] for r in residues]
                ss_list.extend(['C'] * (n_ca - n_dssp))
                ss_labels = np.array(ss_list, dtype='U1')
                msg = f"WARN: dssp={n_dssp} < ca={n_ca}, padded with C"

            if msg and msg.startswith("WARN"):
                n_warn += 1
                failures.append(f"{pdb_id}_{chain_id}: {msg}")

            np.save(out_path, ss_labels)
            n_success += 1
            total_residues += len(ss_labels)
            for label in ss_labels:
                ss_counts[label] = ss_counts.get(label, 0) + 1

    # 写入失败日志
    with open(FAILURE_LOG, 'w') as f:
        f.write(f"# DSSP failures and warnings: {len(failures)} entries\n")
        for line in failures:
            f.write(line + '\n')

    # 打印统计
    print(f"\n{'='*60}")
    print(f"DSSP computation complete")
    print(f"{'='*60}")
    print(f"  Success: {n_success}")
    print(f"  Failed:  {n_fail}")
    print(f"  Warnings: {n_warn}")
    print(f"\nResidue statistics (from {n_success} chains):")
    print(f"  Total residues: {total_residues}")
    if total_residues > 0:
        for ss in ['H', 'E', 'C']:
            cnt = ss_counts.get(ss, 0)
            pct = 100.0 * cnt / total_residues
            print(f"  {ss}: {cnt:>8d} ({pct:5.1f}%)")

    print(f"\nFailure log: {FAILURE_LOG}")
    print(f"Output dir:  {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
