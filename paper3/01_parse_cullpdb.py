"""
01_parse_cullpdb.py — 解析 CullPDB FASTA 文件，提取 PDB ID 列表
================================================================
输入:
  - 1.0/test/cullpdb_pc25.0_res0.0-2.0_noBrks_noDsdr_len40-300_R0.2_Xray_d2026_02_12_chains2004.fasta
  - 1.0/test/cullpdb_pc25.0_res0.0-2.0_noBrks_noDsdr_len40-300_R0.2_Xray_d2026_02_12_chains2004  (tabular)
  - 1.0/test/results_all.json  (Paper 1 的 856 蛋白质数据集)
输出:
  - 3.0/data/cullpdb_chain_list.csv
    列: pdb_id, chain_id, sequence_length, resolution, r_factor, free_r_factor, is_in_paper1_856, sequence
功能:
  1. 从 FASTA 文件解析所有 PDB ID + 链 ID + 序列
  2. 从 tabular 文件补充分辨率等元数据
  3. 标注哪些链属于 Paper 1 的 856 数据集
  4. 打印统计信息
"""

import os
import csv
import json
import numpy as np

# ── 路径配置 ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)

FASTA_FILE = os.path.join(ROOT_DIR, '1.0', 'test',
    'cullpdb_pc25.0_res0.0-2.0_noBrks_noDsdr_len40-300_R0.2_Xray_d2026_02_12_chains2004.fasta')
TABULAR_FILE = os.path.join(ROOT_DIR, '1.0', 'test',
    'cullpdb_pc25.0_res0.0-2.0_noBrks_noDsdr_len40-300_R0.2_Xray_d2026_02_12_chains2004')
RESULTS_JSON = os.path.join(ROOT_DIR, '1.0', 'test', 'results_all.json')

OUTPUT_CSV = os.path.join(BASE_DIR, 'data', 'cullpdb_chain_list.csv')


def parse_fasta(filepath):
    """解析 FASTA 文件，返回 [(chain_tag, sequence), ...]

    FASTA header 格式: >5D8VA 92116E4FD2C44E0A 83 XRAY ...
    chain_tag = 第一个字段去掉 '>'，如 '5D8VA'
    """
    entries = []
    current_tag = None
    current_seq_lines = []

    with open(filepath, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                # 保存上一条
                if current_tag is not None:
                    entries.append((current_tag, ''.join(current_seq_lines)))
                # 解析新 header
                parts = line[1:].split()
                current_tag = parts[0]  # e.g. '5D8VA'
                current_seq_lines = []
            else:
                current_seq_lines.append(line)
    # 最后一条
    if current_tag is not None:
        entries.append((current_tag, ''.join(current_seq_lines)))

    return entries


def parse_tabular(filepath):
    """解析 tabular CullPDB 文件，返回 {chain_tag: {length, resolution, rfac, freerfac}}"""
    meta = {}
    with open(filepath, encoding='utf-8') as f:
        header = f.readline()  # skip header
        for line in f:
            parts = line.split()
            if not parts:
                continue
            chain_tag = parts[0]       # e.g. '5D8VA'
            length = int(parts[1])
            resol = float(parts[3])
            rfac = parts[4]
            freerfac = parts[5] if len(parts) > 5 else 'NA'
            meta[chain_tag] = {
                'length': length,
                'resolution': resol,
                'rfac': rfac if rfac != 'NA' else '',
                'freerfac': freerfac if freerfac != 'NA' else '',
            }
    return meta


def load_paper1_856(filepath):
    """从 results_all.json 加载 Paper 1 的 856 蛋白质 chain_id 集合"""
    with open(filepath, encoding='utf-8') as f:
        data = json.load(f)
    return set(d['chain_id'] for d in data)


def split_chain_tag(tag):
    """将 chain_tag (如 '5D8VA') 拆分为 pdb_id='5D8V', chain='A'

    PDB ID 固定 4 字符，chain ID 为剩余部分（通常 1 字符，偶尔多字符）
    """
    return tag[:4].upper(), tag[4:]


def main():
    print("=" * 60)
    print("解析 CullPDB FASTA 文件")
    print("=" * 60)

    # 1. 解析 FASTA
    fasta_entries = parse_fasta(FASTA_FILE)
    print(f"FASTA 序列数: {len(fasta_entries)}")

    # 2. 解析 tabular 元数据
    tabular_meta = parse_tabular(TABULAR_FILE)
    print(f"Tabular 条目数: {len(tabular_meta)}")

    # 3. 加载 856 数据集
    paper1_set = load_paper1_856(RESULTS_JSON)
    print(f"Paper 1 (856) 数据集大小: {len(paper1_set)}")

    # 4. 合并数据
    rows = []
    for tag, seq in fasta_entries:
        pdb_id, chain = split_chain_tag(tag)
        meta = tabular_meta.get(tag, {})
        seq_len = len(seq)
        resol = meta.get('resolution', '')
        rfac = meta.get('rfac', '')
        freerfac = meta.get('freerfac', '')
        is_856 = 1 if tag in paper1_set else 0
        rows.append({
            'pdb_id': pdb_id,
            'chain_id': chain,
            'chain_tag': tag,
            'sequence_length': seq_len,
            'resolution': resol,
            'r_factor': rfac,
            'free_r_factor': freerfac,
            'is_in_paper1_856': is_856,
            'sequence': seq,
        })

    # 5. 写 CSV
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    fieldnames = ['pdb_id', 'chain_id', 'chain_tag', 'sequence_length',
                  'resolution', 'r_factor', 'free_r_factor',
                  'is_in_paper1_856', 'sequence']
    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n输出: {OUTPUT_CSV}")

    # 6. 统计
    lengths = [r['sequence_length'] for r in rows]
    n_856 = sum(r['is_in_paper1_856'] for r in rows)

    print(f"\n{'=' * 60}")
    print(f"统计信息")
    print(f"{'=' * 60}")
    print(f"总链数: {len(rows)}")
    print(f"序列长度分布:")
    print(f"  min:    {np.min(lengths)}")
    print(f"  max:    {np.max(lengths)}")
    print(f"  mean:   {np.mean(lengths):.1f}")
    print(f"  median: {np.median(lengths):.1f}")
    print(f"  std:    {np.std(lengths):.1f}")
    print(f"属于 Paper 1 (856) 数据集: {n_856} / {len(rows)}")
    print(f"不属于 856 数据集的新链: {len(rows) - n_856}")

    # 长度分布直方图 (文本)
    bins = [40, 80, 120, 160, 200, 240, 300]
    hist, _ = np.histogram(lengths, bins=bins)
    print(f"\n序列长度分布直方图:")
    for i in range(len(hist)):
        bar = '#' * (hist[i] // 5)
        print(f"  {bins[i]:3d}-{bins[i+1]:3d}: {hist[i]:4d} {bar}")


if __name__ == '__main__':
    main()
