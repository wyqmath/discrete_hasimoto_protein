"""
03_compute_geometry.py — 批量计算 Cα 坐标、κ、τ、V_re、V_im、E

输入:
  - 3.0/data/cullpdb_chain_list.csv   (任务 1.1 产出)
  - 3.0/data/pdb_files/{PDB_ID}.pdb 或 .cif  (任务 1.2 产出)

输出:
  - 3.0/data/geometry/{pdb_id}_{chain_id}.npz  (每条链一个文件)
      keys: ca_coords [N,3], kappa [N-2], tau [N-3], bond_lengths [N-1],
            V_re [L], V_im [L], E [L], beta_avg (scalar)
  - 3.0/data/geometry_failures.txt  (计算失败的链及原因)

数学公式 (与 2.0/00_core_math.py 一致):
  κ[n]  = arccos(t[n]·t[n+1])                          Eq.(2)
  τ[n]  = atan2(cross(b[n],b[n+1])·t[n+1], b[n]·b[n+1]) Eq.(3)
  β⁺[n] = 1/bl[n+1], β⁻[n] = 1/bl[n]                  Eq.(8)
  V_re[n] = β⁺r⁺cos τ[n+1] + β⁻r⁻cos τ[n] - (β⁺+β⁻)  Eq.(13)
  V_im[n] = β⁺r⁺sin τ[n+1] - β⁻r⁻sin τ[n]             Eq.(14)
  E[n]  = |cos τ[n] - (1 + V_re[n]/(2β̄))|              Eq.(22)
"""

import os
import csv
import numpy as np
from pathlib import Path

# ============ 配置 ============
CSV_PATH = "3.0/data/cullpdb_chain_list.csv"
PDB_DIR = "3.0/data/pdb_files"
OUTPUT_DIR = "3.0/data/geometry"
FAILURE_LOG = "3.0/data/geometry_failures.txt"

MIN_CA_ATOMS = 7  # 最少 Cα 原子数 (需要 ≥7 才能得到 V_re 长度 ≥1)


# ============ PDB/CIF 解析 ============

def parse_pdb(path, chain):
    """解析 PDB 文件，提取指定链的 Cα 坐标。
    返回 coords [N, 3] (ndarray) 或 None。
    去重: 只取第一个 altLoc, 只取第一个 MODEL。
    """
    coords = []
    seen_resids = set()
    in_first_model = True
    for ln in open(path):
        if ln.startswith("MODEL") and coords:
            break  # 只取第一个 MODEL
        if ln.startswith("ENDMDL"):
            if coords:
                break
        if not ln.startswith("ATOM"):
            continue
        atom_name = ln[12:16].strip()
        if atom_name != "CA":
            continue
        ch = ln[21]
        if ch != chain:
            continue
        # altLoc 去重: 只取 ' ' 或 'A'
        altloc = ln[16]
        if altloc not in (' ', '', 'A'):
            continue
        # 残基去重 (resSeq + iCode)
        resid = ln[22:27]  # resSeq(22:26) + iCode(26)
        if resid in seen_resids:
            continue
        seen_resids.add(resid)
        try:
            x = float(ln[30:38])
            y = float(ln[38:46])
            z = float(ln[46:54])
        except ValueError:
            continue
        coords.append([x, y, z])
    if len(coords) == 0:
        return None
    return np.array(coords)


def parse_cif(path, chain):
    """解析 mmCIF 文件，提取指定链的 Cα 坐标。
    使用 auth_asym_id 匹配链 ID。
    返回 coords [N, 3] (ndarray) 或 None。
    """
    # 先找到 _atom_site 列定义的顺序
    col_names = []
    in_atom_site = False
    atom_lines = []

    with open(path) as f:
        for ln in f:
            stripped = ln.strip()
            if stripped.startswith("_atom_site."):
                in_atom_site = True
                col_names.append(stripped.split(".")[1])
                continue
            if in_atom_site:
                if stripped.startswith("_") or stripped.startswith("#") or stripped.startswith("loop_"):
                    if atom_lines:
                        break
                    if stripped.startswith("_atom_site."):
                        col_names.append(stripped.split(".")[1])
                    else:
                        in_atom_site = False
                    continue
                if stripped.startswith("ATOM") or stripped.startswith("HETATM"):
                    atom_lines.append(stripped)

    if not col_names or not atom_lines:
        return None

    # 建立列索引
    try:
        idx_group = col_names.index("group_PDB")
        idx_atom = col_names.index("label_atom_id")
        idx_alt = col_names.index("label_alt_id")
        idx_chain = col_names.index("auth_asym_id")
        idx_x = col_names.index("Cartn_x")
        idx_y = col_names.index("Cartn_y")
        idx_z = col_names.index("Cartn_z")
        idx_seq = col_names.index("auth_seq_id")
        idx_model = col_names.index("pdbx_PDB_model_num")
    except ValueError:
        return None

    # 尝试获取 icode 列 (可能不存在)
    idx_icode = None
    if "pdbx_PDB_ins_code" in col_names:
        idx_icode = col_names.index("pdbx_PDB_ins_code")

    coords = []
    seen_resids = set()
    first_model = None

    for ln in atom_lines:
        fields = ln.split()
        if len(fields) < len(col_names):
            continue

        # 只取 ATOM 记录
        if fields[idx_group] != "ATOM":
            continue

        # 只取第一个 MODEL
        model_num = fields[idx_model]
        if first_model is None:
            first_model = model_num
        elif model_num != first_model:
            break

        # 只取 CA
        if fields[idx_atom] != "CA":
            continue

        # 链匹配
        if fields[idx_chain] != chain:
            continue

        # altLoc 去重
        alt = fields[idx_alt]
        if alt not in (".", "?", "A"):
            continue

        # 残基去重
        resid = fields[idx_seq]
        if idx_icode is not None:
            icode = fields[idx_icode]
            if icode not in (".", "?"):
                resid = resid + icode
        if resid in seen_resids:
            continue
        seen_resids.add(resid)

        try:
            x = float(fields[idx_x])
            y = float(fields[idx_y])
            z = float(fields[idx_z])
        except ValueError:
            continue
        coords.append([x, y, z])

    if len(coords) == 0:
        return None
    return np.array(coords)


def load_ca_coords(pdb_id, chain_id):
    """加载 Cα 坐标，自动选择 PDB 或 CIF 格式。"""
    pdb_path = os.path.join(PDB_DIR, f"{pdb_id}.pdb")
    cif_path = os.path.join(PDB_DIR, f"{pdb_id}.cif")

    if os.path.exists(pdb_path):
        return parse_pdb(pdb_path, chain_id)
    elif os.path.exists(cif_path):
        return parse_cif(cif_path, chain_id)
    else:
        return None


# ============ 几何计算 (自包含, 与 2.0/00_core_math.py 一致) ============

def compute_geometry(coords):
    """从 Cα 坐标计算离散 Frenet 几何量。
    输入: coords [N, 3]
    输出: kappa [N-2], tau [N-3], bond_lengths [N-1]
    """
    dr = np.diff(coords, axis=0)                    # [N-1, 3]
    bl = np.linalg.norm(dr, axis=1)                 # [N-1]
    t = dr / bl[:, None]                            # 单位切向量 [N-1, 3]

    # κ[n]: 相邻切向量夹角
    cos_k = np.clip(np.sum(t[:-1] * t[1:], axis=1), -1, 1)
    kappa = np.arccos(cos_k)                        # [N-2]

    # τ[n]: 副法向量之间的扭转
    b = np.cross(t[:-1], t[1:])                     # [N-2, 3]
    bn = np.linalg.norm(b, axis=1, keepdims=True)
    bh = b / np.where(bn < 1e-10, 1e-10, bn)       # 归一化副法向量

    ct = np.clip(np.sum(bh[:-1] * bh[1:], axis=1), -1, 1)
    st = np.sum(np.cross(bh[:-1], bh[1:]) * t[1:-1], axis=1)
    tau = np.arctan2(st, ct)                        # [N-3]

    return kappa, tau, bl


def compute_veff_and_E(kappa, tau, bl):
    """计算 V_re, V_im, E。
    输入: kappa [N-2], tau [N-3], bl [N-1]
    输出: V_re [L], V_im [L], E [L], beta_avg (scalar)
           L = min(len(kappa)-2, len(tau)-1)
    """
    # β± 基于键长倒数
    beta_plus = 1.0 / bl[1:]    # [N-2]
    beta_minus = 1.0 / bl[:-1]  # [N-2]

    L = min(len(kappa) - 2, len(tau) - 1)
    if L <= 0:
        return np.array([]), np.array([]), np.array([]), 0.0

    idx = np.arange(1, L + 1)  # kappa 索引

    r_plus = kappa[idx + 1] / np.where(kappa[idx] < 1e-15, 1e-15, kappa[idx])
    r_minus = kappa[idx - 1] / np.where(kappa[idx] < 1e-15, 1e-15, kappa[idx])

    bp = beta_plus[idx]
    bm = beta_minus[idx]

    tau_forward = tau[idx]      # τ[n+1]
    tau_current = tau[idx - 1]  # τ[n]

    V_re = bp * r_plus * np.cos(tau_forward) + bm * r_minus * np.cos(tau_current) - (bp + bm)
    V_im = bp * r_plus * np.sin(tau_forward) - bm * r_minus * np.sin(tau_current)

    # E[n]
    beta_avg = 0.5 * (np.mean(beta_plus) + np.mean(beta_minus))
    tau_n = tau[:L]  # tau[idx-1] = tau[0:L]
    E = np.abs(np.cos(tau_n) - (1.0 + V_re / (2.0 * beta_avg)))

    return V_re, V_im, E, beta_avg


# ============ 主流程 ============

def process_chain(pdb_id, chain_id):
    """处理单条链，返回 (success: bool, reason: str)。"""
    out_path = os.path.join(OUTPUT_DIR, f"{pdb_id}_{chain_id}.npz")
    if os.path.exists(out_path):
        return True, "already_exists"

    # 1. 加载 Cα 坐标
    coords = load_ca_coords(pdb_id, chain_id)
    if coords is None:
        return False, "no_ca_coords"
    if len(coords) < MIN_CA_ATOMS:
        return False, f"too_few_ca ({len(coords)})"

    # 2. 计算几何
    kappa, tau, bl = compute_geometry(coords)

    # 检查键长异常 (正常 Cα-Cα 距离约 3.8 Å, 允许 2.0-5.0)
    if np.any(bl < 1.0) or np.any(bl > 10.0):
        return False, f"abnormal_bond_length (min={bl.min():.2f}, max={bl.max():.2f})"

    # 检查零曲率
    if np.any(kappa < 1e-15):
        return False, "zero_curvature"

    # 3. 计算 V_re, V_im, E
    V_re, V_im, E, beta_avg = compute_veff_and_E(kappa, tau, bl)
    if len(V_re) == 0:
        return False, "chain_too_short_for_veff"

    # 4. 保存
    np.savez_compressed(out_path,
                        ca_coords=coords,
                        kappa=kappa,
                        tau=tau,
                        bond_lengths=bl,
                        V_re=V_re,
                        V_im=V_im,
                        E=E,
                        beta_avg=np.array([beta_avg]))

    return True, "ok"


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 读取链列表
    chains = []
    with open(CSV_PATH) as f:
        for row in csv.DictReader(f):
            chains.append((row["pdb_id"], row["chain_id"]))

    print(f"Total chains to process: {len(chains)}")

    # 处理
    success_count = 0
    skip_count = 0
    fail_count = 0
    failure_reasons = {}
    failures = []

    for i, (pdb_id, chain_id) in enumerate(chains):
        ok, reason = process_chain(pdb_id, chain_id)
        if ok:
            if reason == "already_exists":
                skip_count += 1
            success_count += 1
        else:
            fail_count += 1
            failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
            failures.append(f"{pdb_id}_{chain_id}\t{reason}")

        if (i + 1) % 200 == 0 or (i + 1) == len(chains):
            print(f"  [{i+1}/{len(chains)}] success={success_count} (skip={skip_count}) fail={fail_count}")

    # 写入失败日志
    with open(FAILURE_LOG, "w") as f:
        for line in failures:
            f.write(line + "\n")

    # 统计
    print(f"\n=== 统计 ===")
    print(f"总链数: {len(chains)}")
    print(f"成功: {success_count} (其中跳过已存在: {skip_count})")
    print(f"失败: {fail_count}")
    if failure_reasons:
        print(f"失败原因分布:")
        for reason, count in sorted(failure_reasons.items(), key=lambda x: -x[1]):
            print(f"  {reason}: {count}")

    # 验证: 随机抽样检查一个 npz 文件
    if success_count > 0:
        import glob
        npz_files = glob.glob(os.path.join(OUTPUT_DIR, "*.npz"))
        if npz_files:
            sample = np.load(npz_files[0])
            print(f"\n=== 样本检查: {os.path.basename(npz_files[0])} ===")
            for key in sample.files:
                arr = sample[key]
                print(f"  {key}: shape={arr.shape}, dtype={arr.dtype}")
            N = len(sample['ca_coords'])
            print(f"  N(Cα)={N}, len(kappa)={len(sample['kappa'])} (expect {N-2}), "
                  f"len(tau)={len(sample['tau'])} (expect {N-3}), "
                  f"len(V_re)={len(sample['V_re'])}")


if __name__ == "__main__":
    main()
