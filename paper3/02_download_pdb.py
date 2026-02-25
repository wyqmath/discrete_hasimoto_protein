"""
02_download_pdb.py — 批量下载 CullPDB 数据集的 PDB/CIF 文件

输入:
  - 3.0/data/cullpdb_chain_list.csv  (任务 1.1 产出)
  - 1.0/test/pdb_files/              (Paper 1 已下载的 855 个 PDB)

输出:
  - 3.0/data/pdb_files/{PDB_ID}.pdb 或 .cif  (所有结构文件)
  - 3.0/data/download_failures.txt   (下载失败的 PDB ID 列表)

流程:
  1. 从 CSV 提取所有唯一 PDB ID
  2. 已存在于 1.0/test/pdb_files/ 的直接复制
  3. 已存在于 3.0/data/pdb_files/ 的跳过 (断点续传)
  4. 剩余的从 RCSB 并发下载 (先尝试 .pdb，404 则回退 .cif)

注意: 较新的 PDB 条目可能只有 mmCIF 格式，脚本自动回退。
"""

import os
import csv
import shutil
import time
import requests
import concurrent.futures
from pathlib import Path

# ============ 配置 ============
CSV_PATH = "3.0/data/cullpdb_chain_list.csv"
PAPER1_PDB_DIR = "1.0/test/pdb_files"
OUTPUT_PDB_DIR = "3.0/data/pdb_files"
FAILURE_LOG = "3.0/data/download_failures.txt"

API_URL_PDB = "https://files.rcsb.org/download/{pdb_id}.pdb"
API_URL_CIF = "https://files.rcsb.org/download/{pdb_id}.cif"
MAX_RETRIES = 3
NUM_THREADS = 16
TIMEOUT = 60

# ============ 函数 ============

def get_unique_pdb_ids(csv_path):
    """从 CSV 提取唯一 PDB ID 列表"""
    pdb_ids = set()
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            pdb_ids.add(row["pdb_id"])
    return sorted(pdb_ids)


def copy_from_paper1(pdb_ids, src_dir, dst_dir):
    """从 Paper 1 目录复制已有 PDB 文件，返回已复制的 ID 集合"""
    copied = set()
    for pdb_id in pdb_ids:
        src = os.path.join(src_dir, f"{pdb_id}.pdb")
        dst = os.path.join(dst_dir, f"{pdb_id}.pdb")
        if os.path.exists(src):
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
            copied.add(pdb_id)
    return copied


def _file_exists(pdb_id, dst_dir):
    """检查 .pdb 或 .cif 是否已存在"""
    for ext in (".pdb", ".cif"):
        p = os.path.join(dst_dir, f"{pdb_id}{ext}")
        if os.path.exists(p) and os.path.getsize(p) > 100:
            return True
    return False


def download_one(pdb_id, dst_dir):
    """下载单个结构文件，先尝试 .pdb，404 则回退 .cif。返回 (pdb_id, success: bool)"""
    if _file_exists(pdb_id, dst_dir):
        return (pdb_id, True)

    # 尝试 .pdb 然后 .cif
    for url_tmpl, ext in [(API_URL_PDB, ".pdb"), (API_URL_CIF, ".cif")]:
        url = url_tmpl.format(pdb_id=pdb_id)
        dst = os.path.join(dst_dir, f"{pdb_id}{ext}")
        for attempt in range(MAX_RETRIES):
            try:
                resp = requests.get(url, timeout=TIMEOUT)
                if resp.status_code == 200 and len(resp.content) > 100:
                    with open(dst, "wb") as f:
                        f.write(resp.content)
                    return (pdb_id, True)
                if resp.status_code == 404:
                    break  # 该格式不存在，尝试下一个格式
            except (requests.RequestException, IOError):
                pass
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 * (attempt + 1))

    return (pdb_id, False)


def download_batch(pdb_ids, dst_dir):
    """并发下载一批 PDB 文件"""
    successes = 0
    failures = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_THREADS) as pool:
        futures = {pool.submit(download_one, pid, dst_dir): pid for pid in pdb_ids}
        done_count = 0
        total = len(pdb_ids)
        for future in concurrent.futures.as_completed(futures):
            pid, ok = future.result()
            done_count += 1
            if ok:
                successes += 1
            else:
                failures.append(pid)
            if done_count % 100 == 0 or done_count == total:
                print(f"  Progress: {done_count}/{total}  (ok={successes}, fail={len(failures)})")

    return successes, failures


# ============ Main ============

if __name__ == "__main__":
    t0 = time.time()
    os.makedirs(OUTPUT_PDB_DIR, exist_ok=True)

    # 1. 提取唯一 PDB ID
    all_ids = get_unique_pdb_ids(CSV_PATH)
    print(f"Unique PDB IDs from CullPDB: {len(all_ids)}")

    # 2. 从 Paper 1 复制已有文件
    copied = copy_from_paper1(all_ids, PAPER1_PDB_DIR, OUTPUT_PDB_DIR)
    print(f"Copied from Paper 1 (1.0/test/pdb_files/): {len(copied)}")

    # 3. 确定需要下载的
    already_exist = set()
    for pid in all_ids:
        if _file_exists(pid, OUTPUT_PDB_DIR):
            already_exist.add(pid)

    to_download = [pid for pid in all_ids if pid not in already_exist]
    print(f"Already in output dir: {len(already_exist)}")
    print(f"Need to download: {len(to_download)}")

    # 4. 并发下载
    if to_download:
        print(f"\nDownloading {len(to_download)} PDB files ({NUM_THREADS} threads)...")
        n_ok, failed = download_batch(to_download, OUTPUT_PDB_DIR)
        print(f"\nDownload complete: success={n_ok}, failed={len(failed)}")
    else:
        failed = []
        print("Nothing to download.")

    # 5. 记录失败
    if failed:
        with open(FAILURE_LOG, "w") as f:
            for pid in sorted(failed):
                f.write(pid + "\n")
        print(f"Failures written to {FAILURE_LOG}")
    else:
        # 清除旧的失败日志
        if os.path.exists(FAILURE_LOG):
            os.remove(FAILURE_LOG)

    # 6. 最终统计
    final_count = sum(1 for pid in all_ids if _file_exists(pid, OUTPUT_PDB_DIR))
    n_pdb = sum(1 for pid in all_ids
                if os.path.exists(os.path.join(OUTPUT_PDB_DIR, f"{pid}.pdb")))
    n_cif = sum(1 for pid in all_ids
                if not os.path.exists(os.path.join(OUTPUT_PDB_DIR, f"{pid}.pdb"))
                and os.path.exists(os.path.join(OUTPUT_PDB_DIR, f"{pid}.cif")))
    elapsed = time.time() - t0
    print(f"\n{'='*50}")
    print(f"Final: {final_count}/{len(all_ids)} structure files available")
    print(f"  .pdb: {n_pdb},  .cif: {n_cif}")
    print(f"Time: {elapsed:.1f}s")
