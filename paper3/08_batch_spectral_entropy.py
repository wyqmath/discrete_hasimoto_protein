#!/usr/bin/env python3
"""
08_batch_spectral_entropy.py
=============================
Batch computation of spectral entropy H_spec[n] for all proteins × all σ.

Input:
  - 3.0/data/dataset_index.csv
  - 3.0/data/geometry/{pdb}_{chain}.npz  (keys: V_re, E)
  - 3.0/data/dssp/{pdb}_{chain}.npy

Output:
  - 3.0/data/hspec_sigma{σ}.npz  for σ ∈ {3,4,5,6,7,8}
    keys: hspec_all, labels_all, E_all, chain_ids
  - Console: per-σ summary statistics

Each .npz contains:
  hspec_all  : float64 array — concatenated H_spec for all residues (aligned region)
  labels_all : U1 array — DSSP labels (H/E/C) for each residue
  E_all      : float64 array — integrability error E[n] for each residue
  chain_ids  : U10 array — chain tag for each residue (e.g. '8OSP_A')
"""

import numpy as np
from scipy.signal import stft as scipy_stft
import pandas as pd
import os
import time

# ============================================================
# Core functions (self-contained, copied from 07_stft)
# ============================================================

def compute_stft(V_re, sigma):
    """Compute STFT of V_re using a Gaussian window."""
    nperseg = int(round(6 * sigma))
    if nperseg % 2 == 0:
        nperseg += 1
    if nperseg > len(V_re):
        nperseg = len(V_re) if len(V_re) % 2 == 1 else len(V_re) - 1

    noverlap = nperseg - 1  # slide by 1 residue

    freqs, times, Zxx = scipy_stft(
        V_re,
        fs=1.0,
        window=('gaussian', sigma),
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,
        padded=False
    )

    Sxx = np.abs(Zxx) ** 2
    return freqs, times, Sxx


def compute_spectral_entropy(Sxx):
    """Compute normalized spectral entropy from STFT power spectrum."""
    K, T = Sxx.shape
    H_spec = np.full(T, np.nan)
    log_K = np.log(K)
    if log_K == 0:
        return H_spec

    for t in range(T):
        col = Sxx[:, t]
        total = col.sum()
        if total <= 0:
            continue
        p = col / total
        mask = p > 0
        H = -np.sum(p[mask] * np.log(p[mask]))
        H_spec[t] = H / log_K
    return H_spec


def align_hspec_to_signal(times, H_spec, L):
    """Align H_spec to original signal indices [0, L-1] via nearest-neighbor."""
    H_aligned = np.full(L, np.nan)
    for i in range(L):
        idx = np.argmin(np.abs(times - i))
        if np.abs(times[idx] - i) <= 0.5:
            H_aligned[i] = H_spec[idx]
    return H_aligned


def compute_hspec_for_chain(V_re, sigma):
    """
    Full pipeline: V_re → STFT → spectral entropy → aligned to V_re length.
    Returns H_spec array of length len(V_re), with NaN at uncovered edges.
    """
    L = len(V_re)
    if L < 4:
        return np.full(L, np.nan)

    freqs, times, Sxx = compute_stft(V_re, sigma)
    H_spec_raw = compute_spectral_entropy(Sxx)
    H_aligned = align_hspec_to_signal(times, H_spec_raw, L)
    return H_aligned


# ============================================================
# Main
# ============================================================

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, 'data')

    # Load dataset index
    index_path = os.path.join(data_dir, 'dataset_index.csv')
    df = pd.read_csv(index_path)
    print(f"Dataset: {len(df)} chains")

    sigmas = [3, 4, 5, 6, 7, 8]

    # First pass: collect E and labels (sigma-independent)
    # Also pre-load V_re for all chains
    print("\n--- Pre-loading geometry and DSSP data ---")
    chain_data = []  # list of (chain_tag, V_re, E, dssp_aligned)
    skipped = 0

    for _, row in df.iterrows():
        tag = f"{row['pdb_id']}_{row['chain_id']}"
        geo_path = os.path.join(data_dir, row['geometry_file'])
        dssp_path = os.path.join(data_dir, row['dssp_file'])

        if not os.path.exists(geo_path) or not os.path.exists(dssp_path):
            skipped += 1
            continue

        geo = np.load(geo_path)
        V_re = geo['V_re']
        E = geo['E']
        dssp_full = np.load(dssp_path, allow_pickle=True)

        L_vre = len(V_re)
        # Aligned DSSP: dssp[2:N-2] where N = len(dssp_full)
        N = len(dssp_full)
        dssp_aligned = dssp_full[2:N-2]

        # Verify alignment
        if len(dssp_aligned) != L_vre:
            # Try to handle minor mismatches by truncation
            min_len = min(len(dssp_aligned), L_vre)
            if min_len < 4:
                skipped += 1
                continue
            dssp_aligned = dssp_aligned[:min_len]
            V_re = V_re[:min_len]
            E = E[:min_len]

        chain_data.append((tag, V_re, E, dssp_aligned))

    print(f"Loaded: {len(chain_data)} chains, skipped: {skipped}")

    # Compute E_all and labels_all (sigma-independent)
    all_E = []
    all_labels = []
    all_chain_ids = []
    for tag, V_re, E, dssp_aligned in chain_data:
        all_E.append(E)
        all_labels.append(dssp_aligned)
        all_chain_ids.append(np.full(len(E), tag))

    E_all = np.concatenate(all_E)
    labels_all = np.concatenate(all_labels)
    chain_ids_all = np.concatenate(all_chain_ids)
    total_residues = len(E_all)
    print(f"Total residues (aligned): {total_residues}")

    # Per-sigma computation
    for sigma in sigmas:
        t0 = time.time()
        print(f"\n--- σ = {sigma} ---")

        all_hspec = []
        nan_count = 0

        for i, (tag, V_re, E, dssp_aligned) in enumerate(chain_data):
            H_spec = compute_hspec_for_chain(V_re, sigma)
            # Truncate to same length as dssp_aligned (in case of mismatch fix)
            H_spec = H_spec[:len(dssp_aligned)]
            all_hspec.append(H_spec)
            nan_count += np.isnan(H_spec).sum()

            if (i + 1) % 500 == 0:
                print(f"  Processed {i+1}/{len(chain_data)} chains...")

        hspec_all = np.concatenate(all_hspec)
        elapsed = time.time() - t0

        # Statistics
        valid = ~np.isnan(hspec_all)
        n_valid = valid.sum()
        n_nan = nan_count

        print(f"  Total residues: {total_residues}")
        print(f"  Valid H_spec: {n_valid} ({100*n_valid/total_residues:.1f}%)")
        print(f"  NaN H_spec: {n_nan} ({100*n_nan/total_residues:.1f}%)")

        # Per-SS stats (valid only)
        for ss in ['H', 'E', 'C']:
            mask = (labels_all == ss) & valid
            if mask.sum() > 0:
                vals = hspec_all[mask]
                print(f"  H_spec mean ({ss}): {vals.mean():.4f} ± {vals.std():.4f}  (n={mask.sum()})")

        # Save
        out_path = os.path.join(data_dir, f'hspec_sigma{sigma}.npz')
        np.savez_compressed(
            out_path,
            hspec_all=hspec_all,
            labels_all=labels_all,
            E_all=E_all,
            chain_ids=chain_ids_all
        )
        print(f"  Saved: {out_path} ({elapsed:.1f}s)")

    # Summary
    print("\n=== DONE ===")
    print(f"Processed {len(chain_data)} chains, {total_residues} residues")
    print(f"Output files: hspec_sigma{{{','.join(map(str, sigmas))}}}.npz")


if __name__ == '__main__':
    main()
