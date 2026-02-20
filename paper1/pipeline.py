import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from phase2_forward import (parse_pdb, compute_geometry, reconstruct_3d,
                             kabsch_rmsd, BETA)

def parse_ss_from_pdb(pdb_path, chain):
    helices = []
    sheets  = []
    with open(pdb_path) as f:
        for ln in f:
            if ln.startswith('HELIX'):
                ch = ln[19].strip()
                if ch == chain:
                    try:
                        s = int(ln[21:25])
                        e = int(ln[33:37])
                        helices.append((s, e))
                    except ValueError:
                        pass
            elif ln.startswith('SHEET'):
                ch = ln[21].strip()
                if ch == chain:
                    try:
                        s = int(ln[22:26])
                        e = int(ln[33:37])
                        sheets.append((s, e))
                    except ValueError:
                        pass
    return helices, sheets

def get_ss_per_residue(pdb_path, chain, n_residues):
    helices, sheets = parse_ss_from_pdb(pdb_path, chain)
    res_seq = []
    with open(pdb_path) as f:
        for ln in f:
            if ln.startswith('ATOM') and ln[12:16].strip() == 'CA':
                if chain and ln[21] != chain:
                    continue
                res_seq.append(int(ln[22:26]))
    seen = set()
    unique_seq = []
    for r in res_seq:
        if r not in seen:
            seen.add(r)
            unique_seq.append(r)
    res_seq = unique_seq[:n_residues]

    ss = []
    for r in res_seq:
        assigned = 'C'
        for s, e in helices:
            if s <= r <= e:
                assigned = 'H'; break
        if assigned == 'C':
            for s, e in sheets:
                if s <= r <= e:
                    assigned = 'E'; break
        ss.append(assigned)
    return ss

def exact_decomposition(kappa, tau, beta_inner, L):
    kv = kappa[:L]
    Lv = L - 2
    psi = kv * np.exp(1j * np.cumsum(tau[:L]))

    Vc = np.zeros(Lv, dtype=complex)
    bp_a = np.zeros(Lv)
    bm_a = np.zeros(Lv)
    for n in range(1, L - 1):
        i = n - 1
        bp_a[i] = 0.5 * (beta_inner[min(n, L-1)] + beta_inner[min(n+1, L-1)])
        bm_a[i] = 0.5 * (beta_inner[max(n-1, 0)] + beta_inner[min(n, L-1)])
        Vc[i] = (bp_a[i]*(psi[n+1]-psi[n]) - bm_a[i]*(psi[n]-psi[n-1])) / psi[n]

    V_re = np.real(Vc)
    V_im = np.imag(Vc)

    rp = kv[2:] / kv[1:-1]
    rm = kv[:-2] / kv[1:-1]
    tau_np1 = tau[2:L]
    tau_n   = tau[1:L-1]
    Vr_check = bp_a*rp*np.cos(tau_np1) + bm_a*rm*np.cos(tau_n) - (bp_a + bm_a)
    Vi_check = bp_a*rp*np.sin(tau_np1) - bm_a*rm*np.sin(tau_n)
    err = max(np.max(np.abs(Vr_check - V_re)), np.max(np.abs(Vi_check - V_im)))

    return V_re, V_im, bp_a, bm_a, err

def geometry_dominance(kappa, tau, resnames, V_re_true):
    L = min(len(kappa), len(tau))
    kv = kappa[:L]
    Lv = L - 2
    bp_u = np.ones(Lv)
    bm_u = np.ones(Lv)
    rp = kv[2:] / kv[1:-1]
    rm = kv[:-2] / kv[1:-1]
    tau_np1 = tau[2:L]
    tau_n   = tau[1:L-1]
    Vr_uniform = bp_u*rp*np.cos(tau_np1) + bm_u*rm*np.cos(tau_n) - (bp_u + bm_u)
    corr = np.corrcoef(V_re_true, Vr_uniform)[0, 1]
    return corr

def dispersion_rmse_by_ss(kappa, tau, V_re, bp_a, bm_a, ss_list, L):
    Lv = L - 2
    tau_true = tau[1:Lv+1]
    ss_v = ss_list[1:Lv+1] if len(ss_list) > Lv else ss_list[:Lv]

    tau_pred = np.zeros(Lv)
    for i in range(Lv):
        arg = 1.0 + V_re[i] / (bp_a[i] + bm_a[i])
        tau_pred[i] = np.arccos(np.clip(arg, -1, 1))

    results = {}
    for ss_type in ['H', 'E', 'C', 'ALL']:
        if ss_type == 'ALL':
            idx = list(range(min(Lv, len(tau_true), len(ss_v))))
        else:
            idx = [i for i in range(min(Lv, len(tau_true), len(ss_v)))
                   if ss_v[i] == ss_type]
        if len(idx) < 3:
            results[ss_type] = (np.nan, 0)
            continue
        tp = np.abs(tau_pred[idx])
        tt = np.abs(tau_true[idx])
        rmse_deg = np.degrees(np.sqrt(np.mean((tp - tt)**2)))
        results[ss_type] = (rmse_deg, len(idx))
    return results

def vre_only_recursion(kappa, tau, bl, coords, resnames, L):
    N = len(resnames)
    beta_arr = np.array([BETA.get(r, 1.0) for r in resnames])
    beta_inner = beta_arr[1:N-1][:L]
    kv = kappa[:L]
    Lv = L - 2

    psi = kv * np.exp(1j * np.cumsum(tau[:L]))
    bp_a = np.zeros(Lv); bm_a = np.zeros(Lv)
    V_re = np.zeros(Lv)
    for n in range(1, L-1):
        i = n - 1
        bp_a[i] = 0.5*(beta_inner[min(n,L-1)] + beta_inner[min(n+1,L-1)])
        bm_a[i] = 0.5*(beta_inner[max(n-1,0)] + beta_inner[min(n,L-1)])
        Vc = (bp_a[i]*(psi[n+1]-psi[n]) - bm_a[i]*(psi[n]-psi[n-1])) / psi[n]
        V_re[i] = np.real(Vc)

    tau_r = np.zeros(L)
    tau_r[0] = tau[0]; tau_r[1] = tau[1]
    for i in range(Lv):
        n = i + 1
        C = V_re[i] + (bp_a[i]+bm_a[i]) - bm_a[i]*np.cos(tau_r[n])
        D = bm_a[i]*np.sin(tau_r[n])
        if n+1 < L:
            tau_r[n+1] = np.arctan2(D, C)

    dr0 = coords[1]-coords[0]; t0 = dr0/np.linalg.norm(dr0)
    dr1 = coords[2]-coords[1]; t1 = dr1/np.linalg.norm(dr1)
    n0 = t1 - np.dot(t1,t0)*t0; n0 /= np.linalg.norm(n0)
    c_r = reconstruct_3d(np.ones(L)*np.mean(kv), tau_r[:L], bl, coords[0], t0, n0)
    return kabsch_rmsd(c_r, coords)

def analyze_one(pdb_path, chain, label=""):
    pdb_id = os.path.basename(pdb_path).replace('.pdb', '')
    coords, resnames = parse_pdb(pdb_path, chain)
    N = len(resnames)
    kappa, tau, bl = compute_geometry(coords)
    L = min(len(kappa), len(tau))
    beta_arr = np.array([BETA.get(r, 1.0) for r in resnames])
    beta_inner = beta_arr[1:N-1][:L]

    print(f"\n{'='*70}")
    print(f"  {pdb_id} chain {chain} N={N} L={L}  {label}")
    print(f"{'='*70}")

    V_re, V_im, bp_a, bm_a, err = exact_decomposition(kappa, tau, beta_inner, L)
    print(f"  [1] Exact decomposition error: {err:.2e} {'PASS' if err < 1e-12 else 'FAIL'}")

    ratio = np.mean(np.abs(V_im)) / np.mean(np.abs(V_re))
    print(f"  [2] |V_im|/|V_re| = {ratio:.4f} ({ratio*100:.1f}%)")

    corr_geom = geometry_dominance(kappa, tau, resnames, V_re)
    print(f"  [3] corr(V_true_beta, V_uniform_beta) = {corr_geom:.4f}")

    ss = get_ss_per_residue(pdb_path, chain, N)
    n_h = ss.count('H'); n_e = ss.count('E'); n_c = ss.count('C')
    print(f"  [4] SS Distribution: H={n_h} E={n_e} C={n_c}")
    disp = dispersion_rmse_by_ss(kappa, tau, V_re, bp_a, bm_a, ss, L)
    for st in ['H', 'E', 'C', 'ALL']:
        rmse, cnt = disp[st]
        if cnt > 0:
            print(f"      {st:4s}: RMSE={rmse:6.1f}°  (n={cnt})")

    rmsd_vre = vre_only_recursion(kappa, tau, bl, coords, resnames, L)
    print(f"  [5] V_re-only recursion RMSD = {rmsd_vre:.1f} A")

    return {
        'pdb_id': pdb_id, 'chain': chain, 'N': N, 'L': L,
        'decomp_err': err, 'vim_vre_ratio': ratio,
        'geom_corr': corr_geom, 'disp_rmse': disp,
        'ss_counts': {'H': n_h, 'E': n_e, 'C': n_c},
        'vre_rmsd': rmsd_vre, 'label': label,
    }

if __name__ == '__main__':
    with open('selected_100.txt') as f:
        header = f.readline()
        line = f.readline().strip().split('\t')
    chain_id, pdb_id, chain, scop_cls, label = line[0], line[1], line[2], line[3], line[4]
    pdb_path = f'pdb_files/{pdb_id}.pdb'
    print(f"Testing Protein: {pdb_id} chain={chain} class={scop_cls} ({label})")
    result = analyze_one(pdb_path, chain, label)
    print(f"\n{'='*70}")
    print("  Pipeline Test Completed")
    print(f"{'='*70}")