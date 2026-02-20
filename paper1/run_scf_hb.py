import numpy as np
import json, time, sys, os
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(__file__))
from phase2_forward import parse_pdb, compute_geometry, kabsch_rmsd, KD, BETA

try:
    from numba import njit
    @njit(cache=True)
    def reconstruct_3d_fast(kappa, tau, bond_lengths, r0, t0, n0):
        N = len(bond_lengths) + 1
        t0 = t0 / np.sqrt(t0[0]**2 + t0[1]**2 + t0[2]**2)
        n0 = n0 / np.sqrt(n0[0]**2 + n0[1]**2 + n0[2]**2)
        b0 = np.cross(t0, n0)
        b0 = b0 / np.sqrt(b0[0]**2 + b0[1]**2 + b0[2]**2)
        n0 = np.cross(b0, t0)
        coords = np.zeros((N, 3))
        coords[0] = r0
        tv = t0.copy(); nv = n0.copy(); bv = b0.copy()
        for i in range(N - 1):
            coords[i+1] = coords[i] + bond_lengths[i] * tv
            if i < len(kappa):
                ck = np.cos(kappa[i]); sk = np.sin(kappa[i])
                tn = ck*tv + sk*nv; nn = -sk*tv + ck*nv
                mag_t = np.sqrt(tn[0]**2+tn[1]**2+tn[2]**2)
                mag_n = np.sqrt(nn[0]**2+nn[1]**2+nn[2]**2)
                tv = tn/mag_t; nv = nn/mag_n
                bv = np.cross(tv, nv)
                bv = bv/np.sqrt(bv[0]**2+bv[1]**2+bv[2]**2)
            if i < len(tau):
                ct = np.cos(tau[i]); st = np.sin(tau[i])
                nn2 = ct*nv + st*bv; bn2 = -st*nv + ct*bv
                mag_n2 = np.sqrt(nn2[0]**2+nn2[1]**2+nn2[2]**2)
                mag_b2 = np.sqrt(bn2[0]**2+bn2[1]**2+bn2[2]**2)
                nv = nn2/mag_n2; bv = bn2/mag_b2
        return coords
    _k = np.array([0.5, 0.5]); _t = np.array([0.1])
    _bl = np.array([3.8, 3.8, 3.8]); _r = np.zeros(3)
    _tv = np.array([1.,0.,0.]); _nv = np.array([0.,1.,0.])
    reconstruct_3d_fast(_k, _t, _bl, _r, _tv, _nv)
    HAVE_NUMBA = True
except ImportError:
    from phase2_forward import reconstruct_3d as reconstruct_3d_fast
    HAVE_NUMBA = False

def psi_from_kt(kappa, tau):
    if len(tau) < len(kappa):
        tau = np.concatenate([[0.0], tau])
    return kappa * np.exp(1j * np.cumsum(tau))

def kt_from_psi(psi):
    kappa = np.abs(psi)
    phi = np.angle(psi)
    tau = np.diff(phi)
    tau = (tau + np.pi) % (2*np.pi) - np.pi
    return kappa, tau

def compute_V_nl(coords, hydro, kappa, L, ssm=5):
    N = len(coords)
    chi = np.clip(hydro[:N], 0, 4.5) / 4.5
    diff = coords[:, None, :] - coords[None, :, :]
    d2 = np.sum(diff**2, axis=2)
    d = np.sqrt(np.maximum(d2, 0.25))
    ss = np.abs(np.arange(N)[:, None] - np.arange(N)[None, :])
    K_mat = np.exp(-((d - 7.0)/3.0)**2)
    V_h = -np.sum(np.outer(chi, chi) * K_mat * (ss >= ssm), axis=1)
    V_s = np.sum(1e-3 / d**12 * (ss >= 3), axis=1)
    return (V_h + V_s)[:L]

def compute_V_hb(coords, L, lam_hb=2.0):
    """H-bond proxy: d(i, i+4) ~ 6.2 A (alpha-helix)"""
    Nc = len(coords)
    V = np.zeros(min(Nc, L))
    if Nc <= 4:
        return V[:L]
    d_i4 = np.sqrt(np.sum((coords[4:] - coords[:-4])**2, axis=1))
    hb_energy = lam_hb * (d_i4 - 6.2)**2 * np.exp(-((d_i4 - 6.2)/2.0)**2)
    n_hb = len(hb_energy)
    for i in range(n_hb):
        if i < len(V):
            V[i] += hb_energy[i] * 0.5
        if i + 4 < len(V):
            V[i+4] += hb_energy[i] * 0.5
    return V[:L]

def scf_one_combo_hb(rn, bl, r0, t0, n0, ct, tau_native, dt, ns, mu, lh, ki, lam_hb):
    """SCF + H-bond, returns (best_rmsd, final_k_mean, tau_corr)"""
    N = len(rn); L = N - 3
    ba = np.array([BETA.get(r, 1.0) for r in rn])
    hy = np.array([KD.get(r, 0.0) for r in rn])
    bi = ba[1:N-1][:L]
    bp = 0.5*(bi[np.minimum(np.arange(L), L-1)] +
              bi[np.minimum(np.arange(L)+1, L-1)])
    bm = 0.5*(bi[np.maximum(np.arange(L)-1, 0)] +
              bi[np.minimum(np.arange(L), L-1)])
    psi = psi_from_kt(np.full(L, ki), np.zeros(L))
    best_rmsd = 999.0
    best_tau_corr = 0.0
    best_k_mean = None
    for step in range(ns):
        k, t = kt_from_psi(psi)
        k = np.clip(k, 0.01, 3.0)
        psi = psi_from_kt(k, t)
        c = reconstruct_3d_fast(k, t, bl, r0, t0, n0)
        V = lh * compute_V_nl(c, hy, k, L) + mu + bi * 0.1
        V = V + compute_V_hb(c, L, lam_hb)
        lap = np.zeros(L, dtype=complex)
        lap[1:-1] = bp[1:-1]*(psi[2:]-psi[1:-1]) - bm[1:-1]*(psi[1:-1]-psi[:-2])
        H_psi = -lap + V * psi
        psi_new = psi - 1j * dt * H_psi
        k_new = np.clip(np.abs(psi_new), 0.01, 3.0)
        psi = k_new * np.exp(1j * np.angle(psi_new))
        if step % 50 == 49 or step == ns - 1:
            kc, tc = kt_from_psi(psi)
            cc = reconstruct_3d_fast(kc, tc, bl, r0, t0, n0)
            rm = kabsch_rmsd(cc, ct)
            if rm < best_rmsd:
                best_rmsd = rm
                best_k_mean = float(np.mean(kc))
                Lmin = min(len(tc), len(tau_native))
                if Lmin > 5:
                    try:
                        corr, _ = pearsonr(tc[:Lmin], tau_native[:Lmin])
                        best_tau_corr = float(corr) if np.isfinite(corr) else 0.0
                    except:
                        best_tau_corr = 0.0
    if best_k_mean is None:
        kf, _ = kt_from_psi(psi)
        best_k_mean = float(np.mean(kf))
    return best_rmsd, best_k_mean, best_tau_corr

PARAM_GRID_HB = []
for dt_v in [0.002, 0.005, 0.01]:
    for lam in [0.5, 1.0, 3.0, 5.0]:
        for mu_v in [0.5, 1.0, 2.0]:
            PARAM_GRID_HB.append((dt_v, lam, mu_v, 1.0, 2.0))

N_STEPS = 200
PDB_DIR = 'pdb_files'

def analyze_scf_hb_one(entry):
    pdb_id = entry['pdb_id']
    chain = entry['chain']
    try:
        pdb_path = os.path.join(PDB_DIR, f"{pdb_id}.pdb")
        ct, rn = parse_pdb(pdb_path, chain)
        N = len(rn)
        kt, tt, bl = compute_geometry(ct)
        dr0 = ct[1]-ct[0]; t0 = dr0/np.linalg.norm(dr0)
        dr1 = ct[2]-ct[1]; t1 = dr1/np.linalg.norm(dr1)
        n0 = t1 - np.dot(t1, t0)*t0; n0 /= np.linalg.norm(n0)
        k_mean_target = float(np.mean(kt))
        tau_native = tt

        best_rmsd = 999.0
        best_k_mean = None
        best_tau_corr = 0.0
        best_params = None
        for dt_v, lam, mu_v, ki, lhb in PARAM_GRID_HB:
            try:
                rm, km, tc = scf_one_combo_hb(
                    rn, bl, ct[0], t0, n0, ct, tau_native,
                    dt=dt_v, ns=N_STEPS, mu=mu_v, lh=lam, ki=ki, lam_hb=lhb)
                if rm < best_rmsd:
                    best_rmsd = rm
                    best_k_mean = km
                    best_tau_corr = tc
                    best_params = (dt_v, lam, mu_v, ki, lhb)
            except:
                pass
        return {
            'pdb_id': pdb_id, 'chain': chain,
            'scop_class': entry['scop_class'], 'label': entry['label'],
            'N': N, 'k_mean_target': k_mean_target,
            'scf_best_rmsd': best_rmsd if best_rmsd < 900 else None,
            'scf_k_mean_final': best_k_mean,
            'scf_tau_corr': best_tau_corr,
            'scf_best_params': list(best_params) if best_params else None,
        }
    except Exception as e:
        return {
            'pdb_id': pdb_id, 'chain': chain,
            'scop_class': entry.get('scop_class', ''),
            'label': entry.get('label', ''),
            'N': entry.get('N', 0), 'k_mean_target': None,
            'scf_best_rmsd': None, 'scf_k_mean_final': None,
            'scf_tau_corr': None, 'scf_best_params': None,
            'error': str(e),
        }

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()

    with open('results_all.json') as f:
        DATA = json.load(f)

    if args.test:
        from collections import defaultdict
        by_cls = defaultdict(list)
        for d in DATA: by_cls[d['scop_class']].append(d)
        entries = []
        for cls in 'abcd': entries.extend(by_cls[cls][:6])
        out_file = 'scf_hb_results_test.json'
    else:
        entries = DATA
        out_file = 'scf_hb_results_all.json'

    n = len(entries)
    w = min(args.workers, cpu_count())
    print(f"SCF+HB scan: {n}proteins, {len(PARAM_GRID_HB)}combos x {N_STEPS}steps, {w} workers")
    print(f"numba: {'YES' if HAVE_NUMBA else 'NO (slow)'}")

    t0_time = time.time()
    results = []
    with Pool(w) as pool:
        for r in tqdm(pool.imap_unordered(analyze_scf_hb_one, entries),
                      total=n, desc="SCF+HB", unit="prot"):
            results.append(r)

    elapsed = time.time() - t0_time
    ok = [r for r in results if r.get('scf_best_rmsd') is not None]

    with open(out_file, 'w') as f:
        json.dump(results, f, indent=1)

    print(f"\nDone in {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"  success: {len(ok)}, fail: {len(results)-len(ok)}")
    if ok:
        rmsds = [r['scf_best_rmsd'] for r in ok]
        kms = [r['scf_k_mean_final'] for r in ok]
        tcs = [r['scf_tau_corr'] for r in ok if r['scf_tau_corr'] is not None]
        kts = [r['k_mean_target'] for r in ok if r['k_mean_target']]
        print(f"  RMSD: mean={np.mean(rmsds):.1f}min={min(rmsds):.1f}max={max(rmsds):.1f}")
        print(f"  k_mean_final: mean={np.mean(kms):.3f}")
        if kts: print(f"  k_mean_target: mean={np.mean(kts):.3f}")
        if tcs: print(f"  tau_corr: mean={np.mean(tcs):.3f} median={np.median(tcs):.3f}")
    print(f"  saved: {out_file}")