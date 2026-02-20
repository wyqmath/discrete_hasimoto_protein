"""
Phase 2: Core Tool Library + Forward Prediction Validation
===================================
Provides base functions shared across all phases, including Phase 2 forward prediction experiments.

Core Tools:
  parse_pdb        - Parse PDB files, extract Cα coordinates and residue names
  compute_geometry  - Compute discrete Frenet geometry (κ, τ, bond_lengths) from Cα coordinates
  reconstruct_3d    - Reconstruct 3D coordinates from (κ, τ, bond_lengths) (RMSD=0, machine precision)
  kabsch_rmsd       - RMSD after Kabsch alignment
  invert_veff       - Invert complex V_eff from geometry (including V_re and V_im)
  energy / energy_decompose - Energy functional and its decomposition

Phase 2 Negative Conclusions:
  - V_im ≈ 29% of V_re, non-negligible → stationary equation method fails
  - Energy minimization: True structure is a local minimum, but L-BFGS-B fails to find it (non-convex landscape)
  - ITP (Imaginary Time Propagation): Ground state |ψ| has low correlation with κ, phase information lost

Usage: python phase2_forward.py  (run validation)
      from phase2_forward import *  (import as tool library)
"""
import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d

KD = {
    'ILE': 4.5, 'VAL': 4.2, 'LEU': 3.8, 'PHE': 2.8, 'CYS': 2.5,
    'MET': 1.9, 'ALA': 1.8, 'GLY':-0.4, 'THR':-0.7, 'SER':-0.8,
    'TRP':-0.9, 'TYR':-1.3, 'PRO':-1.6, 'HIS':-3.2, 'GLU':-3.5,
    'GLN':-3.5, 'ASP':-3.5, 'ASN':-3.5, 'LYS':-3.9, 'ARG':-4.5,
}
BETA = {
    'PRO':1.50,'TRP':1.20,'PHE':1.15,'TYR':1.15,'HIS':1.10,
    'ILE':1.05,'VAL':1.05,'LEU':1.00,'THR':1.00,'CYS':0.95,
    'MET':0.95,'SER':0.90,'ALA':0.85,'ASN':0.85,'ASP':0.85,
    'GLU':0.80,'GLN':0.80,'LYS':0.75,'ARG':0.75,'GLY':0.30,
}

def parse_pdb(path, chain=None):
    cur, rn = [], []
    for ln in open(path):
        if ln.startswith('ATOM') and ln[12:16].strip() == 'CA':
            if chain and ln[21] != chain: continue
            cur.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            rn.append(ln[17:20].strip())
    return np.array(cur), rn

def compute_geometry(coords):
    dr = np.diff(coords, axis=0)
    bl = np.linalg.norm(dr, axis=1)
    t = dr / bl[:, None]
    kappa = np.arccos(np.clip(np.sum(t[:-1]*t[1:], axis=1), -1, 1))
    b = np.cross(t[:-1], t[1:])
    bn = np.linalg.norm(b, axis=1, keepdims=True)
    bh = b / np.where(bn < 1e-10, 1e-10, bn)
    ct = np.clip(np.sum(bh[:-1]*bh[1:], axis=1), -1, 1)
    st = np.sum(np.cross(bh[:-1], bh[1:]) * t[1:-1], axis=1)
    tau = np.arctan2(st, ct)
    return kappa, tau, bl

def reconstruct_3d(kappa, tau, bond_lengths, r0, t0, n0):
    N = len(bond_lengths) + 1
    t0 = t0/np.linalg.norm(t0)
    n0 = n0/np.linalg.norm(n0)
    b0 = np.cross(t0, n0); b0 /= np.linalg.norm(b0)
    n0 = np.cross(b0, t0)
    coords = np.zeros((N, 3)); coords[0] = r0
    tv, nv, bv = t0.copy(), n0.copy(), b0.copy()
    for i in range(N-1):
        coords[i+1] = coords[i] + bond_lengths[i]*tv
        if i < len(kappa):
            ck, sk = np.cos(kappa[i]), np.sin(kappa[i])
            tn = ck*tv + sk*nv; nn = -sk*tv + ck*nv
            tv = tn/np.linalg.norm(tn); nv = nn/np.linalg.norm(nn)
            bv = np.cross(tv, nv); bv /= np.linalg.norm(bv)
        if i < len(tau):
            ct, st = np.cos(tau[i]), np.sin(tau[i])
            nn = ct*nv + st*bv; bn = -st*nv + ct*bv
            nv = nn/np.linalg.norm(nn); bv = bn/np.linalg.norm(bn)
    return coords

def kabsch_rmsd(P, Q):
    p0 = P - P.mean(0); q0 = Q - Q.mean(0)
    H = p0.T @ q0
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1, 1, np.sign(d)]) @ U.T
    return np.sqrt(np.mean(np.sum((p0 @ R.T - q0)**2, axis=1)))

def invert_veff(kappa, tau, resnames, sigma=1.0):
    """Invert V_eff from geometry (complex V, no Re truncation)"""
    L = min(len(kappa), len(tau))
    if sigma > 0:
        ks = gaussian_filter1d(kappa[:L], sigma=sigma)
        ts = gaussian_filter1d(tau[:L], sigma=sigma)
    else:
        ks = kappa[:L].copy()
        ts = tau[:L].copy()
    N = len(resnames)
    beta = np.array([BETA.get(r, 1.0) for r in resnames])[1:N-1][:L]
    psi = ks * np.exp(1j * np.cumsum(ts))
    Vc = np.full(L-2, np.nan, dtype=complex)
    for n in range(1, L-1):
        if abs(psi[n]) < 1e-8: continue
        bp = .5*(beta[min(n,len(beta)-1)] + beta[min(n+1,len(beta)-1)])
        bm = .5*(beta[max(n-1,0)] + beta[min(n,len(beta)-1)])
        Vc[n-1] = (bp*(psi[n+1]-psi[n]) - bm*(psi[n]-psi[n-1])) / psi[n]
    return Vc, psi

def energy(x, Lk, bond_lengths, r0, t0, n0, hydro, beta_seq,
           lam_el=0.3, lam_h=0.5, lam_ster=5.0, lam_comp=0.5,
           lam_local=1.0, lam_hb=2.0):
    kv = x[:Lk]; tv = x[Lk:]
    c = reconstruct_3d(kv, tv, bond_lengths, r0, t0, n0)
    Nc = len(c)

    dk = np.diff(kv); dt = np.diff(tv)
    dt = (dt + np.pi) % (2*np.pi) - np.pi
    E_el = lam_el * np.sum(dk**2 + dt**2)

    k_target = 1.2
    E_local = lam_local * np.sum(beta_seq[:Lk] * (kv - k_target)**2)

    diff = c[:, None, :] - c[None, :, :]
    d2 = np.sum(diff**2, axis=2)
    seq_sep = np.abs(np.arange(Nc)[:, None] - np.arange(Nc)[None, :])

    hi = hydro[:Nc]
    hh = np.outer(hi, hi)
    mask_h = np.triu(seq_sep >= 5) & (hh > 0)
    d_h = np.sqrt(np.maximum(d2[mask_h], 0.25))
    E_hydro = -lam_h * np.sum(hh[mask_h] * np.exp(-((d_h - 7.0)/3.0)**2))

    mask_s = np.triu(seq_sep >= 3)
    d_s = np.sqrt(np.maximum(d2[mask_s], 0.25))
    close = d_s < 5.0
    E_ster = lam_ster * np.sum((5.0 - d_s[close])**3)

    cm = c.mean(0)
    rg = np.sqrt(np.mean(np.sum((c - cm)**2, 1)))
    rg_target = 2.5 * Nc**0.4
    E_comp = lam_comp * (rg - rg_target)**4

    E_hb = 0.0
    if lam_hb > 0 and Nc > 4:
        d_i4 = np.sqrt(np.sum((c[4:] - c[:-4])**2, axis=1))
        E_hb = lam_hb * np.sum((d_i4 - 6.2)**2 * np.exp(-((d_i4 - 6.2)/2.0)**2))

    return E_el + E_local + E_hydro + E_ster + E_comp + E_hb

def energy_decompose(x, Lk, bond_lengths, r0, t0, n0, hydro, beta_seq, **kw):
    """Return dict of individual energy terms."""
    kv = x[:Lk]; tv = x[Lk:]
    c = reconstruct_3d(kv, tv, bond_lengths, r0, t0, n0)
    Nc = len(c)
    lam_el = kw.get('lam_el', 0.3)
    lam_h = kw.get('lam_h', 0.5)
    lam_ster = kw.get('lam_ster', 5.0)
    lam_comp = kw.get('lam_comp', 0.5)
    lam_local = kw.get('lam_local', 1.0)
    lam_hb = kw.get('lam_hb', 2.0)

    dk = np.diff(kv); dt = np.diff(tv)
    dt = (dt + np.pi) % (2*np.pi) - np.pi
    E_el = lam_el * np.sum(dk**2 + dt**2)
    E_local = lam_local * np.sum(beta_seq[:Lk] * (kv - 1.2)**2)

    diff = c[:, None, :] - c[None, :, :]
    d2 = np.sum(diff**2, axis=2)
    seq_sep = np.abs(np.arange(Nc)[:, None] - np.arange(Nc)[None, :])
    hi = hydro[:Nc]; hh = np.outer(hi, hi)
    mask_h = np.triu(seq_sep >= 5) & (hh > 0)
    d_h = np.sqrt(np.maximum(d2[mask_h], 0.25))
    E_hydro = -lam_h * np.sum(hh[mask_h] * np.exp(-((d_h - 7.0)/3.0)**2))
    mask_s = np.triu(seq_sep >= 3)
    d_s = np.sqrt(np.maximum(d2[mask_s], 0.25))
    close = d_s < 5.0
    E_ster = lam_ster * np.sum((5.0 - d_s[close])**3)
    cm = c.mean(0)
    rg = np.sqrt(np.mean(np.sum((c - cm)**2, 1)))
    rg_target = 2.5 * Nc**0.4
    E_comp = lam_comp * (rg - rg_target)**4
    E_hb = 0.0
    if lam_hb > 0 and Nc > 4:
        d_i4 = np.sqrt(np.sum((c[4:] - c[:-4])**2, axis=1))
        E_hb = lam_hb * np.sum((d_i4 - 6.2)**2 * np.exp(-((d_i4 - 6.2)/2.0)**2))
    tot = E_el + E_local + E_hydro + E_ster + E_comp + E_hb
    return dict(E_el=E_el, E_local=E_local, E_hydro=E_hydro,
                E_ster=E_ster, E_comp=E_comp, E_hb=E_hb, Rg=rg, total=tot)

def main():
    print("="*65)
    print("  Phase 2: Forward Prediction MVP")
    print("="*65)

    coords_true, resnames = parse_pdb('1UBQ.pdb', 'A')
    N = len(resnames)
    kappa, tau, bl = compute_geometry(coords_true)
    L = min(len(kappa), len(tau))
    hydro = np.array([KD.get(r, 0.0) for r in resnames])
    beta_seq = np.array([BETA.get(r, 1.0) for r in resnames])

    dr0 = coords_true[1] - coords_true[0]; t0 = dr0/np.linalg.norm(dr0)
    dr1 = coords_true[2] - coords_true[1]; t1 = dr1/np.linalg.norm(dr1)
    n0 = t1 - np.dot(t1, t0)*t0; n0 /= np.linalg.norm(n0)

    print(f"  N={N}, L={L}")
    print(f"  kappa: [{np.degrees(kappa.min()):.0f}, {np.degrees(kappa.max()):.0f}] deg")
    print(f"  tau: [{np.degrees(tau.min()):.0f}, {np.degrees(tau.max()):.0f}] deg")

    coords_recon = reconstruct_3d(kappa, tau, bl, coords_true[0], t0, n0)
    rmsd0 = kabsch_rmsd(coords_recon, coords_true)
    print(f"\n  [Step 1] reconstruct_3d RMSD = {rmsd0:.6f} A")

    Vc, psi = invert_veff(kappa, tau, resnames, sigma=0.0)
    Lv = len(Vc)
    V_re = np.real(np.nan_to_num(Vc))
    V_im = np.imag(np.nan_to_num(Vc))
    print(f"\n  [Step 2] V_eff analysis (sigma=0, complex):")
    print(f"  |V_re| mean={np.mean(np.abs(V_re)):.4f}")
    print(f"  |V_im| mean={np.mean(np.abs(V_im)):.4f}")
    print(f"  Im/Re = {np.mean(np.abs(V_im))/np.mean(np.abs(V_re)):.4f}")
    print(f"  >>> V_im is ~{np.mean(np.abs(V_im))/np.mean(np.abs(V_re))*100:.0f}% of V_re")
    print(f"  >>> Cannot be ignored -> stationary eq approach abandoned")

    print(f'\n  [Step 3] Energy landscape validation:')
    x_true = np.concatenate([kappa[:L], tau[:L]])

    np.random.seed(42)
    print(f'  Scanning lambda parameters...')
    best_ratio = -999
    best_params = None
    for lam_el in [0.1, 0.3, 1.0]:
        for lam_h in [0.3, 0.5, 1.0]:
            for lam_local in [1.0, 3.0]:
                for lam_hb in [0.0, 1.0, 2.0]:
                    params = dict(lam_el=lam_el, lam_h=lam_h,
                                  lam_local=lam_local, lam_hb=lam_hb)
                    Et = energy(x_true, L, bl, coords_true[0], t0, n0,
                                hydro, beta_seq, **params)
                    Eps = []
                    for _ in range(5):
                        xp = x_true + 0.05*np.random.randn(2*L)
                        Eps.append(energy(xp, L, bl, coords_true[0], t0, n0,
                                          hydro, beta_seq, **params))
                    Ep = np.mean(Eps)
                    ratio = (Ep - Et) / (abs(Et) + 1e-6)
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_params = params
                        best_Et = Et
                        best_Ep = Ep

    print(f'  Best params: {best_params}')
    print(f'  E(true)={best_Et:.2f} E(pert)={best_Ep:.2f} gap={best_ratio:.4f}')
    is_min = best_ratio > 0
    print(f'  True is local min: {is_min}')

    print(f'\n  [Step 4] ITP with Re(V_eff) (Hermitian):')

    Vc_true, psi_true = invert_veff(kappa, tau, resnames, sigma=0.0)
    Lv = len(Vc_true)
    V_re = np.real(np.nan_to_num(Vc_true))
    beta_prop = np.array([BETA.get(r, 1.0) for r in resnames])[1:len(resnames)-1][:Lv]

    H_mat = np.zeros((Lv, Lv))
    for n in range(Lv):
        bp = 0.5*(beta_prop[min(n,len(beta_prop)-1)] + beta_prop[min(n+1,len(beta_prop)-1)])
        bm = 0.5*(beta_prop[max(n-1,0)] + beta_prop[min(n,len(beta_prop)-1)])
        H_mat[n,n] = -(bp+bm) - V_re[n]
        if n > 0: H_mat[n,n-1] = bm
        if n < Lv-1: H_mat[n,n+1] = bp

    evals = np.linalg.eigvalsh(H_mat)
    print(f'  H eigenvalues: min={evals[0]:.2f} max={evals[-1]:.2f}')
    print(f'  H is negative definite: {evals[-1] < 0}')

    if evals[-1] > 0:
        shift = evals[-1] + 0.1
        print(f'  Shifting H by {shift:.2f} to make negative definite')
        H_mat -= shift * np.eye(Lv)
        evals2 = np.linalg.eigvalsh(H_mat)
        print(f'  Shifted eigenvalues: min={evals2[0]:.2f} max={evals2[-1]:.2f}')

    evals_full, evecs = np.linalg.eigh(H_mat)
    psi_ground = evecs[:, -1]

    psi_ref_mod = kappa[1:Lv+1]
    if np.sum(psi_ground) < 0: psi_ground = -psi_ground
    psi_ground_scaled = psi_ground * (np.mean(psi_ref_mod) / np.mean(np.abs(psi_ground)))

    ck = np.corrcoef(np.abs(psi_ground_scaled), psi_ref_mod)[0,1]
    print(f'  |psi_ground| vs kappa_true: corr = {ck:.4f}')

    print(f'  Top eigenstates vs kappa:')
    for idx in range(-1, -6, -1):
        ev = evecs[:, idx]
        if np.sum(ev) < 0: ev = -ev
        c = np.corrcoef(np.abs(ev), psi_ref_mod)[0,1]
        print(f'    E={evals_full[idx]:.2f} corr={c:.3f}')

    print(f'\n  ITP from random start:')
    np.random.seed(42)
    psi_cur = np.abs(np.random.randn(Lv)) + 0.1
    psi_cur /= np.linalg.norm(psi_cur)

    dt = 0.01
    for it in range(2000):
        psi_new = psi_cur + dt * (H_mat @ psi_cur)
        psi_new /= np.linalg.norm(psi_new)
        psi_cur = psi_new

        if it % 500 == 0 or it == 1999:
            if np.sum(psi_cur) < 0: psi_cur = -psi_cur
            ps = psi_cur * (np.mean(psi_ref_mod) / np.mean(np.abs(psi_cur)))
            ck = np.corrcoef(np.abs(ps), psi_ref_mod)[0,1]
            overlap = np.abs(np.dot(psi_cur, evecs[:,-1]))
            print(f'    it={it:4d}: corr(|psi|,kappa)={ck:.3f} overlap_ground={overlap:.4f}')

if __name__ == '__main__':
    main()