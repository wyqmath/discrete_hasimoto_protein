"""
hasimoto_math.py — Core mathematical library for the discrete Hasimoto framework
=================================================================================
Pure analytic functions for discrete Frenet geometry, Hasimoto transform,
DNLS effective potential decomposition, and 3D coordinate reconstruction.

Equation references correspond to:
  Paper 1: "Structural barriers of the discrete Hasimoto map applied to
            protein backbone geometry" (Wang, 2025)
  Paper 2: "Integrable islands in the discrete Hasimoto map" (Wang, 2025)

  Eq.(2)  Discrete curvature  kappa[n]
  Eq.(3)  Discrete torsion    tau[n]
  Eq.(5)  Hasimoto map        psi[n] = kappa[n] * exp(i * sum(tau[k]))
  Eq.(8)  Coupling parameters beta_pm[n] = 1/|t[n]|, 1/|t[n-1]|
  Eq.(13) V_re[n] = beta+ * r+ * cos(tau[n+1]) + beta- * r- * cos(tau[n]) - (beta+ + beta-)
  Eq.(14) V_im[n] = beta+ * r+ * sin(tau[n+1]) - beta- * r- * sin(tau[n])
  Eq.(22) E[n] = |cos(tau[n]) - (1 + V_re[n] / (2*beta_avg))|
"""
import numpy as np


# ── PDB Parsing ──────────────────────────────────────────────

def parse_pdb(path, chain=None):
    """Parse PDB file, extract Ca coordinates and residue names.

    Returns:
        coords: ndarray [N, 3]
        resnames: list[str]
    """
    coords, resnames = [], []
    for ln in open(path):
        if ln.startswith('ATOM') and ln[12:16].strip() == 'CA':
            if chain and ln[21] != chain:
                continue
            coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            resnames.append(ln[17:20].strip())
    return np.array(coords), resnames


# ── Discrete Frenet Geometry ─────────────────────────────────

def compute_geometry(coords):
    """Compute discrete Frenet geometry from Ca coordinates.

    Args:
        coords: [N, 3] array of Ca positions
    Returns:
        kappa: [N-2] bond angles (curvature), Eq.(2)
        tau:   [N-3] dihedral angles (torsion), Eq.(3)
        bond_lengths: [N-1] consecutive Ca-Ca distances
    """
    dr = np.diff(coords, axis=0)
    bl = np.linalg.norm(dr, axis=1)
    t = dr / bl[:, None]

    cos_k = np.clip(np.sum(t[:-1] * t[1:], axis=1), -1, 1)
    kappa = np.arccos(cos_k)

    b = np.cross(t[:-1], t[1:])
    bn = np.linalg.norm(b, axis=1, keepdims=True)
    bh = b / np.where(bn < 1e-10, 1e-10, bn)

    ct = np.clip(np.sum(bh[:-1] * bh[1:], axis=1), -1, 1)
    st = np.sum(np.cross(bh[:-1], bh[1:]) * t[1:-1], axis=1)
    tau = np.arctan2(st, ct)

    return kappa, tau, bl


def compute_beta(bond_lengths):
    """Compute coupling parameters beta_pm[n], Eq.(8).

    Returns:
        beta_plus:  [N-2], forward coupling 1/|t[n]|
        beta_minus: [N-2], backward coupling 1/|t[n-1]|
    """
    beta_plus = 1.0 / bond_lengths[1:]
    beta_minus = 1.0 / bond_lengths[:-1]
    return beta_plus, beta_minus


# ── Hasimoto Transform ───────────────────────────────────────

def hasimoto_transform(kappa, tau):
    """Hasimoto map psi[n] = kappa[n] * exp(i * cumsum(tau)), Eq.(5).

    Returns:
        psi: complex array [min(len(kappa)-1, len(tau))]
    """
    L = min(len(kappa) - 1, len(tau))
    kappa_inner = kappa[1:L+1]
    phase = np.cumsum(tau[:L])
    return kappa_inner * np.exp(1j * phase)


# ── V_eff Exact Decomposition ───────────────────────────────

def decompose_veff(kappa, tau, beta_plus, beta_minus):
    """Exact decomposition of V_eff into V_re and V_im, Eq.(13)-(14).

    Returns:
        V_re, V_im, r_plus, r_minus: arrays of length L
    """
    L = min(len(kappa) - 2, len(tau) - 1)
    if L <= 0:
        return np.array([]), np.array([]), np.array([]), np.array([])

    idx = np.arange(1, L + 1)
    r_plus = kappa[idx + 1] / np.where(kappa[idx] < 1e-15, 1e-15, kappa[idx])
    r_minus = kappa[idx - 1] / np.where(kappa[idx] < 1e-15, 1e-15, kappa[idx])

    bp, bm = beta_plus[idx], beta_minus[idx]
    tau_fwd, tau_cur = tau[idx], tau[idx - 1]

    V_re = bp * r_plus * np.cos(tau_fwd) + bm * r_minus * np.cos(tau_cur) - (bp + bm)
    V_im = bp * r_plus * np.sin(tau_fwd) - bm * r_minus * np.sin(tau_cur)
    return V_re, V_im, r_plus, r_minus


# ── Integrability Error ──────────────────────────────────────

def integrability_error(kappa, tau, beta_plus, beta_minus):
    """Integrability error E[n], Eq.(22).

    E[n] = |cos(tau[n]) - (1 + V_re[n] / (2 * beta_avg))|

    Returns:
        E: array, beta_avg: scalar
    """
    V_re, V_im, _, _ = decompose_veff(kappa, tau, beta_plus, beta_minus)
    if len(V_re) == 0:
        return np.array([]), 0.0

    beta_avg = 0.5 * (np.mean(beta_plus) + np.mean(beta_minus))
    L = len(V_re)
    tau_n = tau[:L]
    E = np.abs(np.cos(tau_n) - (1.0 + V_re / (2.0 * beta_avg)))
    return E, beta_avg


# ── V_eff Direct Computation ────────────────────────────────

def compute_veff_direct(kappa, tau, beta_plus, beta_minus):
    """Direct V_eff via Hasimoto field, Eq.(9). For cross-validation."""
    L_k, L_t = len(kappa), len(tau)
    psi_full = np.zeros(L_k, dtype=complex)
    psi_full[0] = kappa[0]
    phase = 0.0
    for i in range(1, min(L_k, L_t + 1)):
        phase += tau[i - 1]
        psi_full[i] = kappa[i] * np.exp(1j * phase)

    L = min(L_k - 2, L_t - 1)
    if L <= 0:
        return np.array([], dtype=complex)

    idx = np.arange(1, L + 1)
    V_eff = np.full(L, np.nan + 0j)
    for i, n in enumerate(idx):
        if abs(psi_full[n]) < 1e-15:
            continue
        V_eff[i] = (beta_plus[n] * (psi_full[n+1] - psi_full[n])
                     - beta_minus[n] * (psi_full[n] - psi_full[n-1])) / psi_full[n]
    return V_eff


# ── 3D Coordinate Reconstruction ────────────────────────────

def reconstruct_3d(kappa, tau, bond_lengths, r0=None, t0=None, n0=None):
    """Reconstruct 3D Ca coordinates from (kappa, tau, bond_lengths).

    Uses stepwise Frenet frame rotation.
    """
    N = len(bond_lengths) + 1
    if r0 is None:
        r0 = np.array([0.0, 0.0, 0.0])
    if t0 is None:
        t0 = np.array([1.0, 0.0, 0.0])
    if n0 is None:
        n0 = np.array([0.0, 1.0, 0.0])

    t0 = t0 / np.linalg.norm(t0)
    n0 = n0 / np.linalg.norm(n0)
    b0 = np.cross(t0, n0)
    b0 /= np.linalg.norm(b0)
    n0 = np.cross(b0, t0)

    coords = np.zeros((N, 3))
    coords[0] = r0
    tv, nv, bv = t0.copy(), n0.copy(), b0.copy()

    for i in range(N - 1):
        coords[i + 1] = coords[i] + bond_lengths[i] * tv
        if i < len(kappa):
            ck, sk = np.cos(kappa[i]), np.sin(kappa[i])
            tn = ck * tv + sk * nv
            nn = -sk * tv + ck * nv
            tv = tn / np.linalg.norm(tn)
            nv = nn / np.linalg.norm(nn)
            bv = np.cross(tv, nv)
            bv /= np.linalg.norm(bv)
        if i < len(tau):
            ct, st_ = np.cos(tau[i]), np.sin(tau[i])
            nn = ct * nv + st_ * bv
            bn = -st_ * nv + ct * bv
            nv = nn / np.linalg.norm(nn)
            bv = bn / np.linalg.norm(bn)

    return coords


def kabsch_rmsd(P, Q):
    """RMSD after Kabsch alignment."""
    p0 = P - P.mean(0)
    q0 = Q - Q.mean(0)
    H = p0.T @ q0
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1, 1, np.sign(d)]) @ U.T
    return np.sqrt(np.mean(np.sum((p0 @ R.T - q0) ** 2, axis=1)))


def ideal_helix(N, kappa0=1.5, tau0=1.0, bl0=3.8):
    """Generate ideal helix Ca coordinates.

    Args:
        N: number of atoms
        kappa0: uniform curvature (rad), typical alpha-helix ~ 1.5
        tau0: uniform torsion (rad), typical alpha-helix ~ 1.0
        bl0: uniform bond length (A), typical Ca-Ca ~ 3.8
    """
    kappa = np.full(N - 2, kappa0)
    tau = np.full(N - 3, tau0)
    bl = np.full(N - 1, bl0)
    return reconstruct_3d(kappa, tau, bl)


def full_analysis(coords):
    """Run complete Hasimoto analysis on Ca coordinates.

    Returns dict with all geometric and Hasimoto quantities.
    """
    N = len(coords)
    kappa, tau, bl = compute_geometry(coords)
    bp, bm = compute_beta(bl)

    result = {
        'N': N, 'kappa': kappa, 'tau': tau,
        'bond_lengths': bl, 'beta_plus': bp, 'beta_minus': bm,
    }

    if len(kappa) >= 3 and len(tau) >= 2:
        psi = hasimoto_transform(kappa, tau)
        V_re, V_im, r_plus, r_minus = decompose_veff(kappa, tau, bp, bm)
        E, beta_avg = integrability_error(kappa, tau, bp, bm)
        V_eff_direct = compute_veff_direct(kappa, tau, bp, bm)
        result.update({
            'psi': psi, 'V_re': V_re, 'V_im': V_im,
            'r_plus': r_plus, 'r_minus': r_minus,
            'E': E, 'beta_avg': beta_avg, 'V_eff_direct': V_eff_direct,
        })

    return result

