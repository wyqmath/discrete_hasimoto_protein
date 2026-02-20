import numpy as np

def parse_pdb(path, chain=None):
    coords, resnames = [], []
    for ln in open(path):
        if ln.startswith('ATOM') and ln[12:16].strip() == 'CA':
            if chain and ln[21] != chain:
                continue
            coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
            resnames.append(ln[17:20].strip())
    return np.array(coords), resnames

def compute_geometry(coords):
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
    beta_plus = 1.0 / bond_lengths[1:]
    beta_minus = 1.0 / bond_lengths[:-1]
    return beta_plus, beta_minus

def hasimoto_transform(kappa, tau):
    L = min(len(kappa) - 1, len(tau))
    kappa_inner = kappa[1:L+1]
    phase = np.cumsum(tau[:L])
    psi = kappa_inner * np.exp(1j * phase)
    return psi

def decompose_veff(kappa, tau, beta_plus, beta_minus):
    L = min(len(kappa) - 2, len(tau) - 1)
    if L <= 0:
        return np.array([]), np.array([]), np.array([]), np.array([])

    idx = np.arange(1, L + 1)
    r_plus = kappa[idx + 1] / np.where(kappa[idx] < 1e-15, 1e-15, kappa[idx])
    r_minus = kappa[idx - 1] / np.where(kappa[idx] < 1e-15, 1e-15, kappa[idx])

    bp = beta_plus[idx]
    bm = beta_minus[idx]
    tau_forward = tau[idx]
    tau_current = tau[idx - 1]

    V_re = bp * r_plus * np.cos(tau_forward) + bm * r_minus * np.cos(tau_current) - (bp + bm)
    V_im = bp * r_plus * np.sin(tau_forward) - bm * r_minus * np.sin(tau_current)

    return V_re, V_im, r_plus, r_minus

def integrability_error(kappa, tau, beta_plus, beta_minus):
    V_re, V_im, r_plus, r_minus = decompose_veff(kappa, tau, beta_plus, beta_minus)
    if len(V_re) == 0:
        return np.array([]), 0.0

    beta_avg = 0.5 * (np.mean(beta_plus) + np.mean(beta_minus))
    L = len(V_re)
    tau_n = tau[:L]

    E = np.abs(np.cos(tau_n) - (1.0 + V_re / (2.0 * beta_avg)))
    return E, beta_avg

def compute_veff_direct(kappa, tau, beta_plus, beta_minus):
    L_k = len(kappa)
    L_t = len(tau)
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

def reconstruct_3d(kappa, tau, bond_lengths, r0=None, t0=None, n0=None):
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
    p0 = P - P.mean(0)
    q0 = Q - Q.mean(0)
    H = p0.T @ q0
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1, 1, np.sign(d)]) @ U.T
    return np.sqrt(np.mean(np.sum((p0 @ R.T - q0) ** 2, axis=1)))

def ideal_helix(N, kappa0=1.5, tau0=1.0, bl0=3.8):
    kappa = np.full(N - 2, kappa0)
    tau = np.full(N - 3, tau0)
    bl = np.full(N - 1, bl0)
    coords = reconstruct_3d(kappa, tau, bl)
    return coords

def full_analysis(coords):
    N = len(coords)
    kappa, tau, bl = compute_geometry(coords)
    bp, bm = compute_beta(bl)

    result = {
        'N': N,
        'kappa': kappa,
        'tau': tau,
        'bond_lengths': bl,
        'beta_plus': bp,
        'beta_minus': bm,
    }

    if len(kappa) >= 3 and len(tau) >= 2:
        psi = hasimoto_transform(kappa, tau)
        V_re, V_im, r_plus, r_minus = decompose_veff(kappa, tau, bp, bm)
        E, beta_avg = integrability_error(kappa, tau, bp, bm)
        V_eff_direct = compute_veff_direct(kappa, tau, bp, bm)

        result.update({
            'psi': psi,
            'V_re': V_re,
            'V_im': V_im,
            'r_plus': r_plus,
            'r_minus': r_minus,
            'E': E,
            'beta_avg': beta_avg,
            'V_eff_direct': V_eff_direct,
        })

    return result