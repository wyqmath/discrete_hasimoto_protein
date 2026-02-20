import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from phase2_forward import (parse_pdb, compute_geometry, reconstruct_3d,
                             kabsch_rmsd, KD, BETA)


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


def scf_iterate(rn, bl, r0, t0, n0, ct=None,
                dt=0.005, ns=500, mu=1.0, lh=1.0, pe=50,
                k_init=1.0):
    N = len(rn); L = N - 3
    ba = np.array([BETA.get(r, 1.0) for r in rn])
    hy = np.array([KD.get(r, 0.0) for r in rn])
    bi = ba[1:N-1][:L]
    psi = psi_from_kt(np.full(L, k_init), np.zeros(L))
    if pe < 9999:
        print(f"  SCF: N={N} L={L} dt={dt} mu={mu} lam={lh}")
    hist = []
    for step in range(ns):
        k, t = kt_from_psi(psi)
        k = np.clip(k, 0.01, 3.0)
        psi = psi_from_kt(k, t)
        c = reconstruct_3d(k, t, bl, r0, t0, n0)
        V = lh * compute_V_nl(c, hy, k, L) + mu + bi * 0.1
        bp_arr = 0.5*(bi[np.minimum(np.arange(L), L-1)] +
                       bi[np.minimum(np.arange(L)+1, L-1)])
        bm_arr = 0.5*(bi[np.maximum(np.arange(L)-1, 0)] +
                       bi[np.minimum(np.arange(L), L-1)])
        lap = np.zeros(L, dtype=complex)
        lap[1:-1] = (bp_arr[1:-1]*(psi[2:]-psi[1:-1]) -
                      bm_arr[1:-1]*(psi[1:-1]-psi[:-2]))
        H_psi = -lap + V * psi
        psi_new = psi - 1j * dt * H_psi
        k_new = np.clip(np.abs(psi_new), 0.01, 3.0)
        psi = k_new * np.exp(1j * np.angle(psi_new))
        if step % pe == 0 or step == ns - 1:
            kc, tc = kt_from_psi(psi)
            cc = reconstruct_3d(kc, tc, bl, r0, t0, n0)
            rg = np.sqrt(np.mean(np.sum((cc - cc.mean(0))**2, 1)))
            msg = f"    step={step:4d} Rg={rg:.1f}A mean_k={np.mean(kc):.3f}"
            if ct is not None:
                rm = kabsch_rmsd(cc, ct)
                msg += f" RMSD={rm:.1f}A"
                hist.append((step, rm, rg))
            else:
                hist.append((step, None, rg))
            print(msg)
    kf, tf = kt_from_psi(psi)
    return psi, reconstruct_3d(kf, tf, bl, r0, t0, n0), hist


def main():
    print("="*70)
    print("  Phase 4: Split-Step SCF Iteration")
    print("="*70)
    ct, rn = parse_pdb("1UBQ.pdb", "A")
    N = len(rn); kt, tt, bl = compute_geometry(ct)
    dr0 = ct[1]-ct[0]; t0 = dr0/np.linalg.norm(dr0)
    dr1 = ct[2]-ct[1]; t1 = dr1/np.linalg.norm(dr1)
    n0 = t1 - np.dot(t1,t0)*t0; n0 /= np.linalg.norm(n0)
    rg_t = np.sqrt(np.mean(np.sum((ct - ct.mean(0))**2, 1)))
    print(f"\n  Ubiquitin: N={N} Rg={rg_t:.1f}A mean_k={np.mean(kt):.3f}")
    print("\n  --- Parameter scan (500 steps) ---")
    best = (999, None)
    for dt_v in [0.001, 0.005, 0.01]:
        for lam in [0.5, 1.0, 2.0, 5.0]:
            for mu_v in [0.5, 1.0, 2.0]:
                for ki in [0.5, 1.0, 1.2]:
                    try:
                        _, cf, _ = scf_iterate(rn, bl, ct[0], t0, n0,
                            ct, dt=dt_v, ns=500, mu=mu_v, lh=lam,
                            pe=9999, k_init=ki)
                        rm = kabsch_rmsd(cf, ct)
                        rg = np.sqrt(np.mean(np.sum((cf-cf.mean(0))**2,1)))
                        if rm < best[0]:
                            best = (rm, (dt_v, lam, mu_v, ki))
                        print(f"    dt={dt_v:.3f} lam={lam:.1f} mu={mu_v:.1f}"
                              f" ki={ki} -> RMSD={rm:.1f}A Rg={rg:.1f}A")
                    except Exception as e:
                        print(f"    FAIL: {e}")
    print(f"\n  Best: {best[1]} -> RMSD={best[0]:.1f}A")
    if best[1] is None:
        return
    print("\n  --- Best params, 2000 steps ---")
    dt_v, lam, mu_v, ki = best[1]
    pf, cf, h = scf_iterate(rn, bl, ct[0], t0, n0, ct,
                             dt=dt_v, ns=2000, mu=mu_v, lh=lam,
                             pe=200, k_init=ki)
    kf, tf = kt_from_psi(pf)
    L = N - 3
    print(f"\n  Final RMSD={kabsch_rmsd(cf, ct):.1f}A")
    print(f"  k_corr={np.corrcoef(kf[:L], kt[:L])[0,1]:.4f}")
    print(f"  t_corr={np.corrcoef(tf[:L-1], tt[:L-1])[0,1]:.4f}")

if __name__ == "__main__":
    main()