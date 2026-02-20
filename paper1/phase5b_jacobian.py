import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from phase2_forward import (parse_pdb, compute_geometry, reconstruct_3d,
                             kabsch_rmsd, KD, BETA)

ct, rn = parse_pdb("1MBN.pdb", "A")
N = len(rn); kt, tt, bl = compute_geometry(ct)
L = N - 3
dr0 = ct[1]-ct[0]; t0v = dr0/np.linalg.norm(dr0)
dr1 = ct[2]-ct[1]; t1v = dr1/np.linalg.norm(dr1)
n0v = t1v - np.dot(t1v, t0v)*t0v; n0v /= np.linalg.norm(n0v)

helices = [
    ('A', 3, 18), ('B', 20, 35), ('C', 36, 42), ('D', 51, 57),
    ('E', 58, 77), ('F', 83, 97), ('G', 100, 118), ('H', 124, 149)
]
loops = [
    ('AB', 18, 20), ('BC', 35, 36), ('CD', 42, 51), ('DE', 57, 58),
    ('EF', 77, 83), ('FG', 97, 100), ('GH', 118, 124)
]

print("=" * 60)
print("1. HELIX-HELIX CONTACT MAP")
print("=" * 60)

def helix_centroid(coords, s, e):
    return np.mean(coords[s:e], axis=0)

def helix_min_dist(coords, s1, e1, s2, e2):
    c1 = coords[s1:e1]; c2 = coords[s2:e2]
    d = np.sqrt(np.sum((c1[:, None, :] - c2[None, :, :])**2, axis=2))
    return np.min(d)

contacts = []
for i in range(len(helices)):
    for j in range(i+1, len(helices)):
        ni, si, ei = helices[i]; nj, sj, ej = helices[j]
        dc = np.linalg.norm(helix_centroid(ct, si, ei) - helix_centroid(ct, sj, ej))
        dm = helix_min_dist(ct, si, ei, sj, ej)
        is_contact = dm < 12.0
        contacts.append((ni, nj, dc, dm, is_contact))
        marker = " <-- CONTACT" if is_contact else ""
        print(f"  {ni}-{nj}: centroid_d={dc:.1f}A min_d={dm:.1f}A{marker}")

n_contacts = sum(1 for c in contacts if c[4])
print(f"\nTotal contacts (min_d < 12A): {n_contacts}/ {len(contacts)}")

print("\n" + "=" * 60)
print("2. LOOP TAU DEGREES OF FREEDOM")
print("=" * 60)

loop_tau_indices = []
for name, s, e in loops:
    ts = max(0, s-2); te = min(e-2, len(tt))
    indices = list(range(ts, te))
    loop_tau_indices.extend(indices)
    print(f"  Loop {name}[{s}-{e}]: tau indices {indices} (n={len(indices)})")

n_dof = len(loop_tau_indices)
print(f"\nTotal loop tau DOF: {n_dof}")
print(f"Contact constraints: {n_contacts}")
print(f"Ratio: {n_contacts}/{n_dof}= {n_contacts/max(n_dof,1):.2f}")

print("\n" + "=" * 60)
print("3. JACOBIAN ANALYSIS")
print("=" * 60)

contact_pairs = [(i, j) for i in range(len(helices))
                 for j in range(i+1, len(helices))
                 if contacts[sum(1 for ii in range(i) for jj in range(ii+1, len(helices))) +
                             (j - i - 1)][4]]

contact_list = []
for c in contacts:
    if c[4]:
        ni, nj = c[0], c[1]
        hi = next(h for h in helices if h[0] == ni)
        hj = next(h for h in helices if h[0] == nj)
        contact_list.append((hi, hj, c[3]))

def compute_contact_distances(tau_full):
    c = reconstruct_3d(kt[:L], tau_full[:L-1], bl, ct[0], t0v, n0v)
    dists = []
    for hi, hj, _ in contact_list:
        dm = helix_min_dist(c, hi[1], hi[2], hj[1], hj[2])
        dists.append(dm)
    return np.array(dists)

d0 = compute_contact_distances(tt)
eps = 1e-5
J = np.zeros((len(contact_list), n_dof))
for k, idx in enumerate(loop_tau_indices):
    tau_p = tt.copy(); tau_p[idx] += eps
    dp = compute_contact_distances(tau_p)
    J[:, k] = (dp - d0) / eps

U, S, Vt = np.linalg.svd(J, full_matrices=False)
print(f"\nJacobian shape: {J.shape} (constraints x DOF)")
print(f"Singular values: {S}")
print(f"Rank (tol=1e-3): {np.sum(S > 1e-3)}")
print(f"Condition number: {S[0]/S[-1] if S[-1] > 1e-10 else 'INF':.1f}")

print("\n=== Per-loop-tau sensitivity ===")
for k, idx in enumerate(loop_tau_indices):
    loop_name = "?"
    for name, s, e in loops:
        ts = max(0, s-2); te = min(e-2, len(tt))
        if ts <= idx < te:
            loop_name = name; break
    col_norm = np.linalg.norm(J[:, k])
    print(f"  tau[{idx:3d}] (loop {loop_name}): sensitivity = {col_norm:.3f}")

print("\n=== Per-contact constraint strength ===")
for m, (hi, hj, d_true) in enumerate(contact_list):
    row_norm = np.linalg.norm(J[m, :])
    print(f"  {hi[0]}-{hj[0]}: d={d_true:.1f}A constraint_strength={row_norm:.3f}")