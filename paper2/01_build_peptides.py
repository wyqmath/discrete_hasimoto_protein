import numpy as np
import json
from importlib import import_module
core = import_module('00_core_math')

BL_N_CA = 1.458
BL_CA_C = 1.525
BL_C_N = 1.329

ANG_C_N_CA = np.radians(121.7)
ANG_N_CA_C = np.radians(111.2)
ANG_CA_C_N = np.radians(116.2)

OMEGA = np.radians(180.0)

def nerf_place(A, B, C, bond_len, bond_ang, dihedral):
    bc = C - B
    bc_hat = bc / np.linalg.norm(bc)

    ab = B - A
    n_vec = np.cross(ab, bc)
    n_hat = n_vec / np.linalg.norm(n_vec)
    m_hat = np.cross(n_hat, bc_hat)

    d_x = -bond_len * np.cos(bond_ang)
    d_y =  bond_len * np.sin(bond_ang) * np.cos(dihedral)
    d_z = -bond_len * np.sin(bond_ang) * np.sin(dihedral)

    D = C + d_x * bc_hat + d_y * m_hat + d_z * n_hat
    return D

def build_backbone(phi_list, psi_list):
    n_res = len(phi_list)
    assert len(psi_list) == n_res

    dummy_C_prev = np.array([-BL_C_N * np.cos(np.pi - ANG_C_N_CA),
                              0.0,
                             -BL_C_N * np.sin(np.pi - ANG_C_N_CA)])
    N0 = np.array([0.0, 0.0, 0.0])
    CA0 = np.array([BL_N_CA, 0.0, 0.0])

    C0 = nerf_place(dummy_C_prev, N0, CA0, BL_CA_C, ANG_N_CA_C, phi_list[0])

    atoms_N  = [N0]
    atoms_CA = [CA0]
    atoms_C  = [C0]

    for i in range(n_res):
        if i == 0:
            if n_res > 1:
                N_next = nerf_place(atoms_N[0], atoms_CA[0], atoms_C[0],
                                    BL_C_N, ANG_CA_C_N, psi_list[0])
                CA_next = nerf_place(atoms_CA[0], atoms_C[0], N_next,
                                     BL_N_CA, ANG_C_N_CA, OMEGA)
                C_next = nerf_place(atoms_C[0], N_next, CA_next,
                                    BL_CA_C, ANG_N_CA_C, phi_list[1] if n_res > 1 else 0.0)
                atoms_N.append(N_next)
                atoms_CA.append(CA_next)
                atoms_C.append(C_next)
        else:
            if i + 1 < n_res:
                N_next = nerf_place(atoms_N[i], atoms_CA[i], atoms_C[i],
                                    BL_C_N, ANG_CA_C_N, psi_list[i])
                CA_next = nerf_place(atoms_CA[i], atoms_C[i], N_next,
                                     BL_N_CA, ANG_C_N_CA, OMEGA)
                C_next = nerf_place(atoms_C[i], N_next, CA_next,
                                    BL_CA_C, ANG_N_CA_C, phi_list[i+1])
                atoms_N.append(N_next)
                atoms_CA.append(CA_next)
                atoms_C.append(C_next)

    backbone = {
        'N':  np.array(atoms_N),
        'CA': np.array(atoms_CA),
        'C':  np.array(atoms_C),
    }
    
    all_atoms = np.zeros((3 * n_res, 3))
    for i in range(n_res):
        all_atoms[3*i]   = atoms_N[i]
        all_atoms[3*i+1] = atoms_CA[i]
        all_atoms[3*i+2] = atoms_C[i]

    return backbone, all_atoms

def get_ca_coords(phi_list, psi_list):
    bb, _ = build_backbone(phi_list, psi_list)
    return bb['CA']

def calc_dihedral(p1, p2, p3, p4):
    b1 = p2 - p1
    b2 = p3 - p2
    b3 = p4 - p3
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    n1_norm = np.linalg.norm(n1)
    n2_norm = np.linalg.norm(n2)
    if n1_norm < 1e-10 or n2_norm < 1e-10:
        return 0.0
    n1 = n1 / n1_norm
    n2 = n2 / n2_norm
    m1 = np.cross(n1, b2 / np.linalg.norm(b2))
    x = np.dot(n1, n2)
    y = np.dot(m1, n2)
    return np.arctan2(y, x)

CONFORMATIONS = {
    'alphaR':  (-57.0, -47.0),
    'alphaL':  ( 57.0,  47.0),
    'beta':    (-119.0, 113.0),
    'PII':     (-75.0, 145.0),
    'C7eq':    (-82.0,  77.0),
    'C7ax':    ( 75.0, -64.0),
    '310':     (-49.0, -26.0),
    'pi':      (-57.0, -70.0),
}

def build_uniform_peptide(conf_name, n_res):
    phi_deg, psi_deg = CONFORMATIONS[conf_name]
    phi = np.radians(phi_deg)
    psi = np.radians(psi_deg)
    return get_ca_coords([phi]*n_res, [psi]*n_res)

def build_transition_path(conf_start, conf_end, n_res, n_steps=50):
    phi_s, psi_s = np.radians(CONFORMATIONS[conf_start])
    phi_e, psi_e = np.radians(CONFORMATIONS[conf_end])
    results = []
    for k in range(n_steps + 1):
        frac = k / n_steps
        phi_k = phi_s + frac * (phi_e - phi_s)
        psi_k = psi_s + frac * (psi_e - psi_s)
        ca = get_ca_coords([phi_k]*n_res, [psi_k]*n_res)
        results.append((ca, frac))
    return results

def ramachandran_grid_scan(n_res, grid_step=10):
    results = []
    for phi_deg in range(-180, 180, grid_step):
        for psi_deg in range(-180, 180, grid_step):
            phi = np.radians(phi_deg)
            psi = np.radians(psi_deg)
            try:
                ca = get_ca_coords([phi]*n_res, [psi]*n_res)
                ha = core.full_analysis(ca)
                results.append({
                    'phi_deg': phi_deg,
                    'psi_deg': psi_deg,
                    'ca_coords': ca,
                    'hasimoto': ha,
                })
            except Exception:
                results.append({
                    'phi_deg': phi_deg,
                    'psi_deg': psi_deg,
                    'ca_coords': None,
                    'hasimoto': None,
                })
    return results

if __name__ == '__main__':
    print("=" * 60)
    print("01_build_peptides.py — Peptide Model Construction Validation")
    print("=" * 60)

    print("\n[Test 1] NeRF Self-consistency Validation (5-res αR)")
    phi_in = np.radians(-57.0)
    psi_in = np.radians(-47.0)
    n_res = 5
    bb, all_atoms = build_backbone([phi_in]*n_res, [psi_in]*n_res)

    phi_recovered = []
    for i in range(1, n_res):
        d = calc_dihedral(bb['C'][i-1], bb['N'][i], bb['CA'][i], bb['C'][i])
        phi_recovered.append(np.degrees(d))
    
    psi_recovered = []
    for i in range(n_res - 1):
        d = calc_dihedral(bb['N'][i], bb['CA'][i], bb['C'][i], bb['N'][i+1])
        psi_recovered.append(np.degrees(d))
    
    omega_recovered = []
    for i in range(n_res - 1):
        d = calc_dihedral(bb['CA'][i], bb['C'][i], bb['N'][i+1], bb['CA'][i+1])
        omega_recovered.append(np.degrees(d))

    print(f"  Input phi = {np.degrees(phi_in):.1f}°, psi = {np.degrees(psi_in):.1f}°")
    print(f"  Recovered phi (res 1-{n_res-1}): {[f'{x:.4f}' for x in phi_recovered]}")
    print(f"  Recovered psi (res 0-{n_res-2}): {[f'{x:.4f}' for x in psi_recovered]}")
    print(f"  Recovered omega (res 0-{n_res-2}): {[f'{x:.4f}' for x in omega_recovered]}")

    phi_err = max(abs(p - (-57.0)) for p in phi_recovered)
    psi_err = max(abs(p - (-47.0)) for p in psi_recovered)
    omega_err = max(abs(abs(o) - 180.0) for o in omega_recovered)
    print(f"  Max phi error: {phi_err:.2e}°")
    print(f"  Max psi error: {psi_err:.2e}°")
    print(f"  Max omega error: {omega_err:.2e}°")
    assert phi_err < 0.01
    assert psi_err < 0.01
    assert omega_err < 0.01
    print("  ✓ NeRF self-consistency passed")

    print("\n[Test 2] Cα-Cα virtual bond length validation")
    ca = bb['CA']
    ca_bl = np.linalg.norm(np.diff(ca, axis=0), axis=1)
    print(f"  Cα-Cα bond lengths: {ca_bl}")
    print(f"  Mean: {np.mean(ca_bl):.4f} Å, Std Dev: {np.std(ca_bl):.6f} Å")
    assert np.std(ca_bl) < 1e-10
    print("  ✓ Cα-Cα bond lengths consistent in uniform conformation")

    print("\n[Test 3] Cα-Cα bond lengths for various conformations")
    for name, (phi_d, psi_d) in CONFORMATIONS.items():
        ca_test = build_uniform_peptide(name, 5)
        bl_test = np.linalg.norm(np.diff(ca_test, axis=0), axis=1)
        print(f"  {name:8s}: phi={phi_d:7.1f}°, psi={psi_d:7.1f}° → Cα-Cα = {bl_test[0]:.4f} Å")

    print("\n[Test 4] Hasimoto analysis of uniform alphaR helix (7 Cα)")
    ca7 = build_uniform_peptide('alphaR', 7)
    ha = core.full_analysis(ca7)
    print(f"  N = {ha['N']}")
    print(f"  kappa = {ha['kappa']}")
    print(f"  tau = {ha['tau']}")
    print(f"  Cα-Cα = {ha['bond_lengths']}")
    if 'E' in ha and len(ha['E']) > 0:
        print(f"  E[n] = {ha['E']}")
        print(f"  E_max = {np.max(ha['E']):.2e}")
    if 'V_re' in ha and len(ha['V_re']) > 0:
        print(f"  V_re = {ha['V_re']}")
        print(f"  V_im = {ha['V_im']}")

    print("\n[Test 5] kappa behavior on alphaR to beta transition path (7 Cα, 50 steps)")
    path = build_transition_path('alphaR', 'beta', 7, n_steps=50)
    kappa_min_list = []
    for ca_p, frac in path:
        ha_p = core.full_analysis(ca_p)
        kappa_min_list.append(np.min(ha_p['kappa']))

    k_min_global = min(kappa_min_list)
    k_min_idx = kappa_min_list.index(k_min_global)
    frac_at_min = path[k_min_idx][1]
    print(f"  Global minimum of kappa_min: {k_min_global:.6f} rad")
    print(f"  Occurs at transition fraction: {frac_at_min:.2f}")
    print(f"  Corresponding phi = {-57.0 + frac_at_min*(-119.0 - (-57.0)):.1f}°, "
          f"psi = {-47.0 + frac_at_min*(113.0 - (-47.0)):.1f}°")
    if k_min_global < 0.1:
        print(f"  Warning: kappa close to 0 - coordinate singularity region!")
    else:
        print(f"  kappa_min > 0.1, singularity not significant on this path")

    print("\n" + "=" * 60)
    print("All validations complete")
    print("=" * 60)