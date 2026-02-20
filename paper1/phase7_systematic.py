import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from phase2_forward import parse_pdb, compute_geometry, reconstruct_3d, kabsch_rmsd, KD, BETA
from scipy.stats import spearmanr, pearsonr
from scipy.ndimage import gaussian_filter1d

def invert_veff(kappa, tau, resnames, sigma=1.0):
    L = min(len(kappa), len(tau))
    ks = gaussian_filter1d(kappa[:L], sigma=sigma)
    ts = gaussian_filter1d(tau[:L], sigma=sigma)
    N = len(resnames)
    beta = np.array([BETA.get(r, 1.0) for r in resnames])[1:N-1][:L]
    psi = ks * np.exp(1j * np.cumsum(ts))
    Vre = np.full(L, np.nan)
    Vim = np.full(L, np.nan)
    for n in range(1, L-1):
        if abs(psi[n]) < 1e-8: continue
        bp = .5*(beta[min(n,len(beta)-1)] + beta[min(n+1,len(beta)-1)])
        bm = .5*(beta[max(n-1,0)] + beta[min(n,len(beta)-1)])
        V = (bp*(psi[n+1]-psi[n]) - bm*(psi[n]-psi[n-1])) / psi[n]
        Vre[n] = np.real(V)
        Vim[n] = np.imag(V)
    return Vre, Vim, 1

def assign_ss_simple(kappa, tau):
    L = min(len(kappa), len(tau))
    ss = []
    for i in range(L):
        kd = np.degrees(kappa[i])
        td = np.degrees(tau[i])
        if 60 < kd < 110 and 20 < td < 80:
            ss.append('H')
        elif 60 < kd < 150 and (100 < td < 180 or -180 < td < -100):
            ss.append('E')
        else:
            ss.append('C')
    return ss

PROTEINS = [
    ('1YRF.pdb', 'A', 'HP35'),
    ('1UBQ.pdb', 'A', 'Ubiquitin'),
    ('1MBN.pdb', 'A', 'Myoglobin'),
    ('3LYZ.pdb', 'A', 'Lysozyme'),
    ('2LZM.pdb', 'A', 'T4Lysozyme'),
    ('1HHO.pdb', 'A', 'HemoglobinA'),
    ('1L2Y.pdb', 'A', 'TrpCage'),
    ('1TIM.pdb', 'A', 'TIMbarrel'),
    ('1CSE.pdb', 'E', 'Subtilisin'),
]

print('='*80)
print('PART 1: corr(V_re, hydrophobicity) systematic')
print('='*80)

all_results = []
for pdb, chain, name in PROTEINS:
    try:
        ct, rn = parse_pdb(pdb, chain)
        N = len(rn)
        kt, tt, bl = compute_geometry(ct)
        L = min(len(kt), len(tt))
        Vre, Vim, off = invert_veff(kt, tt, rn)
        hydro = np.array([KD.get(r, 0) for r in rn])

        mask = ~np.isnan(Vre)
        h_aligned = hydro[off+1:off+1+L][mask]
        vre_masked = Vre[mask]
        if len(vre_masked) < 5:
            print(f'{name:15s}: too few valid points'); continue

        rho_raw, p_raw = spearmanr(vre_masked, h_aligned)
        r_pear, p_pear = pearsonr(vre_masked, h_aligned)

        w = 7
        kern = np.ones(w)/w
        vre_s = np.convolve(np.nan_to_num(Vre), kern, 'valid')
        h_s = np.convolve(hydro[off+1:off+1+L], kern, 'valid')
        Lw = min(len(vre_s), len(h_s))
        rho_w, p_w = spearmanr(vre_s[:Lw], h_s[:Lw])

        vim_masked = Vim[mask]
        rho_vim, p_vim = spearmanr(vim_masked, h_aligned)

        ratio = np.mean(np.abs(Vim[mask])) / np.mean(np.abs(Vre[mask]))

        ss = assign_ss_simple(kt, tt)
        for ss_type in ['H', 'E', 'C']:
            idx = [i for i in range(L) if ss[i]==ss_type and mask[i]]
            if len(idx) >= 5:
                rho_ss, p_ss = spearmanr(Vre[idx], hydro[off+1+np.array(idx)])
            else:
                rho_ss, p_ss = np.nan, np.nan
            all_results.append({
                'name': name, 'N': N, 'ss': ss_type, 'n_ss': len(idx),
                'rho_ss': rho_ss, 'p_ss': p_ss
            })

        sig = '***' if p_w < 0.001 else '**' if p_w < 0.01 else '*' if p_w < 0.05 else 'ns'
        print(f'{name:15s}N={N:4d}| rho_raw={rho_raw:+.3f}(p={p_raw:.1e}) '
              f'rho_w7={rho_w:+.3f}(p={p_w:.1e}){sig:4s}| '
              f'rho_vim={rho_vim:+.3f}|V_im|/|V_re|={ratio:.2f}')
    except Exception as e:
        print(f'{name:15s}: ERROR {e}')

print('\n--- SS breakdown ---')
for ss_type in ['H', 'E', 'C']:
    vals = [(r['name'], r['rho_ss'], r['p_ss'], r['n_ss'])
            for r in all_results if r['ss']==ss_type and not np.isnan(r['rho_ss'])]
    if vals:
        rhos = [v[1] for v in vals]
        print(f'  {ss_type}: mean_rho={np.mean(rhos):+.3f}'
              f'std={np.std(rhos):.3f} n_proteins={len(vals)}')
        for nm, rh, p, n in vals:
            sig = '*' if p < 0.05 else ''
            print(f'    {nm:15s}rho={rh:+.3f}(n={n:3d}) {sig}')

print('\n' + '='*80)
print('PART 2: Dispersion relation accuracy by SS type')
print('='*80)

for pdb, chain, name in PROTEINS:
    try:
        ct, rn = parse_pdb(pdb, chain)
        kt, tt, bl = compute_geometry(ct)
        L = min(len(kt), len(tt))
        Vre, Vim, off = invert_veff(kt, tt, rn)
        beta_arr = np.array([BETA.get(r, 1.0) for r in rn])
        ss = assign_ss_simple(kt, tt)

        tau_pred = np.full(L, np.nan)
        for i in range(L):
            if np.isnan(Vre[i]): continue
            b = beta_arr[i+1] if i+1 < len(beta_arr) else 1.0
            arg = 1.0 + Vre[i]/(2*b)
            if -1 <= arg <= 1:
                tau_pred[i] = np.arccos(arg)

        for ss_type in ['H', 'E', 'C', 'ALL']:
            if ss_type == 'ALL':
                idx = [i for i in range(L) if not np.isnan(tau_pred[i])]
            else:
                idx = [i for i in range(L) if ss[i]==ss_type and not np.isnan(tau_pred[i])]
            if len(idx) < 3: continue
            tp = np.abs(tau_pred[np.array(idx)])
            tt_abs = np.abs(tt[np.array(idx)])
            rmse = np.degrees(np.sqrt(np.mean((tp - tt_abs)**2)))
            corr, _ = pearsonr(tp, tt_abs)
            print(f'  {name:15s}{ss_type:4s}(n={len(idx):3d}): '
                  f'RMSE={rmse:5.1f}deg corr={corr:+.3f}')
    except Exception as e:
        print(f'  {name:15s}: ERROR {e}')

print('\n' + '='*80)
print('PART 3: Jacobian rank analysis on all-alpha proteins')
print('='*80)

def find_helices(kappa, tau, min_len=4):
    L = min(len(kappa), len(tau))
    in_h = [(60 < np.degrees(kappa[i]) < 110 and 20 < np.degrees(tau[i]) < 80)
            for i in range(L)]
    segs = []; start = None
    for i in range(L):
        if in_h[i] and start is None: start = i
        elif not in_h[i] and start is not None:
            if i - start >= min_len: segs.append((start, i))
            start = None
    if start is not None and L - start >= min_len:
        segs.append((start, L))
    return segs

def compute_obs_helix(coords, helices):
    obs = []; nh = len(helices)
    if nh < 2: return np.array([])
    cen = [np.mean(coords[s:e], 0) for s,e in helices]
    for i in range(nh):
        for j in range(i+1,nh): obs.append(np.linalg.norm(cen[i]-cen[j]))
    obs.append(np.sqrt(np.mean(np.sum((coords-coords.mean(0))**2,1))))
    for i in range(nh):
        for j in range(i+1,nh):
            c1 = coords[helices[i][0]:helices[i][1]]
            c2 = coords[helices[j][0]:helices[j][1]]
            if len(c1)>0 and len(c2)>0:
                obs.append(np.min(np.sqrt(np.sum((c1[:,None]-c2[None])**2,2))))
    axes = []
    for s,e in helices:
        sg = coords[s:e]; a = sg[-1]-sg[0] if len(sg)>=2 else np.array([1,0,0])
        n = np.linalg.norm(a); axes.append(a/n if n>1e-8 else a)
    for i in range(nh):
        for j in range(i+1,nh): obs.append(np.dot(axes[i],axes[j]))
    return np.array(obs)

ALPHA_PROTEINS = [
    ('1YRF.pdb', 'A', 'HP35'),
    ('1MBN.pdb', 'A', 'Myoglobin'),
    ('1HHO.pdb', 'A', 'HemoglobinA'),
    ('1L2Y.pdb', 'A', 'TrpCage'),
    ('2LZM.pdb', 'A', 'T4Lysozyme'),
    ('3LYZ.pdb', 'A', 'Lysozyme'),
]

for pdb, chain, name in ALPHA_PROTEINS:
    try:
        ct, rn = parse_pdb(pdb, chain)
        N = len(rn)
        kt, tt, bl = compute_geometry(ct)
        L = min(len(kt), len(tt))

        helices = find_helices(kt, tt)
        if len(helices) < 2:
            print(f'{name:15s}: only {len(helices)} helices, skip'); continue

        is_h = np.zeros(L, dtype=bool)
        for s,e in helices:
            for i in range(s, min(e, L)): is_h[i] = True
        loop_idx = np.where(~is_h)[0]
        nd = len(loop_idx)

        kappa = kt.copy()
        tau_base = np.zeros(L)
        for i in range(L):
            if is_h[i]: tau_base[i] = np.radians(49.5)

        r0 = ct[0]; t0 = (ct[1]-ct[0])/np.linalg.norm(ct[1]-ct[0])
        n0 = np.array([0,1,0.])

        def obs_fn(x):
            t = tau_base.copy()
            for ii, idx in enumerate(loop_idx): t[idx] = x[ii]
            coords = reconstruct_3d(kappa[:L], t[:L-1], bl, r0, t0, n0)
            return compute_obs_helix(coords, helices)

        x0 = np.array([tt[idx] for idx in loop_idx])
        obs0 = obs_fn(x0)
        no = len(obs0)
        if no == 0:
            print(f'{name:15s}: no observables'); continue

        eps = 1e-5
        J = np.zeros((no, nd))
        for k in range(nd):
            xp = x0.copy(); xp[k] += eps
            J[:,k] = (obs_fn(xp) - obs0) / eps

        sv = np.linalg.svd(J, compute_uv=False)
        rank = np.sum(sv > sv[0]*1e-6)
        null = nd - rank
        cond = sv[0]/sv[rank-1] if rank > 0 else np.inf

        loop_segs = []
        start = None
        for i in range(L):
            if not is_h[i] and start is None: start = i
            elif is_h[i] and start is not None:
                loop_segs.append(i - start); start = None
        if start is not None: loop_segs.append(L - start)

        max_loop = max(loop_segs) if loop_segs else 0

        print(f'{name:15s}N={N:4d}| helices={len(helices)}'
              f'loop_DOF={nd:3d} obs={no:3d}| '
              f'rank={rank}/{nd} null={null} cond={cond:8.0f}| '
              f'max_loop={max_loop}')
    except Exception as e:
        print(f'{name:15s}: ERROR {e}')

print('\n' + '='*80)
print('DONE')
print('='*80)