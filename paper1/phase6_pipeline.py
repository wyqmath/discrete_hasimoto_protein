import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from phase2_forward import (parse_pdb, compute_geometry, reconstruct_3d,
                             kabsch_rmsd, KD, BETA)

def compute_obs(c, helices):
    obs = []; nh = len(helices)
    cen = [np.mean(c[h[1]:min(h[2],len(c))], 0) for h in helices]
    for i in range(nh):
        for j in range(i+1,nh):
            obs.append(np.linalg.norm(cen[i]-cen[j]))
    obs.append(np.sqrt(np.mean(np.sum((c-c.mean(0))**2,1))))
    for k in range(nh-1):
        obs.append(np.linalg.norm(c[min(helices[k][2]-1,len(c)-1)]-c[min(helices[k+1][1],len(c)-1)]))
    for i in range(nh):
        for j in range(i+1,nh):
            c1 = c[helices[i][1]:min(helices[i][2],len(c))]
            c2 = c[helices[j][1]:min(helices[j][2],len(c))]
            if len(c1)>0 and len(c2)>0:
                obs.append(np.min(np.sqrt(np.sum((c1[:,None]-c2[None])**2,2))))
    axes = []
    for h in helices:
        sg = c[h[1]:min(h[2],len(c))]
        a = sg[-1]-sg[0] if len(sg)>=2 else np.array([1,0,0])
        n = np.linalg.norm(a)
        axes.append(a/n if n>1e-8 else a)
    for i in range(nh):
        for j in range(i+1,nh):
            obs.append(np.dot(axes[i],axes[j]))
    return np.array(obs)

def gauss_newton(obs_fn, obs_tgt, nd, n_seeds=50, n_iter=150):
    eps = 1e-5; no = len(obs_tgt)
    best_c, best_x = 1e9, np.zeros(nd)
    for seed in range(n_seeds):
        rng = np.random.RandomState(seed)
        x = rng.uniform(-np.pi, np.pi, nd)
        for it in range(n_iter):
            oc = obs_fn(x); res = oc - obs_tgt; cost = np.sum(res**2)
            J = np.zeros((no, nd))
            for k in range(nd):
                xp = x.copy(); xp[k] += eps
                J[:,k] = (obs_fn(xp) - oc) / eps
            d = -np.linalg.lstsq(J, res, rcond=None)[0]
            a = 1.0
            for _ in range(20):
                if np.sum((obs_fn(x+a*d)-obs_tgt)**2) < cost: break
                a *= 0.5
            else: break
            x = x + a*d
        cost = np.sum((obs_fn(x)-obs_tgt)**2)
        if cost < best_c:
            best_c = cost; best_x = x.copy()
    return best_x