"""Single-step identification: which seed and iteration count reproduce individual released commands?"""
import sys
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/datagen")
import numpy as np, mujoco
from fit_ik import load_cases, grasp_R, slerp, smooth, SEG, STARTS, REL_Z
np.set_printoptions(precision=5, suppress=True, linewidth=220)
cases, ik = load_cases([0, 9, 5], per_task=4)
HOME = np.array([0, 1.57, -1.3485, 0, 0, 0])
def target(c, t):
    bpos, byaw, kind, dxy = c["picks"][0]; R1 = grasp_R(byaw)
    tg = {0: np.r_[bpos[:2], 0.15], 1: bpos, 3: np.r_[bpos[:2], 0.15], 4: np.r_[dxy, 0.15], 5: np.r_[dxy, REL_Z[kind]], 7: np.r_[dxy, 0.15]}
    si = int(np.searchsorted(STARTS, t, side="right") - 1); t0, N = STARTS[si], SEG[si]
    p0, R0 = ik.fk(c["S"][t0, :6]); f = smooth((t - t0 + 1) / N)
    return p0 + f * (tg[si] - p0), slerp(R0, R1, f), t0
TS = [40, 41, 45, 55, 77, 78, 85, 102, 103, 110, 137, 138, 145]
res = {}
for c in cases:
    for t in TS:
        pt, Rt, t0 = target(c, t); rel = c["A"][t, :6]
        seeds = dict(home=HOME, prev_cmd=c["A"][t - 1, :6], state_t=c["S"][t, :6], seg_state=c["S"][t0, :6])
        for sn, q0 in seeds.items():
            for lam in (1e-6, 1e-4, 1e-3, 1e-2, 1e-1):
                q = q0.copy()
                for K in range(1, 301):
                    q = ik.solve(q, pt, Rt, lam=lam, iters=1, tol=0)
                    if K in (1, 2, 3, 5, 10, 20, 50, 100, 300):
                        res.setdefault((sn, lam, K), []).append(np.abs(q - rel).max())
rank = sorted((np.mean(v), np.max(v), k) for k, v in res.items())
for r in rank[:10]: print("mean max-joint err %.5f  worst %.5f  %s" % r)
for sn in ("home", "prev_cmd", "state_t", "seg_state"):
    b = min((np.mean(v), np.max(v), k) for k, v in res.items() if k[0] == sn); print("best for", sn, "%.5f worst %.5f %s" % b)
c = cases[0]; print("released deltas near the end of segment A (t=34..39) and D (t=96..101):")
print(np.diff(c["A"][33:40, :6], axis=0)); print(np.diff(c["A"][95:102, :6], axis=0))
