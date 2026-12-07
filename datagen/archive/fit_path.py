"""Hypothesis: each segment interpolates in Cartesian space from FK(measured q) to FK(q_goal), q_goal = a stored waypoint
joint vector, and the per-step IK converges. Test with the released end-of-segment commands as q_goal."""
import sys
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/datagen")
import numpy as np, mujoco
from fit_ik import load_cases, slerp, smooth, SEG, STARTS
np.set_printoptions(precision=5, suppress=True, linewidth=220)
cases, ik = load_cases([0, 9, 5, 7], per_task=5)
def run(c, seed_mode, **kw):
    S, A = c["S"], c["A"]; P = np.full_like(A[:, :6], np.nan)
    for si in (0, 1, 3, 4, 5, 7):
        t0, N = STARTS[si], SEG[si]; qg = A[t0 + N - 1, :6]; pg, Rg = ik.fk(qg)
        q = S[t0, :6].copy(); p0, R0 = ik.fk(q)
        for k in range(N):
            f = smooth((k + 1) / N)
            if seed_mode == "state": q = S[t0 + k, :6].copy()
            elif seed_mode == "goal": q = qg.copy()
            q = ik.solve(q, p0 + f * (pg - p0), slerp(R0, Rg, f), **kw); P[t0 + k] = q
    return P
for seed_mode in ("prev", "state", "goal"):
    for kw in (dict(lam=1e-4, iters=200, tol=1e-6), dict(lam=1e-4, iters=200, tol=1e-3), dict(lam=1e-2, iters=20, tol=1e-4)):
        E = []
        for c in cases:
            P = run(c, seed_mode, **kw); m = ~np.isnan(P[:187, 0]); E.append(np.abs(P[:187][m] - c["A"][:187, :6][m]))
        E = np.concatenate(E); print(seed_mode, kw, "MAE/joint", E.mean(0), "p99", np.percentile(E, 99, axis=0), "max", E.max(0))
c = cases[0]; P = run(c, "prev", lam=1e-4, iters=200, tol=1e-6); E = np.abs(P[:187] - c["A"][:187, :6]).max(1)
print("per-step max joint err, ep0:", np.round(E, 4).tolist())
