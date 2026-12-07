"""Pick solver settings by open-loop action error against released demos (corrected targets, seed = previous command)."""
import sys, itertools
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/datagen")
import numpy as np, mujoco
from multiprocessing import Pool
from fit_ik import load_cases, grasp_R, slerp, smooth, SEG, STARTS, REL_Z
HOME = np.array([0, 1.57, -1.3485, 0, 0, 0])
def predict(ik, c, **kw):
    S, A = c["S"], c["A"]; P = np.full_like(A[:, :6], np.nan); q = HOME.copy()
    for pi, (bpos, byaw, kind, dxy) in enumerate(c["picks"]):
        o = 187 * pi; R1 = grasp_R(byaw); hp, hd = np.r_[bpos[:2], bpos[2] + 0.12], np.r_[dxy, REL_Z[kind] + 0.09]
        tg = {0: hp, 1: bpos, 3: hp, 4: hd, 5: np.r_[dxy, REL_Z[kind]], 7: hd}
        for si in range(8):
            t0, N = o + STARTS[si], SEG[si]
            if si in (2, 6): P[t0:t0 + N] = q; continue
            p0, R0 = ik.fk(S[t0, :6])
            for k in range(N):
                f = smooth((k + 1) / N); q = ik.solve(q, p0 + f * (tg[si] - p0), slerp(R0, R1, f), **kw); P[t0 + k] = q
    return P
def work(kw):
    cases, ik = load_cases([0, 5, 7, 9, 4], per_task=6)
    E = np.concatenate([np.abs(predict(ik, c, **kw) - c["A"][:, :6]) for c in cases])
    return kw, E.mean(0), E.mean(), np.percentile(E, 99)
if __name__ == "__main__":
    grid = [dict(lam=l, iters=i, tol=t, step=s) for l in (1e-4, 1e-3, 1e-2, 3e-2, 1e-1) for i in (1, 2, 3, 5, 10, 30, 100) for t in (0, 1e-3) for s in (1.0, 0.5)]
    with Pool(48) as p: res = p.map(work, grid)
    res.sort(key=lambda r: r[2])
    for kw, e, m, p99 in res[:10]: print(kw, "MAE/joint", np.round(e, 4), "mean %.4f p99 %.3f" % (m, p99))
    print("worst:", res[-1][0], "mean %.4f" % res[-1][2])
