"""Waypoint hypothesis with the corrected hover height: q_wp = K damped iterations from a fixed seed, clip inside or at the end."""
import sys
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/datagen")
import numpy as np, mujoco
from fit_ik import load_cases, grasp_R, REL_Z
np.set_printoptions(precision=5, suppress=True, linewidth=220)
cases, ik = load_cases([0, 9, 5], per_task=5)
HOME = np.array([0, 1.57, -1.3485, 0, 0, 0]); KS = (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100, 200, 500)
lo, hi = ik.lo.copy(), ik.hi.copy(); res = {}
for clipmode in ("inside", "end"):
    for lam in (1e-6, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 0.3, 1.0):
        for step in (1.0, 0.5):
            for c in cases:
                bpos, byaw, kind, dxy = c["picks"][0]; R1 = grasp_R(byaw)
                wps = (("hover", np.r_[bpos[:2], bpos[2] + 0.12], 39, {"home": HOME}),
                       ("grasp", bpos, 64, {"home": HOME, "hover": c["A"][39, :6]}),
                       ("dhover", np.r_[dxy, REL_Z[kind] + 0.09], 136, {"home": HOME, "hover": c["A"][39, :6], "grasp": c["A"][64, :6]}))
                for name, pt, t, seeds in wps:
                    for sn, q0 in seeds.items():
                        q = q0.copy()
                        if clipmode == "end": ik.lo[:], ik.hi[:] = -10, 10
                        for K in range(1, 501):
                            q = ik.solve(q, pt, R1, lam=lam, iters=1, tol=0, step=step)
                            if K in KS: res.setdefault((name, sn, clipmode, lam, step, K), []).append(np.abs(np.clip(q, lo, hi) - c["A"][t, :6]).max())
                        ik.lo[:], ik.hi[:] = lo, hi
for name in ("hover", "grasp", "dhover"):
    rank = sorted((np.mean(v), np.max(v), k) for k, v in res.items() if k[0] == name)
    for r in rank[:4]: print("%s: mean max-joint err %.5f worst %.5f %s" % (name, r[0], r[1], r[2][1:]))
