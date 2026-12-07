"""Hypothesis: every IK call starts from a fixed seed (home) and runs K damped iterations. Check on hover (t=39) and grasp (t=64) commands."""
import sys
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/datagen")
import numpy as np, mujoco
from fit_ik import load_cases, grasp_R
np.set_printoptions(precision=5, suppress=True, linewidth=220)
cases, ik = load_cases([0, 9, 5], per_task=6)
HOME = np.array([0, 1.57, -1.3485, 0, 0, 0])
best = []
for lam in (1e-6, 1e-4, 1e-3, 1e-2, 5e-2, 1e-1, 0.3, 1.0):
    for step in (1.0, 0.5):
        errs = {}
        for c in cases:
            bpos, byaw, kind, dxy = c["picks"][0]; R1 = grasp_R(byaw)
            for name, pt, t in (("hover", np.r_[bpos[:2], 0.15], 39), ("grasp", bpos, 64)):
                q = HOME.copy()
                for K in range(1, 201):
                    q = ik.solve(q, pt, R1, lam=lam, iters=1, tol=0, step=step)
                    if K in (1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 100, 200):
                        errs.setdefault((K, name), []).append(np.abs(q - c["A"][t, :6]).max())
        for K in (1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 100, 200):
            best.append((np.mean(errs[(K, "hover")]) + np.mean(errs[(K, "grasp")]), lam, step, K, np.mean(errs[(K, "hover")]), np.mean(errs[(K, "grasp")])))
best.sort()
for b in best[:12]: print("score %.5f lam=%g step=%g K=%d  hover max-joint err %.5f  grasp %.5f" % b)
