"""Which objective gives the released converged hover joints (joint 5 at its limit)? Bounded least squares, several weights."""
import sys
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/datagen")
import numpy as np, mujoco
from fit_ik import load_cases, grasp_R, REL_Z, IK
np.set_printoptions(precision=5, suppress=True, linewidth=220)
if __name__ == "__main__": cases, ik = load_cases([0, 9, 5], per_task=6)
def rotvec(R, Rt):
    qc, qt, qn, qe, er = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(qc, R.flatten()); mujoco.mju_mat2Quat(qt, Rt.flatten()); mujoco.mju_negQuat(qn, qc); mujoco.mju_mulQuat(qe, qt, qn); mujoco.mju_quat2Vel(er, qe, 1.0)
    return er
def bounded_gn(q, pt, Rt, w, iters=300, mu=1e-6):
    """Projected Gauss-Newton with an active set on the joint bounds: converges to the bounded LS optimum of |[ep, w*er]|^2."""
    q = q.copy()
    for _ in range(iters):
        p, R = ik.fk(q); e = np.r_[pt - p, w * rotvec(R, Rt)]
        mujoco.mj_jacSite(ik.m, ik.d, ik.jp, ik.jr, ik.site)
        J = np.vstack([ik.jp[:, ik.dadr], w * ik.jr[:, ik.dadr]])
        g = J.T @ e
        free = ~(((q <= ik.lo + 1e-12) & (g < 0)) | ((q >= ik.hi - 1e-12) & (g > 0)))
        Jf = J[:, free]; dq = np.zeros(6); dq[free] = np.linalg.solve(Jf.T @ Jf + mu * np.eye(free.sum()), Jf.T @ e)
        q = np.clip(q + 0.5 * dq, ik.lo, ik.hi)
    return q
res = {}
for c in cases:
    bpos, byaw, kind, dxy = c["picks"][0]; R1 = grasp_R(byaw); rel = c["A"][39, :6]
    for hz in (bpos[2] + 0.12,):
        pt = np.r_[bpos[:2], hz]
        for w in (1.0, 0.5, 0.3, 0.2, 0.1, 0.05):
            q = bounded_gn(c["S"][39, :6], pt, R1, w)
            res.setdefault(("gn", w), []).append(np.abs(q - rel))
        for lam in (1e-4, 1e-2, 1e-1, 1.0):
            q = ik.solve(c["S"][39, :6], pt, R1, lam=lam, iters=3000, tol=0)
            res.setdefault(("dls", lam), []).append(np.abs(q - rel))
for k, v in res.items(): print(k, "mean abs joint err at hover:", np.mean(v, 0), "max", np.max(v))
