"""Is the released hover command a fixed point of a clipped damped solver? Evaluate the solver step at the released joints."""
import sys
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/datagen")
import numpy as np, mujoco
from fit_ik import load_cases, grasp_R
np.set_printoptions(precision=5, suppress=True, linewidth=220)
cases, ik = load_cases([0, 9], per_task=6)
def rotvec(R, Rt):
    qc, qt, qn, qe, er = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(qc, R.flatten()); mujoco.mju_mat2Quat(qt, Rt.flatten()); mujoco.mju_negQuat(qn, qc); mujoco.mju_mulQuat(qe, qt, qn); mujoco.mju_quat2Vel(er, qe, 1.0)
    return er
free = [0, 1, 2, 3, 5]
print("error at the released hover command (world frame): pos err [m], rot err [rad]; then solver step on the free joints")
for c in cases[:12]:
    bpos, byaw, kind, dxy = c["picks"][0]; R1 = grasp_R(byaw); q = c["A"][39, :6]
    p, R = ik.fk(q); mujoco.mj_jacSite(ik.m, ik.d, ik.jp, ik.jr, ik.site)
    J = np.vstack([ik.jp[:, ik.dadr], ik.jr[:, ik.dadr]])
    ep = np.r_[bpos[:2], bpos[2] + 0.12] - p; er = rotvec(R, R1); e = np.r_[ep, er]
    # express in a radial frame: radial, tangential, vertical
    b = np.arctan2(bpos[1], bpos[0]); Rb = np.array([[np.cos(b), np.sin(b), 0], [-np.sin(b), np.cos(b), 0], [0, 0, 1]])
    line = f"ep_rtz={Rb @ ep} er_rtz={Rb @ er} |"
    for lam in (0, 1e-4, 1e-2, 1e-1, 1.0):
        dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e); line += f" lam={lam:g}: |dq_free|={np.linalg.norm(dq[free]):.4f} dq5={dq[4]:+.3f};"
    g = J.T @ e; line += f" JT: |g_free|/|g|={np.linalg.norm(g[free])/np.linalg.norm(g):.3f}"
    print(line)
