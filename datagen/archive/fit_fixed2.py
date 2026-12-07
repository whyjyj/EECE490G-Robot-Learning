import sys
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/datagen")
import numpy as np, mujoco
from fit_ik import load_cases, grasp_R
np.set_printoptions(precision=4, suppress=True, linewidth=220)
cases, ik = load_cases([0, 9], per_task=4)
def rotvec(R, Rt):
    qc, qt, qn, qe, er = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(qc, R.flatten()); mujoco.mju_mat2Quat(qt, Rt.flatten()); mujoco.mju_negQuat(qn, qc); mujoco.mju_mulQuat(qe, qt, qn); mujoco.mju_quat2Vel(er, qe, 1.0)
    return er
for c in cases[:6]:
    bpos, byaw, kind, dxy = c["picks"][0]; R1 = grasp_R(byaw); q = c["A"][39, :6]
    p, R = ik.fk(q); mujoco.mj_jacSite(ik.m, ik.d, ik.jp, ik.jr, ik.site)
    J = np.vstack([ik.jp[:, ik.dadr], ik.jr[:, ik.dadr]]); e = np.r_[np.r_[bpos[:2], bpos[2] + 0.12] - p, rotvec(R, R1)]
    U, s, Vt = np.linalg.svd(J)
    print("q_hover", q, "sv", s)
    print("   newton dq", np.linalg.solve(J, e), "| dls 1e-2 dq", J.T @ np.linalg.solve(J @ J.T + 1e-2 * np.eye(6), e), "| e in U basis", U.T @ e)
    bid = ik.m.body("link6").id; print("   link6 origin - (block xy, hover z + 0.12):", ik.d.xpos[bid] - np.r_[bpos[:2], bpos[2] + 0.24], "| j5 axis to site distance:", np.linalg.norm(ik.d.site_xpos[ik.site] - ik.d.xanchor[ik.m.joint('joint5').id]))
