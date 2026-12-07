"""Reachability of a straight-down grasp as a function of block radius: residual tilt and position error of the
converged, joint-limited IK at the grasp point (z = 0.025) and at the hover point, and which joints sit on a limit."""
import sys
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/datagen")
from expert import ScriptedExpert, IKSolver, grasp_rotation, env
import numpy as np, mujoco
np.set_printoptions(precision=3, suppress=True, linewidth=200)
task = env.MultiTask(env.build_model_for_task(0), 0); ik = IKSolver(task, max_iters=2000)
m = task.m
for b in ("link6", "link7", "link8"):
    print(b, "pos in parent", m.body_pos[m.body(b).id], "quat", m.body_quat[m.body(b).id])
HOME = np.array([0, 1.57, -1.3485, 0, 0, 0])
ik.fk(np.array([0.3, 1.9, -1.5, 0, 1.0, 0.2])); d = ik.d
R = d.site_xmat[task.site].reshape(3, 3); l7, l8 = d.xpos[m.body("link7").id], d.xpos[m.body("link8").id]
print("finger separation direction in site frame:", R.T @ (l7 - l8) / np.linalg.norm(l7 - l8), "| finger joint axes in site frame:", R.T @ d.xaxis[m.joint("joint7").id])
print("radius | bearing 0: tilt@grasp[deg] pos_err[mm] joints-at-limit | tilt@hover | bearing 35 deg: tilt@grasp pos_err")
for r in np.arange(0.20, 0.54, 0.02):
    line = f"{r:.2f}"
    for bearing in (0.0, np.radians(35)):
        for z in (0.025, 0.145):
            pt = np.array([r * np.cos(bearing), r * np.sin(bearing), z]); Rt = grasp_rotation(0.3)
            q = ik.solve(np.array([bearing, 1.9, -1.5, 0, 1.0, 0.0]), pt, Rt); p, Rr = ik.fk(q)
            lim = [i + 1 for i in range(6) if q[i] <= ik.lo[i] + 1e-6 or q[i] >= ik.hi[i] - 1e-6]
            line += f" | z={z}: tilt {np.degrees(np.arccos(np.clip(-Rr[2, 2], -1, 1))):5.1f} err {np.linalg.norm(p - pt) * 1000:5.1f}mm lim {lim} j2={q[1]:.2f} j3={q[2]:.2f}"
    print(line)
