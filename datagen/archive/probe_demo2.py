"""Compact Cartesian path of commanded action for one released demo."""
import sys, json
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/RL_project")
import numpy as np, mujoco, env
tid, ep = int(sys.argv[1]), int(sys.argv[2])
m = env.build_model_for_task(tid); t = env.MultiTask(m, tid)
def fk(q):
    t.d.qpos[t.arm_qadr] = q; mujoco.mj_kinematics(m, t.d)
    return t.d.site_xpos[t.site].copy(), t.d.site_xmat[t.site].reshape(3, 3).copy()
d = np.load(f"RL_project/piper_data/task{tid:02d}/episode_{ep:04d}.npz")
S, A = d["state"].astype(float), d["action"].astype(float)
prev = None
for i in range(len(A)):
    pa, Ra = fk(A[i, :6]); ps, Rs = fk(S[i, :6])
    tilt = np.degrees(np.arccos(-Ra[2, 2]))
    yaw = np.degrees(np.arctan2(Ra[1, 1], Ra[0, 1]))
    dp = 0 if prev is None else np.linalg.norm(pa - prev) * 1000
    prev = pa
    print(f"{i:3d} c=({pa[0]:.4f},{pa[1]:.4f},{pa[2]:.4f}) d={dp:5.2f}mm tilt={tilt:6.2f} yawY={yaw:7.2f} g={A[i,6]:.2f} | s=({ps[0]:.4f},{ps[1]:.4f},{ps[2]:.4f}) gs={S[i,6]:.2f}")
