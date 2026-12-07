"""Print the Cartesian path of the commanded action (FK of action) for one released demo."""
import sys, json
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/RL_project")
import numpy as np, mujoco, env
np.set_printoptions(precision=4, suppress=True, linewidth=220)
tid, ep = int(sys.argv[1]), int(sys.argv[2])
m = env.build_model_for_task(tid); t = env.MultiTask(m, tid)
def fk(q):
    t.d.qpos[t.arm_qadr] = q; mujoco.mj_kinematics(m, t.d)
    return t.d.site_xpos[t.site].copy(), t.d.site_xmat[t.site].reshape(3, 3).copy()
d = np.load(f"RL_project/piper_data/task{tid:02d}/episode_{ep:04d}.npz")
S, A = d["state"].astype(float), d["action"].astype(float)
rows = [r for r in json.load(open("analysis/full_stats.json")) if r["task"] == tid and r["ep"] == f"episode_{ep:04d}.npz"]
print({k: v for k, v in rows[0].items()})
print("state0", S[0], "action0", A[0])
for i in range(len(A)):
    pa, Ra = fk(A[i, :6]); ps, Rs = fk(S[i, :6])
    yaw = np.degrees(np.arctan2(Ra[1, 0], Ra[0, 0]))
    print(f"t={i:3d} cmd xyz={pa} zaxis={Ra[:,2]} yaw_x={yaw:7.2f} g={A[i,6]:.3f} | state xyz={ps} gs={S[i,6]:.3f} | q_cmd={A[i,:6]}")
