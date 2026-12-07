import sys
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/RL_project")
import numpy as np, mujoco, env
np.set_printoptions(precision=5, suppress=True, linewidth=220)
tid, ep = int(sys.argv[1]), int(sys.argv[2])
m = env.build_model_for_task(tid); t = env.MultiTask(m, tid)
print("arm_range", t.arm_range.T, "grip", t.grip_lo, t.grip_hi, "n_sub", t.n_sub, "dt", m.opt.timestep)
d = np.load(f"RL_project/piper_data/task{tid:02d}/episode_{ep:04d}.npz")
S, A = d["state"].astype(float), d["action"].astype(float)
for i in list(range(0, 8)) + list(range(22, 30)) + [38, 39, 40, 41, 64, 65, 76, 77, 78, 100, 101, 102, 103, 136, 137, 138, 156, 166, 167, 186]:
    print(i, "a", A[i, :6], "s", S[i, :6])
print("grip cmd 60..80", repr(d["action"][60:80, 6]))
print("grip cmd 154..170", repr(d["action"][154:170, 6]))
print("grip state 60..80", repr(d["state"][60:80, 6]))
print(d["action"].dtype, d["state"].dtype, str(d["instruction"]), d["task_id"], d["front"].shape)
