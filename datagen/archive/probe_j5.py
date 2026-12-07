import sys
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/datagen")
import numpy as np, mujoco
from fit_ik import load_cases, grasp_R
np.set_printoptions(precision=5, suppress=True, linewidth=220)
cases, ik = load_cases([0, 9], per_task=3)
for c in cases[:4]:
    bpos, byaw, kind, dxy = c["picks"][0]; R1 = grasp_R(byaw)
    for t, name, tgt in ((39, "hover", bpos[:2]), (136, "dest-hover", dxy)):
        a = c["A"][t, :6].copy(); best = None
        for j5 in np.arange(1.22, 2.2, 0.0005):
            q = a.copy(); q[4] = j5; p, R = ik.fk(q)
            tilt = np.degrees(np.arccos(np.clip(-R[2, 2], -1, 1)))
            if best is None or tilt < best[0]: best = (tilt, j5, p, np.degrees(np.arctan2(R[1, 0], R[0, 0])))
        print(f"{c['tid']} {c['ep']} {name}: min tilt {best[0]:.3f} deg at j5={best[1]:.4f} -> site pos {best[2]}  target xy {tgt}  heading {best[3]:.2f} (grasp heading {np.degrees(np.arctan2(R1[1,0],R1[0,0])):.2f})")
