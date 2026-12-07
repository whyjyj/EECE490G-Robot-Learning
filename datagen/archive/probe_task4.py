"""Task 4, second pick: which of the equivalent yaws does the released expert use? And where does my j6 differ?"""
import sys, json
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/datagen")
import numpy as np
from fit_ik import load_cases
np.set_printoptions(precision=3, suppress=True, linewidth=220)
cases, ik = load_cases([4], per_task=14)
rows = {(r["task"], r["released"]): r for r in json.load(open("datagen/results/seed0_v1.json")) if r["released"]}
for c in cases:
    hd = []
    for pi, (bpos, byaw, kind, dxy) in enumerate(c["picks"]):
        p, R = ik.fk(c["A"][187 * pi + 64, :6]); hd.append((np.degrees(np.arctan2(R[1, 0], R[0, 0])) - 180) % 360)
    y = [np.degrees((b[1] + np.pi / 4) % (np.pi / 2) - np.pi / 4) for b in c["picks"]]
    r = rows[(4, c["ep"])]
    print(c["ep"], "released yaw_rel pick1 %7.1f pick2 %7.1f | my rule pick1 %6.1f pick2 %6.1f | released j6 at grasp1 %.3f grasp2 %.3f | my act MAE j6 %.3f" % (
        (hd[0] + 180) % 360 - 180, (hd[1] + 180) % 360 - 180, y[0], y[1], c["A"][64, 5], c["A"][251, 5], r["act_mae"][5]))
