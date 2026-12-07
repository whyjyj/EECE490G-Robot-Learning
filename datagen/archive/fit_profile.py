import sys
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/datagen")
import numpy as np
from fit_ik import load_cases
from fit_grid import predict
np.set_printoptions(precision=3, suppress=True, linewidth=250)
cases, ik = load_cases([0, 5, 7, 9], per_task=8)
E = np.array([np.abs(predict(ik, c, lam=1e-2, iters=100, tol=0) - c["A"][:187, :6]) for c in cases])
print("mean abs err per joint, averaged over 32 episodes, by 10-step window:")
for a in range(0, 187, 10): print(f"t={a:3d}-{min(a+9,186):3d}", E[:, a:a + 10].mean((0, 1)), "max", E[:, a:a + 10].max())
worst = np.argsort(-E.mean((1, 2)))[:3]
for w in worst: print("worst episode", cases[w]["tid"], cases[w]["ep"], "MAE", E[w].mean(0), "block", cases[w]["picks"][0][0], "yaw", np.degrees(cases[w]["picks"][0][1]) % 90)
print("median episode MAE", np.median(E.mean((1, 2))))
