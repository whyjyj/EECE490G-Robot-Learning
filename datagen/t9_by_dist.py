"""t9 table: successes by the initial distance between the red and the yellow block (scenes rebuilt from the seed as in diagnose_policy.py)."""
import json, os, sys
K = os.environ.get("REPLAN", "10")
import numpy as np
from expert import env
bins = [(0, .10), (.10, .15), (.15, .20), (.20, .30), (.30, 9)]
task = env.MultiTask(env.build_model_for_task(9), 9); dist = {}
for s in (42, 101, 202, 303):
    rng = np.random.default_rng(s); dist[s] = []
    for _ in range(50):
        task.reset(rng); q = task.d.qpos
        dist[s].append(float(np.hypot(*(q[task.cube_qadr:task.cube_qadr + 2] - q[task.yellow_qadr:task.yellow_qadr + 2]))))
print("bins (m):", bins)
for n in sys.argv[1:]:
    tab = [[0, 0] for _ in bins]; cls = {}
    for s in (42, 101, 202, 303):
        try: rows = json.load(open(f"results/diag_{n}_seed{s}_replan{K}_nosnap.json"))["rows"]
        except FileNotFoundError: print(n, s, "missing"); continue
        for r in rows:
            if r["task"] != 9: continue
            cls[r["outcome"]] = cls.get(r["outcome"], 0) + 1
            cell = next(t for t, (a, b) in zip(tab, bins) if a <= dist[s][r["ep"]] < b)
            cell[0] += r["success"]; cell[1] += 1
    print(n, " ".join(f"{a}/{b}" for a, b in tab), "| total", sum(a for a, _ in tab), cls)
