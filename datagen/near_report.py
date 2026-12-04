"""Two extra lines for an eval_sel report (diagnose_policy.py results at replan 10, no snap, seeds 42 101 202 303):
successes in near scenes (red and yellow block centers below 10 cm apart) for tasks 0-4 and for task 9, and the five hard scenes.
Usage: python near_report.py RUN [RUN ...]"""
import json, sys, os, pickle
import numpy as np
K = os.environ.get("REPLAN", "10")   # replan_every of the result files (replan sweep: REPLAN=15 python near_report.py RUN)
SEEDS = (42, 101, 202, 303); HARD = [(42, 6), (42, 8), (202, 17), (202, 38), (202, 42)]
C = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "scene_block_dist.pkl")
if os.path.exists(C): dist = pickle.load(open(C, "rb"))
else:
    from expert import env
    dist = {}
    for t in (0, 1, 2, 3, 4, 9):
        task = env.MultiTask(env.build_model_for_task(t), t)
        for s in SEEDS:
            rng = np.random.default_rng(s)
            for ep in range(50):
                task.reset(rng); q = task.d.qpos
                dist[(s, t, ep)] = float(np.hypot(*(q[task.cube_qadr:task.cube_qadr + 2] - q[task.yellow_qadr:task.yellow_qadr + 2])))
    pickle.dump(dist, open(C, "wb"))
for run in sys.argv[1:]:
    ok = {}
    for s in SEEDS:
        p = f"{os.path.dirname(C)}/diag_{run}_seed{s}_replan{K}_nosnap.json"
        if not os.path.exists(p): print(run, "seed", s, "missing"); continue
        for r in json.load(open(p))["rows"]: ok[(s, r["task"], r["ep"])] = bool(r["success"])
    def cnt(ts, near):
        k = [x for x in ok if x[1] in ts and ((dist[x] < 0.10) == near)]; return f"{sum(ok[x] for x in k)}/{len(k)}"
    print(f"{run}: near scenes (< 10 cm): tasks 0-4 {cnt(range(5), True)}, t9 {cnt([9], True)} | other scenes: tasks 0-4 {cnt(range(5), False)}, t9 {cnt([9], False)}")
    print(f"{run}: hard scenes, successes of tasks 0-4: " + ", ".join(f"seed {s} ep {e}: {sum(ok.get((s, t, e), False) for t in range(5))}/5" for s, e in HARD))
