"""Statistics of a t9 recovery batch: takeover reasons, success of the recovery expert by failure state, saved segments by distance bin.
Usage: python rec6_stats.py DIR [DIR ...]   (scenes are rebuilt from the seed as in t9_by_dist.py)"""
import glob, json, os, sys
import numpy as np
from expert import env
bins = [(0, .10), (.10, .15), (.15, .20), (.20, .30), (.30, 9)]
task = env.MultiTask(env.build_model_for_task(9), 9)
rows = []
for d in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(d, "attempts", "task09_seed*.jsonl"))):
        rs = [json.loads(l) for l in open(f)]
        rng = np.random.default_rng(rs[0]["seed"])
        for r in rs:
            task.reset(rng); q = task.d.qpos
            r["dist"] = float(np.hypot(*(q[task.cube_qadr:task.cube_qadr + 2] - q[task.yellow_qadr:task.yellow_qadr + 2])))
            rows.append(r)
n = len(rows); ps = sum(r["policy_success"] for r in rows); to = [r for r in rows if r.get("expert_success") is not None]
print(f"attempts {n}, policy success before a takeover {ps} ({100 * ps / n:.0f} %), takeovers {len(to)}, no takeover and no success {n - ps - len(to)}")
def state(r):
    b = r["start"]["blocks"][0]
    if r["start"]["held_pick"] is not None: return "held in the gripper"
    if b["tilt_deg"] > 10: return "tilted (> 10 deg)"
    if b["z"] > 0.04 and b["dest_dist"] < 0.05: return "on the yellow block, not in place"
    if b["z"] > 0.04: return "above the table elsewhere"
    if not r["start"]["remaining"]: return "in place (task done at the takeover)"
    return "flat on the table"
for key, fn in (("reason", lambda r: r["reason"]), ("state", state)):
    print(f"by {key}:")
    for k in sorted({fn(r) for r in to}):
        g = [r for r in to if fn(r) == k]
        print(f"  {k:38s} takeovers {len(g):4d}  expert success {sum(r['expert_success'] for r in g):4d} ({100 * sum(r['expert_success'] for r in g) / len(g):3.0f} %)  saved {sum(r['episode'] is not None for r in g):4d}")
print("by distance bin (m): takeovers / expert success / saved")
for a, b in bins:
    g = [r for r in to if a <= r["dist"] < b]
    print(f"  {a:.2f}-{b:.2f}: {len(g)} / {sum(r['expert_success'] for r in g)} / {sum(r['episode'] is not None for r in g)}   (attempts {sum(a <= r['dist'] < b for r in rows)})")
sv = [r for r in to if r["episode"] is not None]
if sv: print("saved segments", len(sv), "steps mean", round(float(np.mean([r["steps"] for r in sv]))), "min", min(r["steps"] for r in sv), "max", max(r["steps"] for r in sv))
