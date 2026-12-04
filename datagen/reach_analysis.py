"""Reach failures of tasks 0-4 at the submission setting against the scene distribution of the training data.

Scenes are rebuilt from the seeds (as diagnose_policy.py and gen_data.py draw them). Output: results/reach_analysis.json and a text report.
"""
import json, glob, os, sys, collections
import numpy as np
from expert import env
MODELS = ["act_plus_d256_200", "act_plus_d256_200_ep27", "act_plus_d256_200_t4pose", "act_plus_d256_150_t4pose"]
SEEDS = [42, 101, 202, 303]; R = "/path/to/data2/piper_gen"

def yaw_of(q, adr):
    w, x, y, z = q[adr + 3:adr + 7]
    return float(np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))

def scene(task):
    q = task.d.qpos; out = []
    for qadr, _d, _b, kind in task.source_dest_list():
        dxy, _z = env._dest_pos(task, kind)
        x, y = float(q[qadr]), float(q[qadr + 1])
        out.append(dict(x=x, y=y, yaw=yaw_of(q, qadr), yaw90=yaw_of(q, qadr) % 90.0, r=float(np.hypot(x, y)),
                        dest=[float(dxy[0]), float(dxy[1])], d_dest=float(np.hypot(x - dxy[0], y - dxy[1])), kind=kind))
    return out

tasks = {t: env.MultiTask(env.build_model_for_task(t), t) for t in range(5)}
# evaluation scenes
ev = {}
for s in SEEDS:
    for t in range(5):
        rng = np.random.default_rng(s)
        for ep in range(50):
            tasks[t].reset(rng); ev[(s, t, ep)] = scene(tasks[t])
# training scenes: v2 episodes 0-199 (tasks 0-3 and base t4), v3_t4 (pose t4)
train = collections.defaultdict(list); bad = 0
for t in range(5):
    for batch, key in (("v2", t), ("v3_t4", "4pose")) if t == 4 else (("v2", t),):
        for f in sorted(glob.glob(f"{R}/{batch}/attempts/task{t:02d}_seed*.jsonl")):
            rows = [json.loads(l) for l in open(f)]
            rng = np.random.default_rng(rows[0]["seed"])
            for r in rows:
                tasks[t].reset(rng); sc = scene(tasks[t])
                if abs(sc[0]["r"] - r["src_radius"][0]) > 1e-6: bad += 1
                if r.get("episode") and (batch != "v2" or int(r["episode"][-8:-4]) < 200): train[key].append(sc)
print("training scenes", {k: len(v) for k, v in train.items()}, "| scene mismatches against the attempt files:", bad)

def pct(vals, v): return float((np.asarray(vals) < v).mean() * 100)
fails = collections.defaultdict(dict)   # (seed, task, ep) -> model -> class
for m in MODELS:
    for s in SEEDS:
        for r in json.load(open(f"results/diag_{m}_seed{s}_replan10_nosnap.json"))["rows"]:
            if r["task"] < 5 and not r["success"]: fails[(s, r["task"], r["ep"])][m] = r["outcome"]
report = []
for (s, t, ep), by in sorted(fails.items()):
    sc = ev[(s, t, ep)]; tr = train["4pose" if t == 4 else t]
    row = dict(seed=s, task=t, ep=ep, n_models=len(by), classes=by, blocks=[])
    for i, b in enumerate(sc):
        ref = [x[i] for x in tr]
        row["blocks"].append(dict(b, pct={k: round(pct([x[k] for x in ref], b[k]), 1) for k in ("x", "y", "r", "yaw90", "d_dest")}))
    report.append(row)
json.dump(dict(failures=report), open("results/reach_analysis.json", "w"), indent=1)
print(f"\nfailed scenes (tasks 0-4): {len(report)}; failures summed over the 4 models: {sum(r['n_models'] for r in report)}")
print("seed task ep  nfail classes | first block: x y r yaw90 d_dest | percentiles in training (x y r yaw90 d_dest)")
for r in report:
    b = r["blocks"][0]; p = b["pct"]
    print(f"{r['seed']:4d} {r['task']} {r['ep']:2d}  {r['n_models']}  {','.join(sorted(set(r['classes'].values()))):28s} | "
          f"{b['x']:.3f} {b['y']:+.3f} {b['r']:.3f} {b['yaw90']:5.1f} {b['d_dest']:.3f} | {p['x']:5.1f} {p['y']:5.1f} {p['r']:5.1f} {p['yaw90']:5.1f} {p['d_dest']:5.1f}")
# share of failures in the outer 10 % (below the 5th or above the 95th percentile) per variable, weighted by the number of models that fail
for k in ("x", "y", "r", "yaw90", "d_dest"):
    w = sum(r["n_models"] for r in report)
    lo = sum(r["n_models"] for r in report if r["blocks"][0]["pct"][k] < 5); hi = sum(r["n_models"] for r in report if r["blocks"][0]["pct"][k] > 95)
    print(f"outer 10 % of {k:6s}: low {lo}/{w}  high {hi}/{w}  ({(lo + hi) / w * 100:.0f} %; 10 % expected)")
# failure rate by radius bin, all scenes of tasks 0-3
print("\nfailure rate by block distance from the base (tasks 0-3, 4 models x 4 seeds):")
edges = [0, .30, .35, .40, .45, .50, .55, 9]
for a, b in zip(edges[:-1], edges[1:]):
    keys = [(k, sc) for k, sc in ev.items() if k[1] < 4 and a <= sc[0]["r"] < b]
    nf = sum(len(fails.get(k, {})) for k, _ in keys); ntr = sum(1 for t in range(4) for x in train[t] if a <= x[0]["r"] < b)
    print(f"  r {a:.2f}-{b:.2f}: eval scenes {len(keys):3d}, failures {nf:3d} of {4 * len(keys):4d} ({nf / max(1, 4 * len(keys)) * 100:4.1f} %), training scenes {ntr} ({ntr / 8:.1f} %)")
print("\nper seed (tasks 0-3): mean r, share r > 0.50, share r > 0.55, failures")
for s in SEEDS:
    rs = [sc[0]["r"] for k, sc in ev.items() if k[0] == s and k[1] < 4]
    print(f"  {s}: {np.mean(rs):.3f}  {np.mean(np.array(rs) > .50) * 100:4.1f} %  {np.mean(np.array(rs) > .55) * 100:4.1f} %  {sum(len(v) for k, v in fails.items() if k[0] == s and k[1] < 4)}")
rs = [x[0]["r"] for t in range(4) for x in train[t]]
print(f"  training: {np.mean(rs):.3f}  {np.mean(np.array(rs) > .50) * 100:4.1f} %  {np.mean(np.array(rs) > .55) * 100:4.1f} %   percentiles 5/50/95: {np.percentile(rs, [5, 50, 95]).round(3)}")
