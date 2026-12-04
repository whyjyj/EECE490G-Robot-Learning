"""Make a trimmed copy of a recovery batch: drop the hold-and-open phase at the start of a segment when the gripper is open already.

Reason (2026-12-01): RecoveryExpert starts most segments with "pre_open": 10 steps in which the arm holds its pose and the gripper command
goes to 1. When the gripper state is above 0.9 at the takeover, these frames show an open gripper near the block with the label "do not move".
Models trained with them stop in front of the block with an open gripper (outcome no_close: 24 to 29 cases against 1 without recovery data).

For each saved segment whose plan starts with pre_open and whose gripper state at the takeover is above --open-above, the first --n-open frames
are removed. Other segments are linked. attempts/*.jsonl is copied with the new step count and a field "trimmed".
Usage: python trim_recovery.py --src /path/to/data/piper_gen/rec_v3 --dst /path/to/data2/piper_gen/rec_v3_trim [--procs 16]
"""
import argparse, glob, json, os
from multiprocessing import Pool
import numpy as np

def trim(job):
    src, dst, n = job
    with np.load(src) as d:
        out = {k: (d[k][n:] if k in ("front", "wrist", "state", "action") else d[k]) for k in d.files}
    tmp = dst + ".tmp.npz"
    np.savez_compressed(tmp, **out); os.replace(tmp, dst)
    return len(out["action"])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True)
    ap.add_argument("--n-open", type=int, default=10); ap.add_argument("--open-above", type=float, default=0.9)
    ap.add_argument("--min-steps", type=int, default=60); ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    if os.path.exists(a.dst):
        raise SystemExit(f"{a.dst} exists. Use a new name.")
    os.makedirs(os.path.join(a.dst, "attempts"))
    jobs, files, n_link, n_drop = [], {}, 0, 0
    for f in sorted(glob.glob(os.path.join(a.src, "attempts", "*.jsonl"))):
        rows = [json.loads(l) for l in open(f)]
        for r in rows:
            if not r.get("episode"):
                continue
            s, d = os.path.join(a.src, r["episode"]), os.path.join(a.dst, r["episode"])
            os.makedirs(os.path.dirname(d), exist_ok=True)
            plan = r["start"]["plan"]
            if plan and plan[0] == "pre_open" and r["start"]["grip_state"] > a.open_above:
                if r["steps"] - a.n_open < a.min_steps:      # too short after the trim: leave it out
                    r["episode"], r["dropped"] = None, "short after trim"; n_drop += 1
                    continue
                jobs.append((s, d, a.n_open)); r["trimmed"] = a.n_open; r["steps"] -= a.n_open
            else:
                os.symlink(s, d); n_link += 1
        files[f] = rows
    with Pool(a.procs) as p:
        lens = p.map(trim, jobs)
    for f, rows in files.items():
        with open(os.path.join(a.dst, "attempts", os.path.basename(f)), "w") as g:
            for r in rows:
                g.write(json.dumps(r) + "\n")
    json.dump(dict(vars(a), trimmed=len(jobs), linked=n_link, dropped=n_drop), open(os.path.join(a.dst, "meta_trim.json"), "w"), indent=1)
    print(f"{a.src}: trimmed {len(jobs)}, linked {n_link}, dropped {n_drop}, frames after trim of the trimmed segments {sum(lens)}")
