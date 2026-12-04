"""Build a training view for train.py: the first N demonstrations of a base view plus recovery segments.

OUT/taskXX/episode_0000..(N-1).npz are symlinks to the first N episodes of the base view (same order).
OUT/taskXX/episode_N.. are symlinks to all saved segments of the recovery batch for that task, in file order.
OUT_cache gets symlinks to the image cache of the base view for the demonstrations, so train.py caches only the segments.
The cache of the segments needs 2 * 240 * 320 * 3 bytes per frame. If the free space after that cache would be below
--min-free-gib, the script drops the last segments of the tasks with the most segments until it fits, and prints what it dropped.

Usage: python make_rec_view.py --base /path/to/data/piper_gen/v2_train --n-base 100 --rec /path/to/data/piper_gen/rec_v2 \
           --out /path/to/data/piper_gen/v2_train_rec2 --min-free-gib 101
"""
import argparse, glob, json, os, shutil

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--n-base", type=int, default=100)
ap.add_argument("--rec", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--min-free-gib", type=float, default=101.0)
a = ap.parse_args()
base, rec, out = (os.path.abspath(p) for p in (a.base, a.rec, a.out))
if os.path.exists(out) or os.path.exists(out + "_cache"):
    raise SystemExit(f"{out} or its cache exists. Use a new name.")
steps = {}
for f in glob.glob(os.path.join(rec, "attempts", "*.jsonl")):
    for line in open(f):
        r = json.loads(line)
        if r.get("episode"):
            steps[r["episode"]] = r
tasks = sorted(os.path.basename(d) for d in glob.glob(os.path.join(base, "task*")))
segs = {t: sorted(e for e in steps if e.startswith(t + "/")) for t in tasks}
frame_bytes = 2 * 240 * 320 * 3
free = shutil.disk_usage(os.path.dirname(out)).free
need = lambda: sum(steps[e]["steps"] for t in tasks for e in segs[t]) * frame_bytes
dropped = 0
while free - need() < a.min_free_gib * 2 ** 30 and any(segs.values()):
    t = max(tasks, key=lambda t: len(segs[t]))
    segs[t].pop()
    dropped += 1
print(f"free {free / 2**30:.1f} GiB, segment cache {need() / 2**30:.1f} GiB, free after {(free - need()) / 2**30:.1f} GiB, dropped {dropped} segments")
rows = []
for t in tasks:
    os.makedirs(os.path.join(out, t)); os.makedirs(os.path.join(out + "_cache", t))
    demos = sorted(glob.glob(os.path.join(base, t, "episode_*.npz")))[:a.n_base]
    for k, src in enumerate(demos):
        name = f"episode_{k:04d}"
        os.symlink(os.path.realpath(src), os.path.join(out, t, name + ".npz"))
        stem = os.path.splitext(os.path.basename(src))[0]
        for cam in ("front", "wrist"):
            c = os.path.join(base + "_cache", t, f"{stem}_{cam}.npy")
            if os.path.exists(c):
                os.symlink(os.path.realpath(c), os.path.join(out + "_cache", t, f"{name}_{cam}.npy"))
        rows.append(dict(view=f"{t}/{name}.npz", source=os.path.realpath(src), kind="demo"))
    for j, e in enumerate(segs[t]):
        name = f"episode_{a.n_base + j:04d}"
        os.symlink(os.path.join(rec, e), os.path.join(out, t, name + ".npz"))
        r = steps[e]
        rows.append(dict(view=f"{t}/{name}.npz", source=os.path.join(rec, e), kind="recovery", seed=r["seed"], reset_idx=r["reset_idx"],
                         reason=r["reason"], takeover_step=r["takeover_step"], steps=r["steps"]))
    print(t, "demos", len(demos), "segments", len(segs[t]), "frames", sum(steps[e]["steps"] for e in segs[t]))
with open(os.path.join(out, "view_mapping.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
with open(os.path.join(out, "README.txt"), "w") as f:
    f.write(f"Symlink view for train.py: per task, episodes 0-{a.n_base - 1} are the first {a.n_base} episodes of {base},\n"
            f"the next episodes are the recovery segments of {rec} (expert part only). view_mapping.jsonl lists every source.\n"
            f"{out}_cache holds symlinks to {base}_cache for the demonstrations.\n")
