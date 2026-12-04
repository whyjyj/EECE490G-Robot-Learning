"""Build a training view for train.py: the first N episodes per task of a base view plus the segments of several recovery batches.

--rec DIR[:t,t,...]  a recovery batch; the optional list names tasks to leave out (for example rec_v2:4).
--cache-from VIEW    an older view; where its cache holds a real file for the same source segment, the new cache links to it.
Demonstration caches link to the cache of the base view. train.py builds the cache of all other segments at its first run.
Usage: python make_multi_view.py --base .../v2_train_150t4pose --n-base 150 --rec .../rec_v2:4 --rec .../rec_v3 --rec .../rec_v3_t4 \
           --cache-from .../v2_train_rec2 --out .../v2_train_allin
"""
import argparse, glob, json, os, shutil

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--n-base", type=int, required=True)
ap.add_argument("--rec", action="append", default=[]); ap.add_argument("--cache-from", action="append", default=[])
ap.add_argument("--out", required=True)
a = ap.parse_args()
base, out = os.path.abspath(a.base), os.path.abspath(a.out)
if os.path.exists(out) or os.path.exists(out + "_cache"):
    raise SystemExit(f"{out} or its cache exists. Use a new name.")
old = {}
for v in a.cache_from:
    for line in open(os.path.join(v, "view_mapping.jsonl")):
        r = json.loads(line)
        if r.get("kind") == "recovery":
            old[r["source"]] = os.path.join(os.path.abspath(v) + "_cache", r["view"])
tasks = sorted(os.path.basename(d) for d in glob.glob(os.path.join(base, "task*")))
segs = {t: [] for t in tasks}
for spec in a.rec:
    d, _, skip = spec.partition(":")
    skip = {f"task{int(x):02d}" for x in skip.split(",") if x}
    d = os.path.abspath(d)
    for f in sorted(glob.glob(os.path.join(d, "attempts", "*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            if r.get("episode") and r["episode"][:6] not in skip:
                segs[r["episode"][:6]].append((os.path.join(d, r["episode"]), r))
rows, new_frames, linked = [], 0, 0
for t in tasks:
    os.makedirs(os.path.join(out, t)); os.makedirs(os.path.join(out + "_cache", t))
    demos = sorted(glob.glob(os.path.join(base, t, "episode_*.npz")))[:a.n_base]
    for k, src in enumerate(demos):
        name = f"episode_{k:04d}"
        os.symlink(os.path.realpath(src), os.path.join(out, t, name + ".npz"))
        stem = os.path.splitext(os.path.basename(src))[0]
        for cam in ("front", "wrist"):
            c = os.path.join(base + "_cache", t, f"{stem}_{cam}.npy")
            assert os.path.exists(c), c
            os.symlink(os.path.realpath(c), os.path.join(out + "_cache", t, f"{name}_{cam}.npy"))
        rows.append(dict(view=f"{t}/{name}.npz", source=os.path.realpath(src), kind="demo"))
    for j, (src, r) in enumerate(segs[t]):
        name = f"episode_{a.n_base + j:04d}"
        os.symlink(src, os.path.join(out, t, name + ".npz"))
        if src in old:
            for cam in ("front", "wrist"):
                c = old[src].replace(".npz", f"_{cam}.npy")
                assert os.path.isfile(c), c
                os.symlink(os.path.realpath(c), os.path.join(out + "_cache", t, f"{name}_{cam}.npy"))
            linked += 1
        else:
            new_frames += r["steps"]
        rows.append(dict(view=f"{t}/{name}.npz", source=src, kind="recovery", tag=r.get("tag"), seed=r["seed"], reset_idx=r["reset_idx"],
                         mode=r.get("mode"), reason=r["reason"], takeover_step=r["takeover_step"], steps=r["steps"]))
    print(t, "demos", len(demos), "segments", len(segs[t]))
with open(os.path.join(out, "view_mapping.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
free = shutil.disk_usage(os.path.dirname(out)).free / 2**30
need = new_frames * 2 * 240 * 320 * 3 / 2**30
with open(os.path.join(out, "README.txt"), "w") as f:
    f.write(f"Symlink view for train.py: per task, episodes 0-{a.n_base - 1} are the first {a.n_base} episodes of {base};\n"
            f"the next episodes are recovery segments of {a.rec} (expert part only). view_mapping.jsonl lists every source.\n"
            f"{out}_cache links to the cache of the base view and of {a.cache_from}; train.py builds the rest ({need:.1f} GiB).\n")
print(f"segments {sum(len(v) for v in segs.values())}, cache linked for {linked}, cache to build {need:.1f} GiB, free now {free:.1f} GiB, free after {free - need:.1f} GiB")
