"""Build a view for a t9 screen: task 9 episodes from one or more sources, plus 2 episodes of each other task
(train.py needs all 10 task folders with at least 2 episodes: 1 for training, 1 for validation).

--src VIEW:START:END   task09 episodes START..END-1 of an existing view (cache links to the real cache files of that view)
--raw DIR              all task09 episodes of a raw batch that are not yet in the view (no cache; train.py builds it)
Usage: python make_t9only_view.py --src .../v2_train:0:200 --out .../t9only_base200
"""
import argparse, glob, json, os
ap = argparse.ArgumentParser()
ap.add_argument("--src", action="append", default=[]); ap.add_argument("--raw", action="append", default=[])
ap.add_argument("--filler", default="/path/to/data/piper_gen/v2_train"); ap.add_argument("--out", required=True)
a = ap.parse_args()
out = os.path.abspath(a.out); cache = out + "_cache"
if os.path.exists(out) or os.path.exists(cache): raise SystemExit("output exists")
items = {f"task{t:02d}": [(os.path.join(a.filler, f"task{t:02d}", f"episode_{k:04d}.npz"), a.filler) for k in (0, 1)] for t in range(9)}
t9 = []
for spec in a.src:
    v, s, e = spec.rsplit(":", 2)
    t9 += [(os.path.join(v, "task09", f"episode_{k:04d}.npz"), v) for k in range(int(s), int(e))]
have = {os.path.realpath(p) for p, _ in t9}
for d in a.raw:
    for p in sorted(glob.glob(os.path.join(d, "task09", "episode_*.npz"))):
        if os.path.realpath(p) not in have: t9.append((p, None))
items["task09"] = t9
rows, nocache = [], 0
for t, lst in sorted(items.items()):
    os.makedirs(os.path.join(out, t)); os.makedirs(os.path.join(cache, t))
    for k, (p, v) in enumerate(lst):
        assert os.path.exists(p), p
        os.symlink(os.path.realpath(p), os.path.join(out, t, f"episode_{k:04d}.npz"))
        rows.append(dict(view=f"{t}/episode_{k:04d}.npz", source=os.path.realpath(p)))
        if v is None: nocache += 1; continue
        stem = os.path.basename(p)[:-4]
        for cam in ("front", "wrist"):
            c = os.path.realpath(os.path.join(v.rstrip("/") + "_cache", t, f"{stem}_{cam}.npy")); assert os.path.isfile(c), c
            os.symlink(c, os.path.join(cache, t, f"episode_{k:04d}_{cam}.npy"))
with open(os.path.join(out, "view_mapping.jsonl"), "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
open(os.path.join(out, "README.txt"), "w").write(f"t9 screen view: {len(t9)} task09 episodes ({' '.join(a.src + a.raw)}); tasks 0-8 have 2 episodes each of {a.filler} (train.py needs all task folders).\n")
print(out, "task09", len(t9), "without cache", nocache)
