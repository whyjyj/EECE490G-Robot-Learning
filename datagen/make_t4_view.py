"""Build a training view that equals the first N episodes per task of a base view, with task 4 replaced by another batch.

OUT/taskXX (XX != 04): symlinks to the first N episodes of the base view, and OUT_cache symlinks to the image cache of the base view.
OUT/task04: N episodes of the replacement batch, taken in turn from its seeds (episode k = seed slot k % n_seeds, index k // n_seeds).
train.py builds the cache of task 04 at the first run: 2 * 240 * 320 * 3 bytes per frame.

Usage: python make_t4_view.py --base /path/to/data/piper_gen/v2_train --t4 /path/to/data/piper_gen/v3_t4 --per-seed 100 \
           --n 100 --out /path/to/data/piper_gen/v2_train_t4pose
"""
import argparse, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--t4", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=100); ap.add_argument("--per-seed", type=int, default=100)
a = ap.parse_args()
base, t4, out = (os.path.abspath(p) for p in (a.base, a.t4, a.out))
if os.path.exists(out) or os.path.exists(out + "_cache"):
    raise SystemExit(f"{out} or its cache exists. Use a new name.")
n_seeds = len(glob.glob(os.path.join(t4, "task04", "episode_*.npz"))) // a.per_seed
rows = []
for t in sorted(os.path.basename(d) for d in glob.glob(os.path.join(base, "task*"))):
    os.makedirs(os.path.join(out, t)); os.makedirs(os.path.join(out + "_cache", t))
    if t == "task04":
        srcs = [os.path.join(t4, t, f"episode_{(k % n_seeds) * a.per_seed + k // n_seeds:04d}.npz") for k in range(a.n)]
    else:
        srcs = sorted(glob.glob(os.path.join(base, t, "episode_*.npz")))[:a.n]
    for k, src in enumerate(srcs):
        assert os.path.exists(src), src
        name = f"episode_{k:04d}"
        os.symlink(os.path.realpath(src), os.path.join(out, t, name + ".npz"))
        if t != "task04":
            stem = os.path.splitext(os.path.basename(src))[0]
            for cam in ("front", "wrist"):
                os.symlink(os.path.realpath(os.path.join(base + "_cache", t, f"{stem}_{cam}.npy")), os.path.join(out + "_cache", t, f"{name}_{cam}.npy"))
        rows.append(dict(view=f"{t}/{name}.npz", source=os.path.realpath(src)))
with open(os.path.join(out, "view_mapping.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
with open(os.path.join(out, "README.txt"), "w") as f:
    f.write(f"Symlink view for train.py: the first {a.n} episodes per task of {base}; task04 is replaced by {a.n} episodes of {t4}\n"
            f"(taken in turn from its {n_seeds} seeds). {out}_cache holds symlinks to {base}_cache for the other tasks.\n")
print("tasks", len(set(r["view"][:6] for r in rows)), "files", len(rows), "| task04 cache to build:", a.n * 374 * 2 * 240 * 320 * 3 / 2**30, "GiB")
