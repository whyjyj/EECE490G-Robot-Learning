"""General view builder for train.py. Each task gets episodes from existing views and, last, the rest of a raw batch.

--src TASK:VIEW:START:END   episodes START..END-1 of task TASK of VIEW; the cache links to the real file of VIEW_cache if it exists
--raw TASK:DIR              all episodes of DIR/taskTASK that are not yet in the view (no cache; train.py builds it)
Usage: python make_view.py --src 0:/d/v2_train:0:250 ... --raw 4:/d/v3_t4 --out /d/new_view
"""
import argparse, glob, json, os
ap = argparse.ArgumentParser()
ap.add_argument("--src", action="append", default=[]); ap.add_argument("--raw", action="append", default=[]); ap.add_argument("--out", required=True)
ap.add_argument("--srcpick", action="append", default=[], help="TASK:VIEW:OFFSET:N:SLOTS:PER  like --rawpick, but from a view (index OFFSET + pick), with cache links")
ap.add_argument("--files", action="append", default=[], help="TASK:LISTFILE  raw episode paths from a text file; no cache")
ap.add_argument("--rawpick", action="append", default=[], help="TASK:DIR:N:SLOTS:PER  N episodes of a raw batch taken in turn from its SLOTS seeds (PER per seed); no cache")
a = ap.parse_args()
out = os.path.abspath(a.out); cache = out + "_cache"
if os.path.exists(out) or os.path.exists(cache): raise SystemExit("output exists")
items = {}
for spec in a.src:
    t, v, s, e = spec.split(":"); t = f"task{int(t):02d}"
    items.setdefault(t, []).extend((os.path.join(v, t, f"episode_{k:04d}.npz"), v) for k in range(int(s), int(e)))
for spec in a.raw:
    t, d = spec.split(":"); t = f"task{int(t):02d}"
    have = {os.path.realpath(p) for p, _ in items.get(t, [])}
    items.setdefault(t, []).extend((p, None) for p in sorted(glob.glob(os.path.join(d, t, "episode_*.npz"))) if os.path.realpath(p) not in have)
for spec in a.rawpick:
    t, d, n, slots, per = spec.split(":"); t = f"task{int(t):02d}"; slots, per = int(slots), int(per)
    items.setdefault(t, []).extend((os.path.join(d, t, f"episode_{(k % slots) * per + k // slots:04d}.npz"), None) for k in range(int(n)))
for spec in a.srcpick:
    t, v, off, n, slots, per = spec.split(":"); t = f"task{int(t):02d}"; off, slots, per = int(off), int(slots), int(per)
    items.setdefault(t, []).extend((os.path.join(v, t, f"episode_{off + (k % slots) * per + k // slots:04d}.npz"), v) for k in range(int(n)))
for spec in a.files:   # TASK:LISTFILE, one raw episode path per line (no cache)
    t, lf = spec.split(":"); t = f"task{int(t):02d}"
    items.setdefault(t, []).extend((l.strip(), None) for l in open(lf) if l.strip())
assert len(items) == 10, sorted(items)
rows, stat = [], {}
for t, lst in sorted(items.items()):
    assert len({os.path.realpath(p) for p, _ in lst}) == len(lst), f"duplicate source in {t}"
    os.makedirs(os.path.join(out, t)); os.makedirs(os.path.join(cache, t)); nc = 0
    for k, (p, v) in enumerate(lst):
        assert os.path.exists(p), p
        os.symlink(os.path.realpath(p), os.path.join(out, t, f"episode_{k:04d}.npz"))
        rows.append(dict(view=f"{t}/episode_{k:04d}.npz", source=os.path.realpath(p)))
        stem = os.path.basename(p)[:-4]
        cs = [os.path.realpath(os.path.join(v.rstrip("/") + "_cache", t, f"{stem}_{cam}.npy")) for cam in ("front", "wrist")] if v else []
        if cs and all(os.path.isfile(c) for c in cs):
            for cam, c in zip(("front", "wrist"), cs): os.symlink(c, os.path.join(cache, t, f"episode_{k:04d}_{cam}.npy"))
        else: nc += 1
    stat[t] = (len(lst), nc)
with open(os.path.join(out, "view_mapping.jsonl"), "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
open(os.path.join(out, "README.txt"), "w").write("View of make_view.py.\n--src " + "\n--src ".join(a.src) + "\n--raw " + "\n--raw ".join(a.raw) + "\n--rawpick " + "\n--rawpick ".join(a.rawpick) + f"\n(episodes, episodes without cache) per task: {stat}\n")
print(out, stat)
