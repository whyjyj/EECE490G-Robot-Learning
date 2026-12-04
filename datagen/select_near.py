"""Choose the largest v3_near selection for the v4n view that leaves FLOOR GiB free on /path/to/data_disk, and write the list files.
Rule: k episodes for each of tasks 0-3 and k // 2 for task 4 (its episodes are about twice as long), taken in turn from the 6 seeds.
Usage: python select_near.py [FLOOR_GIB 100] [MARGIN_GIB 2]   -> selections/near_taskXX.txt, prints k and the cache size."""
import json, glob, os, shutil, sys
floor = float(sys.argv[1]) if len(sys.argv) > 1 else 100.0; margin = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
R = "/path/to/data2/piper_gen"; B = 2 * 240 * 320 * 3
def eps(d, t):
    by = {}
    for f in sorted(glob.glob(f"{R}/{d}/attempts/task{t:02d}_seed*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if r.get("episode"): by.setdefault(r["seed"], []).append((f"{R}/{d}/{r['episode']}", r["steps"]))
    out, depth = [], 0
    while any(len(v) > depth for v in by.values()):
        out += [by[s][depth] for s in sorted(by) if len(by[s]) > depth]; depth += 1
    return out
pool = {t: eps("v3_near", t) for t in range(4)}; pool[4] = eps("v3_near_t4", 4)
free = shutil.disk_usage("/path/to/data_disk").free / 2**30; budget = free - floor - margin
best = None
for k in range(0, 103):
    sel = {t: pool[t][:k] for t in range(4)}; sel[4] = pool[4][:k // 2]
    size = sum(n for v in sel.values() for _, n in v) * B / 2**30
    if size <= budget: best = (k, sel, size)
k, sel, size = best
os.makedirs("selections", exist_ok=True)
for t, v in sel.items(): open(f"selections/near_task{t:02d}.txt", "w").write("".join(p + "\n" for p, _ in v))
print(f"free {free:.1f} GiB, budget {budget:.1f} GiB: k = {k} per task for tasks 0-3, {k // 2} for task 4; cache {size:.1f} GiB; free after the build about {free - size:.1f} GiB")
