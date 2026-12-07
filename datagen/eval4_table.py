"""Print the submission-setting table of one run from the logs of eval4.sh: per-task successes per seed, totals, failure classes."""
import sys, os
run = sys.argv[1]; tot = 0; cls = {}
for s in (42, 101, 202, 303):
    p = f"/path/to/EECE490G-Robot-Learning/datagen/logs/diagcol_{run}_seed{s}_replan10_nosnap.log"
    if not os.path.exists(p): print(s, "missing"); continue
    L = [l.split() for l in open(p, errors="ignore").read().splitlines()]
    h = next(l for l in L if l and l[0] == "task"); i = L.index(h); rows = L[i + 1:i + 12]
    if len(rows) < 11 or rows[10][0] != "all": print(s, "not finished"); continue
    print(s, " ".join(r[1] for r in rows[:10]), "| total", rows[10][1], "|", ", ".join(f"{n} {v}" for n, v in zip(h[2:], rows[10][2:]) if v != "0"))
    tot += int(rows[10][1])
    for n, v in zip(h[2:], rows[10][2:]): cls[n] = cls.get(n, 0) + int(v)
print("sum", tot, cls)
