"""Official no-snap totals per replan value (10, 15, 20) for runs: per seed, sum, t9. Usage: python replan_official_table.py RUN [RUN ...]"""
import re, sys, os
L = "/path/to/EECE490G-Robot-Learning/datagen/logs"
for run in sys.argv[1:]:
    for k in (10, 15, 20):
        tot, t9, row = 0, 0, []
        for s in (42, 101, 202, 303):
            p = f"{L}/eval_{run}_nosnap{'' if k == 10 else f'_r{k}'}_seed{s}.log"
            r = [int(x) for x in re.findall(r"(\d+)/50 succeeded", open(p, errors="ignore").read())] if os.path.exists(p) else []
            if len(r) != 10: row.append("--"); continue
            row.append(str(sum(r))); tot += sum(r); t9 += r[9]
        if row != ["--"] * 4: print(f"{run} replan {k}: {' / '.join(row)} = {tot} | t9 {t9}/200")
