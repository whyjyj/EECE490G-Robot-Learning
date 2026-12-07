"""Table of eval_sel.sh for one run: official no-snap totals per task and seed, then the failure classes of diagnose_policy.py."""
import re, subprocess, sys, os
run = sys.argv[1]; tot = 0
for s in (42, 101, 202, 303):
    p = f"/path/to/EECE490G-Robot-Learning/datagen/logs/eval_{run}_nosnap_seed{s}.log"
    t = open(p, errors="ignore").read() if os.path.exists(p) else ""
    r = [int(x) for x in re.findall(r"(\d+)/50 succeeded", t)]
    if len(r) != 10: print("official", s, "missing or not finished"); continue
    print("official", s, *r, "| total", sum(r)); tot += sum(r)
print("official sum", tot)
subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval4_table.py"), run])
