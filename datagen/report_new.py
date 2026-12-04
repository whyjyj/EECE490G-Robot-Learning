"""Summarize eval_expert.py 'new' results: success per task, by source-block radius, and failure categories."""
import sys, json
import numpy as np
rows = json.load(open(sys.argv[1])); verbose = len(sys.argv) > 2
def wilson(k, n, z=1.96):
    if n == 0: return 0, 0
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)
def rmax(r): return max(float(np.hypot(*p[:2])) for p in r["src_xyz"])
def cat(r):
    if r["success"]: return "ok"
    for i, d in enumerate(r["diag"]):
        if not d["dest_ok"]: return ("not_lifted" if not r["lifted"][i] else "lifted_but_misplaced") + f"(pick{i+1})"
    return "dest_ok_but_no_success"
print("task | success | 95% CI | failure categories")
tot = []
for tid in sorted({r["task"] for r in rows}):
    rr = [r for r in rows if r["task"] == tid]; k = sum(r["success"] for r in rr); lo, hi = wilson(k, len(rr)); tot.append(k / len(rr))
    cats = {}
    for r in rr:
        if not r["success"]: cats[cat(r)] = cats.get(cat(r), 0) + 1
    print(f"{tid} | {k}/{len(rr)} = {k/len(rr):.1%} | [{lo:.1%}, {hi:.1%}] | {cats}")
print(f"mean over tasks: {np.mean(tot):.1%}  (n={len(rows)})")
bins = [0, 0.30, 0.38, 0.42, 0.44, 0.455, 0.47, 0.485, 0.6]
print("success by largest source-block radius:")
for a, b in zip(bins[:-1], bins[1:]):
    rr = [r for r in rows if a <= rmax(r) < b]
    if rr: print(f"  r in [{a:.3f}, {b:.3f}): {sum(r['success'] for r in rr)}/{len(rr)} = {np.mean([r['success'] for r in rr]):.1%}   share of scenes {len(rr)/len(rows):.1%}")
if verbose:
    for r in [r for r in rows if not r["success"]][:int(sys.argv[2])]:
        print("  task", r["task"], "seed", r["seed"], "idx", r["reset_idx"], cat(r), "src", r["src"], "r=%.3f" % rmax(r), "src_xy", np.round([p[:2] for p in r["src_xyz"]], 3).tolist(),
              "red", np.round(r["red_xy"], 3).tolist(), "yellow", np.round(r["yellow_xy"], 3).tolist(), "basket", None if r["basket_xy"] is None else np.round(r["basket_xy"], 3).tolist(), "plate", None if r["plate_xy"] is None else np.round(r["plate_xy"], 3).tolist(),
              "final", [np.round(d["final_pos"], 3).tolist() for d in r["diag"]])
