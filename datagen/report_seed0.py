import sys, json
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)
rows = json.load(open(sys.argv[1])); tot = []
print("task | compared | action MAE per joint j1..j6 [rad] | grip MAE | mean | state MAE mean | success on released scenes | success on scenes missing from the release")
for tid in range(10):
    rr = [r for r in rows if r["task"] == tid]; cmp_ = [r for r in rr if "act_mae" in r]
    rel = [r for r in rr if r["released"]]; mis = [r for r in rr if not r["released"]]
    A = np.array([r["act_mae"] for r in cmp_]); S = np.array([r["state_mae"] for r in cmp_]); tot.append(A)
    print(f"{tid} | {len(cmp_)} | {A[:, :6].mean(0)} | {A[:, 6].mean():.4f} | {A[:, :6].mean():.4f} | {S[:, :6].mean():.4f} | {sum(r['success'] for r in rel)}/{len(rel)} | {sum(r['success'] for r in mis)}/{len(mis)}")
A = np.concatenate(tot); print("all tasks: action MAE per joint", A[:, :6].mean(0), "mean", round(float(A[:, :6].mean()), 4), "grip", round(float(A[:, 6].mean()), 4), "n", len(A))
T = np.array([r["act_mae_t"][:187] for r in rows if "act_mae_t" in r]).mean(0)
print("MAE by phase (first pick): hover 0-39 %.4f | descend 40-64 %.4f | close 65-76 %.4f | lift 77-101 %.4f | carry 102-136 %.4f | lower 137-156 %.4f | open 157-166 %.4f | retreat 167-186 %.4f" % tuple(T[a:b].mean() for a, b in ((0, 40), (40, 65), (65, 77), (77, 102), (102, 137), (137, 157), (157, 167), (167, 187))))
fails = [r for r in rows if not r["success"]]
print("failed scenes:", len(fails), "of", len(rows))
for r in fails[:40]: print("  task", r["task"], "idx", r["reset_idx"], "released" if r["released"] else "MISSING-from-release", "src", r["src"], np.round(r["src_xyz"], 3).tolist(), "radius", [round(float(np.hypot(*p[:2])), 3) for p in r["src_xyz"]], "dest_ok", [d["dest_ok"] for d in r["diag"]], "final", [np.round(d["final_pos"], 3).tolist() for d in r["diag"]])
