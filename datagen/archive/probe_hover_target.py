"""Recover the ideal hover targets from the early (unsaturated) part of the lift (D) and retreat (H) segments:
p(t) = p0 + f(s) (p_target - p0)  =>  p_target = p0 + (p(t) - p0) / f(s)."""
import sys
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/datagen")
import numpy as np
from fit_ik import load_cases, smooth, SEG, STARTS
np.set_printoptions(precision=4, suppress=True, linewidth=220)
for tid in (0, 2, 5, 7, 9):
    cases, ik = load_cases([tid], per_task=40)
    out = {3: [], 7: []}
    for c in cases:
        bpos, byaw, kind, dxy = c["picks"][0]
        for si, ref in ((3, bpos), (7, dxy)):
            t0, N = STARTS[si], SEG[si]; p0, _ = ik.fk(c["S"][t0, :6]); est = []
            for k in range(4, N):
                if c["A"][t0 + k, 4] >= 1.2199: break
                f = smooth((k + 1) / N); p, _ = ik.fk(c["A"][t0 + k, :6]); est.append(p0 + (p - p0) / f)
            if len(est) >= 3: out[si].append(np.r_[np.mean(est[-3:], 0)[:2] - ref[:2], np.mean(est[-3:], 0)[2], ref[2] if si == 3 else 0])
    for si, nm in ((3, "pick hover"), (7, "dest hover")):
        o = np.array(out[si]); print(f"task{tid} {nm}: n={len(o)} target xy - ref xy mean={o[:, :2].mean(0)} std={o[:, :2].std(0)} | target z mean={o[:, 2].mean():.4f} std={o[:, 2].std():.4f} min={o[:, 2].min():.4f} max={o[:, 2].max():.4f}" + (f" | block z mean={o[:, 3].mean():.4f}" if si == 3 else ""))
