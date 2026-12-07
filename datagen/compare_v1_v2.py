"""Action difference between expert v1 (rot_weight 1.0) and v2 (rot_weight 0.03) on the same scenes, by source-block radius."""
import sys, json
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/datagen")
from multiprocessing import Pool
def work(args):
    tid, seed, n = args
    import numpy as np
    from expert import ScriptedExpert, run_episode, env
    task = env.MultiTask(env.build_model_for_task(tid), tid); out = []
    acts = {}
    for name, kw in (("v1", {}), ("v2", dict(rot_weight=0.03))):
        ex = ScriptedExpert(task, **kw); rng = np.random.default_rng(seed); acts[name] = []
        for k in range(n):
            task.reset(rng); sdl = task.source_dest_list()
            r = max(float(np.hypot(*task.d.qpos[s[0]:s[0] + 2])) for s in sdl)
            res = run_episode(task, ex); acts[name].append((r, res["action"], res["first_success"] is not None))
    for (r, a1, ok1), (_, a2, ok2) in zip(acts["v1"], acts["v2"]):
        d = np.abs(a1[:, :6].astype(float) - a2[:, :6].astype(float))
        out.append(dict(task=tid, r=r, ok1=ok1, ok2=ok2, mean=float(d.mean()), max=float(d.max()), per_joint=d.mean(0).tolist(),
                        phase=[float(d[a:b].mean()) for a, b in ((0, 40), (40, 65), (65, 77), (77, 102), (102, 137), (137, 157), (157, 167), (167, 187))]))
    return out
if __name__ == "__main__":
    import numpy as np
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    with Pool(20) as p: rows = [r for part in p.map(work, [(t, s, 60) for t in (0, 1, 5, 7, 9) for s in (404, 505)]) for r in part]
    json.dump(rows, open("/path/to/EECE490G-Robot-Learning/datagen/results/compare_v1_v2.json", "w"))
    print("radius bin | scenes | mean abs joint diff [rad] | mean of per-episode max | largest max | per joint | by phase hover/descend/close/lift/carry/lower/open/retreat")
    for a, b in ((0, 0.30), (0.30, 0.38), (0.38, 0.44), (0, 0.44), (0.44, 0.47), (0.47, 0.6)):
        rr = [r for r in rows if a <= r["r"] < b]
        if rr: print(f"[{a:.2f}, {b:.2f}) | {len(rr)} | {np.mean([r['mean'] for r in rr]):.4f} | {np.mean([r['max'] for r in rr]):.3f} | {np.max([r['max'] for r in rr]):.3f} | {np.mean([r['per_joint'] for r in rr], 0)} | {np.mean([r['phase'] for r in rr], 0)}")
