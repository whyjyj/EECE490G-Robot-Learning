"""Evaluate the scripted expert without rendering.

  seed0 mode: replay the seed-0 reset sequence, compare the expert's actions with the released demos
              (matched by reset index from analysis/full_stats.json), and record success on every reset index,
              including the indices that are missing from the released data.
  new mode:   success rate on new seeds, same scene sampling as evaluate_multitask.py
              (one default_rng(seed) per task, consecutive resets).

Usage:
  python eval_expert.py seed0 OUT.json
  python eval_expert.py new OUT.json --seeds 101 202 303 --episodes 100
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(HERE)


def scene_info(task, sdl):
    names = {task.cube_qadr: "red", task.yellow_qadr: "yellow"}
    q = task.d.qpos
    info = dict(src=[names[s[0]] for s in sdl], src_xyz=[q[s[0]:s[0] + 3].tolist() for s in sdl], dest=[s[3] for s in sdl],
                red_xy=q[task.cube_qadr:task.cube_qadr + 2].tolist(), yellow_xy=q[task.yellow_qadr:task.yellow_qadr + 2].tolist(),
                basket_xy=None if task.basket_xy is None else task.basket_xy.tolist(),
                plate_xy=None if task.plate_xy is None else task.plate_xy.tolist())
    return info


def final_diag(task, sdl, z0):
    import env
    out = []
    for (qadr, _d, _b, kind) in sdl:
        pos = task.d.qpos[qadr:qadr + 3]
        dxy, dz = env._dest_pos(task, kind)
        out.append(dict(dest_ok=bool(env._dest_ok(kind, pos, dxy, dz)), final_pos=pos.tolist(), dest_xy=list(map(float, dxy))))
    return out


def run_seed0(args):
    tid, kw = args
    import numpy as np
    from expert import ScriptedExpert, run_episode, env
    rows = [r for r in json.load(open(os.path.join(ROOT, "analysis", "full_stats.json"))) if r["task"] == tid and r["match"] is not None]
    by_idx = {r["match"]: r["ep"] for r in rows}
    n_reset = max(by_idx) + 1
    task = env.MultiTask(env.build_model_for_task(tid), tid)
    ex = ScriptedExpert(task, **kw)
    rng = np.random.default_rng(0)
    out = []
    for k in range(n_reset):
        task.reset(rng)
        sdl = task.source_dest_list()
        info = scene_info(task, sdl)
        res = run_episode(task, ex)
        row = dict(task=tid, reset_idx=k, released=by_idx.get(k), success=res["first_success"] is not None,
                   first_success=res["first_success"], success_at_end=res["success_at_end"], **info, diag=final_diag(task, sdl, None))
        if k in by_idx:
            with np.load(os.path.join(env.BASE_DIR, "piper_data", f"task{tid:02d}", by_idx[k])) as d:
                A, S = d["action"].astype(np.float64), d["state"].astype(np.float64)
            if len(A) == len(res["action"]):
                ea, es = np.abs(res["action"] - A), np.abs(res["state"] - S)
                row.update(act_mae=ea.mean(0).tolist(), act_max=ea.max(0).tolist(), state_mae=es.mean(0).tolist(),
                           act_mae_t=ea[:, :6].mean(1).tolist())
        out.append(row)
    return out


def run_new(args):
    tid, seed, n_ep, kw = args
    import numpy as np
    from expert import ScriptedExpert, run_episode, env
    task = env.MultiTask(env.build_model_for_task(tid), tid)
    ex = ScriptedExpert(task, **kw)
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_ep):
        task.reset(rng)
        sdl = task.source_dest_list()
        info = scene_info(task, sdl)
        z0 = {n: float(task.d.qpos[q + 2]) for n, q in (("red", task.cube_qadr), ("yellow", task.yellow_qadr))}
        res = run_episode(task, ex)
        out.append(dict(task=tid, seed=seed, reset_idx=k, success=res["first_success"] is not None,
                        first_success=res["first_success"], success_at_end=res["success_at_end"], lifted=res["lifted"],
                        picks=res["picks"], **info, diag=final_diag(task, sdl, z0)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["seed0", "new"])
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--procs", type=int, default=40)
    ap.add_argument("--expert-kwargs", default="{}", help="JSON dict passed to ScriptedExpert")
    a = ap.parse_args()
    if a.mode == "new" and 0 in a.seeds:
        raise SystemExit("seed 0 is the seed of the released data. Use other seeds.")
    with Pool(a.procs) as p:
        if a.mode == "seed0":
            res = p.map(run_seed0, [(t, json.loads(a.expert_kwargs)) for t in a.tasks])
        else:
            res = p.map(run_new, [(t, s, a.episodes, json.loads(a.expert_kwargs)) for t in a.tasks for s in a.seeds])
    rows = [r for part in res for r in part]
    json.dump(rows, open(a.out, "w"))
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
