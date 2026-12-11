"""Generate demonstrations with the scripted expert, in the released npz format.

Layout (same as piper_data):
  OUT/taskXX/episode_NNNN.npz   front, wrist (T,240,320,3 uint8), state, action (T,7 float32), instruction, task_id
Sidecar files:
  OUT/attempts/taskXX_seedSSSS.jsonl   one line per attempt (failed attempts too): seed, reset index, success,
                                       source block radius, scene layout, episode file (null if not saved)
  OUT/meta.json                        expert version, arguments, snapshot of the expert code in OUT/code/

Scene sampling is the same as evaluate_multitask.py: one np.random.default_rng(seed) per (task, seed),
consecutive env.reset calls. Reset index k of seed s is therefore the k-th evaluation scene of `--seed s`.
Only episodes that pass env.task_success for 5 consecutive steps (gripper open) are saved.

Usage:
  python gen_data.py --out /path/to/data/piper_gen/v1 --seeds 1001 1002 1003 1004 1005 1006 \
      --per-seed 50 --max-attempts 120 --procs 20 --gpus 0 1 2 3 --tag v1
  python gen_data.py --out /path/to/data/piper_gen/v2 --seeds 3001 3002 3003 --seed-base 2000 --n-seeds 3 \
      --per-seed 50 --procs 20 --gpus 0 1 2 3 --tag v2 --expert-kwargs '{"rot_weight": 0.03}'
  (episodes 0-149 of every task: shared seeds; episodes 150-299: seeds 2000 + 100 * task + i)
"""
import argparse
import json
import os
import shutil
import sys
import time
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def worker(job):
    tid, seed, slot, seed_slot, a = job
    os.environ["MUJOCO_GL"] = "egl"
    gpu = a["gpus"][slot % len(a["gpus"])]
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    import numpy as np
    import mujoco
    from expert import ScriptedExpert, run_episode, env

    for key, val in a.get("env_set", {}).items():   # scene constants of env.py for this process only (layout outside the official range)
        if not hasattr(env, key):
            raise SystemExit(f"env has no constant {key}")
        setattr(env, key, tuple(val) if isinstance(val, list) else val)
    dr = None
    if a.get("dr"):   # scene variation like the TA notice (extra objects, light, front camera): datagen/ta_noise.py
        import ta_noise
        task = env.MultiTask(ta_noise.build_model(env, tid, free=ta_noise.is_free(a["dr"])), tid)
        dr = ta_noise.Randomizer(env, task.m, a["dr"])
    else:
        task = env.MultiTask(env.build_model_for_task(tid), tid)
    ex = ScriptedExpert(task, **a["expert_kwargs"])
    ren = mujoco.Renderer(task.m, height=env.IMG_H, width=env.IMG_W)
    rng = np.random.default_rng(seed)
    tdir = os.path.join(a["out"], f"task{tid:02d}")
    side = os.path.join(a["out"], "attempts", f"task{tid:02d}_seed{seed}.jsonl")
    names = {task.cube_qadr: "red", task.yellow_qadr: "yellow"}
    n_ok, k, k_skip = 0, 0, 0   # k counts expert attempts; skipped scenes are not attempts
    with open(side, "w") as f:
        while n_ok < a["per_seed"] and k < a["max_attempts"]:
            task.reset(rng)
            dr_rec = dr.apply(task, np.random.default_rng([seed, tid, k + k_skip, 77])) if dr is not None else None
            sdl = task.source_dest_list()
            q = task.d.qpos
            row = dict(task=tid, seed=seed, reset_idx=k, expert=a["tag"],
                       src=[names[s[0]] for s in sdl], dest=[s[3] for s in sdl],
                       src_xyz=[q[s[0]:s[0] + 3].tolist() for s in sdl],
                       src_radius=[float(np.hypot(*q[s[0]:s[0] + 2])) for s in sdl],
                       red_xy=q[task.cube_qadr:task.cube_qadr + 2].tolist(),
                       yellow_xy=q[task.yellow_qadr:task.yellow_qadr + 2].tolist(),
                       basket_xy=None if task.basket_xy is None else task.basket_xy.tolist(),
                       plate_xy=None if task.plate_xy is None else task.plate_xy.tolist())
            if dr_rec is not None:
                row["dr"] = dr_rec
            if a.get("max_block_dist") is not None:   # scene filter: keep only scenes with the two blocks near each other
                dist = float(np.hypot(*(q[task.cube_qadr:task.cube_qadr + 2] - q[task.yellow_qadr:task.yellow_qadr + 2])))
                row["block_dist"] = dist
                if dist >= a["max_block_dist"]:
                    row.update(skipped="block_dist", episode=None)
                    f.write(json.dumps(row) + "\n")
                    k_skip += 1
                    continue
            if a.get("other_dir_min") is not None:   # scene filter: the other block is not on the grasp x axis of the first source block
                from expert import quat_yaw
                sq = sdl[0][0]
                oq = task.yellow_qadr if sq == task.cube_qadr else task.cube_qadr
                gyaw = (np.degrees(quat_yaw(q[sq + 3:sq + 7])) + 45.0) % 90.0 - 45.0   # grasp yaw of the source block
                ang = np.degrees(np.arctan2(q[oq + 1] - q[sq + 1], q[oq] - q[sq])) - gyaw
                odir = float(abs((ang + 90.0) % 180.0 - 90.0))   # 0 = on the grasp x axis, 90 = on the grasp y axis
                row["other_dir"] = odir
                if odir < a["other_dir_min"]:
                    row.update(skipped="other_dir", episode=None)
                    f.write(json.dumps(row) + "\n")
                    k_skip += 1
                    continue
            res = run_episode(task, ex, renderer=ren)
            ok = res["first_success"] is not None and res["success_at_end"]
            row.update(success=bool(ok), first_success=res["first_success"], lifted=res["lifted"], steps=len(res["action"]), episode=None)
            if ok:
                ep = seed_slot * a["per_seed"] + n_ok
                rel = f"task{tid:02d}/episode_{ep:04d}.npz"
                tmp = os.path.join(tdir, f".tmp_{ep:04d}.npz")
                np.savez_compressed(tmp, front=res["front"], wrist=res["wrist"], state=res["state"], action=res["action"],
                                    instruction=np.array(env.TASKS[tid]), task_id=np.array(tid, dtype=np.int64))
                os.replace(tmp, os.path.join(a["out"], rel))
                row["episode"] = rel
                n_ok += 1
            f.write(json.dumps(row) + "\n")
            f.flush()
            k += 1
    ren.close()
    return tid, seed, n_ok, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="same seeds for every task (like the release)")
    ap.add_argument("--seed-base", type=int, default=None,
                    help="different seeds per task: task t uses seed_base + 100 * t + i, i = 0 .. n_seeds - 1")
    ap.add_argument("--n-seeds", type=int, default=6)
    ap.add_argument("--exclude-seeds", type=int, nargs="*", default=[0, 42, 101, 202, 303, 404, 505, 606, 8101, 8202, 8303, 8404, 9001],
                    help="seeds that must not be used: 0 is the released data, the others are held-out validation seeds")
    ap.add_argument("--expert-kwargs", default="{}", help="JSON dict passed to ScriptedExpert, for example {\"rot_weight\": 0.03}")
    ap.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--per-seed", type=int, default=50, help="successful episodes to save per (task, seed)")
    ap.add_argument("--max-attempts", type=int, default=120, help="attempt limit per (task, seed)")
    ap.add_argument("--max-block-dist", type=float, default=None,
                    help="keep only scenes in which the distance between the red and the yellow block is below this (m)")
    ap.add_argument("--other-dir-min", type=float, default=None,
                    help="keep only scenes in which the other block is at this angle (degrees, 0-90) or more from the grasp x axis of the first source block")
    ap.add_argument("--env-set", default="{}",
                    help="JSON dict of env.py module constants to change in the workers, for example {\"BASKET_JITTER\": 0.10}")
    ap.add_argument("--dr", default=None, help="level of datagen/ta_noise.py for a random scene variation per episode, for example ta_train")
    ap.add_argument("--procs", type=int, default=20)
    ap.add_argument("--gpus", type=int, nargs="+", default=[0])
    ap.add_argument("--tag", required=True, help="expert version label written to the sidecar")
    a = vars(ap.parse_args())
    a["expert_kwargs"] = json.loads(a["expert_kwargs"])
    a["env_set"] = json.loads(a["env_set"])
    if a["seeds"] is None and a["seed_base"] is None:
        raise SystemExit("give --seeds (shared by all tasks), --seed-base (different per task), or both")
    seeds_of = {t: (a["seeds"] or []) + ([a["seed_base"] + 100 * t + i for i in range(a["n_seeds"])] if a["seed_base"] is not None else [])
                for t in a["tasks"]}
    if any(len(set(v)) != len(v) for v in seeds_of.values()):
        raise SystemExit("a task has a repeated seed")
    used = {s for v in seeds_of.values() for s in v}
    if used & set(a["exclude_seeds"]):
        raise SystemExit(f"excluded seeds requested: {sorted(used & set(a['exclude_seeds']))}")
    a["seeds_of_task"] = {str(t): v for t, v in seeds_of.items()}
    if os.path.exists(os.path.join(a["out"], "meta.json")):
        raise SystemExit(f"{a['out']} already holds a dataset. Use a new directory.")
    for t in a["tasks"]:
        os.makedirs(os.path.join(a["out"], f"task{t:02d}"), exist_ok=True)
    os.makedirs(os.path.join(a["out"], "attempts"), exist_ok=True)
    os.makedirs(os.path.join(a["out"], "code"), exist_ok=True)
    for fn in ("expert.py", "gen_data.py", "ta_noise.py"):
        shutil.copy(os.path.join(HERE, fn), os.path.join(a["out"], "code", fn))
    json.dump(dict(a, started=time.strftime("%Y-%m-%d %H:%M:%S")), open(os.path.join(a["out"], "meta.json"), "w"), indent=1)
    jobs = [(t, s, i, si, a) for i, (t, si, s) in enumerate((t, si, s) for t in a["tasks"] for si, s in enumerate(seeds_of[t]))]
    t0 = time.time()
    with get_context("spawn").Pool(a["procs"]) as p:
        for tid, seed, n_ok, k in p.imap_unordered(worker, jobs):
            print(f"task {tid} seed {seed}: saved {n_ok} of {k} attempts  ({time.time() - t0:.0f}s)", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
