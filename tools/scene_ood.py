"""Scene-layout test outside the training distribution (2026-12-10). The loop is the loop of evaluate_multitask.py
(one rng per task from the seed, reset(rng) per episode). Each condition changes module constants of env.py in this
process only (no file of the fixed code changes) or moves a block during the episode.
   python scene_ood.py --code <RL_project> --ckpt-dir <dir> --seed 4242 --conds base,basket_j6 --out <dir>
Conditions:
   base        no change
   basket_j6   basket position jitter +-6 cm (training and official: +-3 cm)
   basket_j10  basket position jitter +-10 cm
   wide_y      block / plate y range +-0.32 m (official +-0.28)
   wide_xy     x range 0.17-0.43 m (official 0.18-0.42) and y range +-0.31 m
   close_sep   smaller clearances: blocks 5.5 cm (7), block-plate 4 cm (5), block-basket 8 cm (9)
   cube_small  cube side 4.5 cm (5)
   cube_big    cube side 5.5 cm (5)
   nudge2      one time per episode, each block that lies on the table moves 2 cm in a random direction (step 15-60)
   nudge4      the same with 4 cm
"""
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)
ap.add_argument("--ckpt-dir", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--conds", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--episodes", type=int, default=20)
ap.add_argument("--max-steps", type=int, default=500)
ap.add_argument("--stable-steps", type=int, default=5)
args = ap.parse_args()
sys.path.insert(0, args.code)

import gl_select  # noqa: F401,E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import env  # noqa: E402
import evaluate_multitask as em  # noqa: E402
import policy as policy_lib  # noqa: E402

CONDS = {
    "base": {},
    "basket_j6": {"BASKET_JITTER": 0.06},
    "basket_j10": {"BASKET_JITTER": 0.10},
    "wide_y": {"OPEN_Y_RANGE": (-0.32, 0.32)},
    "wide_xy": {"OPEN_X_RANGE": (0.17, 0.43), "OPEN_Y_RANGE": (-0.31, 0.31)},
    "close_sep": {"BLOCK_MIN_SEP": 0.055, "BLOCK_PLATE_CLEARANCE": 0.04, "BLOCK_BASKET_CLEARANCE": 0.08},
    "cube_small": {"CUBE_HALF": 0.0225},
    "cube_big": {"CUBE_HALF": 0.0275},
    "nudge2": {"_nudge": 0.02},
    "nudge4": {"_nudge": 0.04},
}
DEFAULTS = {k: getattr(env, k) for c in CONDS.values() for k in c if not k.startswith("_")}

os.makedirs(args.out, exist_ok=True)
pol = policy_lib.load_policy("policy:ModelPolicy", ckpt_dir=args.ckpt_dir)


def nudge(task, dist, nrng):
    """Move each block that lies on the table by `dist` in a random direction. Returns the number of moved blocks,
    or -1 when the hand is closer than 10 cm to a block (the caller tries again later)."""
    hand = task.d.xpos[task.m.body("link6").id]
    todo = []
    for qadr, dadr in ((task.cube_qadr, task.cube_dadr), (task.yellow_qadr, task.yellow_dadr)):
        pos = task.d.qpos[qadr:qadr + 3]
        if abs(pos[2] - env.CUBE_HALF) > 0.004:      # in the basket, on the plate, on the other block or in the hand
            continue
        if np.hypot(*(pos[:2] - hand[:2])) < 0.10:
            return -1
        todo.append((qadr, dadr))
    for qadr, dadr in todo:
        ang = nrng.uniform(0, 2 * np.pi)
        task.d.qpos[qadr] += dist * np.cos(ang)
        task.d.qpos[qadr + 1] += dist * np.sin(ang)
        task.d.qvel[dadr:dadr + 6] = 0.0
    mujoco.mj_forward(task.m, task.d)
    return len(todo)


for cond in args.conds.split(","):
    spec = CONDS[cond]
    for k, v in DEFAULTS.items():
        setattr(env, k, v)
    for k, v in spec.items():
        if not k.startswith("_"):
            setattr(env, k, v)
    dist = spec.get("_nudge", 0.0)
    per_task, moved_total = [], 0
    for tid, instruction in enumerate(env.TASKS):
        model = env.build_model_for_task(tid)
        task = env.MultiTask(model, tid)
        task.renderer = mujoco.Renderer(model, height=env.IMG_H, width=env.IMG_W)
        rng = np.random.default_rng(args.seed)
        nrng = np.random.default_rng(args.seed + 1000 + tid)
        n_ok = 0
        for ep in range(args.episodes):
            task.reset(rng)
            src_dest_list = task.source_dest_list()
            pol.reset()
            success, stable = False, 0
            t_nudge = int(nrng.integers(15, 61)) if dist > 0 else -1
            for step in range(args.max_steps):
                if t_nudge >= 0 and step >= t_nudge:
                    r = nudge(task, dist, nrng)
                    if r >= 0:
                        moved_total += r
                        t_nudge = -1
                    elif step > 150:
                        t_nudge = -1
                obs = em.build_obs(task, instruction)
                action = np.asarray(pol.act(obs), dtype=np.float32)
                arm_cmd = np.clip(action[:6], task.arm_range[:, 0], task.arm_range[:, 1])
                grip_cmd = float(np.clip(action[6], 0.0, 1.0))
                task.step(arm_cmd, grip_cmd)
                stable = stable + 1 if env.task_success(task, src_dest_list) else 0
                if stable >= args.stable_steps:
                    success = True
                    break
            n_ok += success
        per_task.append(n_ok)
        task.renderer.close()
    tot, n = sum(per_task), args.episodes * len(per_task)
    with open(os.path.join(args.out, f"{cond}.json"), "w") as f:
        json.dump({"cond": cond, "seed": args.seed, "episodes": args.episodes, "per_task": per_task, "total": tot,
                   "n": n, "blocks_moved": moved_total}, f)
    print(f"{cond:<11} " + " ".join(f"{x:>3}" for x in per_task) + f"   {tot}/{n} ({100.0 * tot / n:.1f}%)"
          + (f"  blocks moved {moved_total}" if dist > 0 else ""), flush=True)
