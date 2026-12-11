"""Test like the TA notice of 2026-12-10 (extra objects, light, front camera pose). The loop is the loop of
evaluate_multitask.py (one rng per task from the seed, reset(rng) per episode); the scene variation of each episode comes
from a second rng, so the block / basket / plate layouts are those of the official seed. Levels: datagen/ta_noise.py.
   python ta_like.py --code ../RL_project --noise-dir ../datagen --ckpt-dir <dir> --seed 5151 --conds clean,ta --out <dir>
   python ta_like.py --code <RL_project> --noise-dir <dir> --preview <png> --conds ta,ta_hard      (first frames, no policy)
"""
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)
ap.add_argument("--noise-dir", required=True)
ap.add_argument("--ckpt-dir")
ap.add_argument("--seed", type=int, default=5151)
ap.add_argument("--conds", required=True)
ap.add_argument("--out")
ap.add_argument("--preview")
ap.add_argument("--episodes", type=int, default=20)
ap.add_argument("--max-steps", type=int, default=500)
ap.add_argument("--stable-steps", type=int, default=5)
args = ap.parse_args()
sys.path.insert(0, args.code)
sys.path.insert(1, args.noise_dir)

import gl_select  # noqa: F401,E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import env  # noqa: E402
import evaluate_multitask as em  # noqa: E402
import ta_noise  # noqa: E402

if args.preview:
    import cv2
    # Check: with no variation, the images are those of the official model (start frame and after 60 steps of a fixed motion).
    for tid in (0, 5, 6, 7, 9):
        frames = {}
        for name in ("official", "official2", "static", "free"):
            model = env.build_model_for_task(tid) if name.startswith("official") else ta_noise.build_model(env, tid, free=(name == "free"))
            task = env.MultiTask(model, tid)
            task.renderer = mujoco.Renderer(model, height=env.IMG_H, width=env.IMG_W)
            task.reset(np.random.default_rng(args.seed))
            if not name.startswith("official"):
                ta_noise.Randomizer(env, model, "clean").apply(task, np.random.default_rng(1))
            o0 = em.build_obs(task, env.TASKS[tid])
            q = task.d.qpos[:6].copy()
            for k in range(60):
                q[0] += 0.015; q[1] += 0.012; q[2] -= 0.012
                task.step(np.clip(q, task.arm_range[:, 0], task.arm_range[:, 1]), 1.0)
            o1 = em.build_obs(task, env.TASKS[tid])
            frames[name] = [o0["front"], o0["wrist"], o1["front"], o1["wrist"], o1["state"]]
            task.renderer.close()
        for name in ("official2", "static", "free"):
            d = [int(np.abs(a.astype(int) - b.astype(int)).max()) for a, b in zip(frames["official"][:4], frames[name][:4])]
            ds = float(np.abs(frames["official"][4] - frames[name][4]).max())
            npx = [int((np.abs(a.astype(int) - b.astype(int)).max(axis=2) > 0).sum()) for a, b in zip(frames["official"][:4], frames[name][:4])]
            if max(npx):
                ys, xs = np.nonzero(np.abs(frames["official"][2].astype(int) - frames[name][2].astype(int)).max(axis=2))
                print(f"   pixels that differ {npx}; front60 rows {ys.min() if len(ys) else -1}-{ys.max() if len(ys) else -1} cols {xs.min() if len(xs) else -1}-{xs.max() if len(xs) else -1}", flush=True)
            print(f"check task {tid} {name}: largest pixel difference front0 {d[0]} wrist0 {d[1]} front60 {d[2]} wrist60 {d[3]}, state {ds:.2e}", flush=True)
    rows = []
    for cond in args.conds.split(","):
        row = []
        for tid in (0, 4, 6, 7):
            model = ta_noise.build_model(env, tid, free=ta_noise.is_free(cond))
            task = env.MultiTask(model, tid)
            task.renderer = mujoco.Renderer(model, height=env.IMG_H, width=env.IMG_W)
            rnd = ta_noise.Randomizer(env, model, cond)
            task.reset(np.random.default_rng(args.seed))
            rnd.apply(task, np.random.default_rng([args.seed, tid, 0]))
            obs = em.build_obs(task, env.TASKS[tid])
            if rnd.free:   # physics check: hold the start pose for 40 steps, report the largest motion of an extra object
                q0 = task.d.qpos.copy()
                for _ in range(40):
                    task.step(task.d.qpos[:6].copy(), 1.0)
                moved = max(float(np.abs(task.d.qpos[a:a + 3] - q0[a:a + 3]).max()) for a in rnd.qadr)
                print(f"{cond} task {tid}: nq={model.nq} largest motion of an extra object in 40 steps = {moved:.4f} m", flush=True)
            row.append(np.concatenate([obs["front"], obs["wrist"]], axis=0))
            task.renderer.close()
        rows.append(np.concatenate(row, axis=1))
    cv2.imwrite(args.preview, np.concatenate(rows, axis=0)[:, :, ::-1])
    sys.exit(0)

import policy as policy_lib  # noqa: E402

os.makedirs(args.out, exist_ok=True)
pol = policy_lib.load_policy("policy:ModelPolicy", ckpt_dir=args.ckpt_dir)
for cond in args.conds.split(","):
    per_task = []
    for tid, instruction in enumerate(env.TASKS):
        model = ta_noise.build_model(env, tid, free=ta_noise.is_free(cond))
        task = env.MultiTask(model, tid)
        task.renderer = mujoco.Renderer(model, height=env.IMG_H, width=env.IMG_W)
        rnd = ta_noise.Randomizer(env, model, cond)
        rng = np.random.default_rng(args.seed)
        n_ok = 0
        for ep in range(args.episodes):
            task.reset(rng)
            rnd.apply(task, np.random.default_rng([args.seed, tid, ep]))
            src_dest_list = task.source_dest_list()
            pol.reset()
            success, stable = False, 0
            for step in range(args.max_steps):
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
        json.dump({"cond": cond, "seed": args.seed, "episodes": args.episodes, "per_task": per_task, "total": tot, "n": n}, f)
    print(f"{cond:<14} " + " ".join(f"{x:>3}" for x in per_task) + f"   {tot}/{n} ({100.0 * tot / n:.1f}%)", flush=True)
