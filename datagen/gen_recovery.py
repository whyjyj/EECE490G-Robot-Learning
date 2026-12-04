"""Generate recovery data: a policy rolls out, expert v2 takes over, and only the expert part is saved.

Layout: OUT/taskXX/episode_NNNN.npz (released keys; T differs per file), OUT/attempts/taskXX_seedSSSS.jsonl (one line per
attempt), OUT/meta.json, OUT/code/. Each saved file holds expert steps only, from the takeover step to the end.
Scene sampling equals evaluate_multitask.py for the same seed. A separate random generator draws the takeover mode and step.

Usage:
  python gen_recovery.py --out /path/to/data/piper_gen/rec_v1 --ckpt RL_project/checkpoint/act_baseline \
      --seeds 5001 5002 --per-seed 50 --max-attempts 150 --procs 20 --gpu 7 --tag rec_v1
"""
import argparse, json, os, shutil, sys, time
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
EXCLUDED = {0, 42, 101, 202, 303, 404, 505, 606, 9001}   # 9001: held-out evaluation seed (2026-12-01)


def worker(job):
    tid, seed, seed_slot, a = job
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(a["gpu"])
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a["gpu"])
    import numpy as np, mujoco, torch
    torch.set_num_threads(1)
    from expert import env
    from recovery import RecoveryExpert, rollout_then_takeover
    import policy as policy_lib
    task = env.MultiTask(env.build_model_for_task(tid), tid)
    ex = RecoveryExpert(task, **a["expert_kwargs"])
    pol = policy_lib.ModelPolicy(ckpt_dir=a["ckpt"])
    if a["replan_every"] is not None:   # rollout with the inference settings of the final student
        pol.replan_every = a["replan_every"]
    if a.get("no_model_snap") and hasattr(pol.net, "grip_snap"):   # ACTPlus: switch the in-model gripper snap off
        pol.net.grip_snap = False
    per_seed = a["per_seed_by_task"].get(str(tid), a["per_seed"])
    ren = mujoco.Renderer(task.m, height=env.IMG_H, width=env.IMG_W)
    rng = np.random.default_rng(seed)                 # scenes: same sequence as evaluate_multitask.py --seed
    trng = np.random.default_rng([seed, tid, 777])    # takeover decisions
    n_pick = 2 if tid == 4 else 1
    side = os.path.join(a["out"], "attempts", f"task{tid:02d}_seed{seed}.jsonl")
    names = {task.cube_qadr: "red", task.yellow_qadr: "yellow"}
    n_ok, k = 0, 0
    with open(side, "w") as f:
        while n_ok < per_seed and k < a["max_attempts"]:
            task.reset(rng)
            sdl = task.source_dest_list()
            q = task.d.qpos
            row = dict(task=tid, seed=seed, reset_idx=k, tag=a["tag"], src=[names[s[0]] for s in sdl],
                       src_radius=[float(np.hypot(*q[s[0]:s[0] + 2])) for s in sdl])
            u = trng.uniform()
            mode = "missed_grasp" if u < a["p_missed"] else ("stall" if u < a["p_missed"] + a["p_stall"] else "random_step")
            step = int(trng.integers(15, 170 * n_pick)) if mode == "random_step" else None
            delay = int(trng.integers(3, 31)) if mode == "missed_grasp" else None   # a stall also ends a missed_grasp attempt
            res = rollout_then_takeover(task, pol, ex, ren, env.TASKS[tid], takeover_step=step, max_policy_steps=300 * n_pick,
                                        missed_delay=delay, grip_snap=a["grip_snap"], stall_window=a["stall_window"])
            row.update(mode=mode, policy_success=res["policy_success"], takeover_step=res["takeover_step"], reason=res["reason"], episode=None)
            if res.get("expert") is not None:
                e = res["expert"]
                row.update(start=res["start"], expert_success=e["success"], steps=len(e["action"]), plan_steps=e["n_plan_steps"])
                if e["success"] and len(e["action"]) >= a["min_steps"]:
                    ep = seed_slot * per_seed + n_ok
                    rel = f"task{tid:02d}/episode_{ep:04d}.npz"
                    tmp = os.path.join(a["out"], f"task{tid:02d}", f".tmp_{ep:04d}.npz")
                    np.savez_compressed(tmp, front=e["front"], wrist=e["wrist"], state=e["state"], action=e["action"],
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
    ap.add_argument("--ckpt", required=True, help="checkpoint directory of the rollout policy")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--per-seed", type=int, default=50)
    ap.add_argument("--max-attempts", type=int, default=150)
    ap.add_argument("--p-stall", type=float, default=0.5, help="share of attempts that wait for a stall; the others use a random step")
    ap.add_argument("--p-missed", type=float, default=0.0,
                    help="share of attempts that hand over 3-30 steps after a close command, if the gripper holds no source block then")
    ap.add_argument("--stall-window", type=int, default=10,
                    help="steps without motion that count as a stall (the expert holds the arm for 12 steps while the gripper closes)")
    ap.add_argument("--replan-every", type=int, default=None, help="replan_every of the rollout policy (default: the model attribute)")
    ap.add_argument("--grip-snap", type=float, nargs=2, default=None, metavar=("LO", "HI"), help="gripper snap of the rollout policy")
    ap.add_argument("--no-model-snap", action="store_true", help="switch off the in-model gripper snap of an ACTPlus rollout policy")
    ap.add_argument("--per-seed-by-task", default="{}", help='JSON, for example {"4": 30, "7": 30}: episodes per seed for these tasks')
    ap.add_argument("--min-steps", type=int, default=60, help="do not save a segment shorter than this (train.py chunk size is 50)")
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--gpu", type=int, default=7)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--expert-kwargs", default='{"rot_weight": 0.03}')
    a = vars(ap.parse_args())
    a["expert_kwargs"] = json.loads(a["expert_kwargs"])
    a["per_seed_by_task"] = json.loads(a["per_seed_by_task"])
    a["ckpt"] = os.path.abspath(a["ckpt"])
    if set(a["seeds"]) & EXCLUDED:
        raise SystemExit(f"excluded seeds requested: {sorted(set(a['seeds']) & EXCLUDED)}")
    if os.path.exists(os.path.join(a["out"], "meta.json")):
        raise SystemExit(f"{a['out']} already holds a dataset. Use a new directory.")
    for t in a["tasks"]:
        os.makedirs(os.path.join(a["out"], f"task{t:02d}"), exist_ok=True)
    os.makedirs(os.path.join(a["out"], "attempts"), exist_ok=True)
    os.makedirs(os.path.join(a["out"], "code"), exist_ok=True)
    for fn in ("expert.py", "recovery.py", "gen_recovery.py"):
        shutil.copy(os.path.join(HERE, fn), os.path.join(a["out"], "code", fn))
    json.dump(dict(a, started=time.strftime("%Y-%m-%d %H:%M:%S")), open(os.path.join(a["out"], "meta.json"), "w"), indent=1)
    jobs = [(t, s, si, a) for t in a["tasks"] for si, s in enumerate(a["seeds"])]
    t0 = time.time()
    with get_context("spawn").Pool(a["procs"]) as p:
        for tid, seed, n_ok, k in p.imap_unordered(worker, jobs):
            print(f"task {tid} seed {seed}: saved {n_ok} of {k} attempts  ({time.time() - t0:.0f}s)", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
