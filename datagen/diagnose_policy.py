"""Classify the failures of a policy checkpoint.

The episode loop equals evaluate_multitask.py (same scenes for the same seed, 500 steps, 5 stable steps).
It reads simulator state for the report only; the policy sees the same observation as in the official evaluation.

Outcome of one episode (first match):
  success            official success criterion
  wrong_object       the policy lifted the other block and did not lift a source block
  no_close           the gripper command never went below 0.5
  missed_far         the gripper closed, no source block was lifted, the site never came within 3 cm of a source block
  missed_near        the gripper closed, no source block was lifted, the site came within 3 cm
  lifted_not_placed  a source block was lifted, but not every source block is at its destination at the end
  placed_not_stable  every source block is at its destination at the end, but the success criterion did not hold for 5 steps

Usage:
  python diagnose_policy.py --ckpt /path/to/data/checkpoints/act_v2_100 --seed 42 --out results/diag_act_v2_100_seed42.json --gpu 0
"""
import argparse, json, os, sys
from multiprocessing import get_context

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUTCOMES = ["success", "wrong_object", "no_close", "missed_far", "missed_near", "lifted_not_placed", "placed_not_stable"]
LIFT = 0.03   # a block counts as lifted if its center rises this far above its start height
NEAR = 0.03


def worker(job):
    tid, a = job
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(a["gpu"])
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if a["cpu"] else str(a["gpu"])   # rendering stays on the EGL device
    import numpy as np, mujoco, torch
    torch.set_num_threads(1)
    from expert import env, render_obs, quat_yaw, site_yaw
    import policy as policy_lib
    task = env.MultiTask(env.build_model_for_task(tid), tid)
    pol = policy_lib.ModelPolicy(ckpt_dir=a["ckpt"])
    if a["replan_every"] is not None:   # the official value is the class attribute replan_every of the model (BaseModel: 1)
        pol.replan_every = a["replan_every"]
    if a["no_model_snap"]:   # test option: switch off the gripper snap that the model applies in predict() (ACTPlus)
        pol.net.grip_snap = False
    if a["chunk_snap"] is not None:   # test option: what a snap inside model.predict() can do (before policy.py averages the chunks)
        K = a["chunk_snap"]
        lo = float((0.0 - pol.action_mean[6]) / pol.action_std[6])   # normalized value of raw gripper command 0
        hi = float((1.0 - pol.action_mean[6]) / pol.action_std[6])   # normalized value of raw gripper command 1
        orig_predict = pol.net.predict

        def predict(batch):
            pred = orig_predict(batch).clone()
            g = pred[..., 6]
            pred[..., 6] = torch.where(g > 0.5 * (lo + hi), torch.full_like(g, hi + K * (hi - lo)), torch.full_like(g, lo - K * (hi - lo)))
            return pred
        pol.net.predict = predict
    ren = mujoco.Renderer(task.m, height=env.IMG_H, width=env.IMG_W)
    rng = np.random.default_rng(a["seed"])
    blocks = {"red": task.cube_qadr, "yellow": task.yellow_qadr}
    rows = []
    for ep in range(a["episodes"]):
        task.reset(rng)
        sdl = task.source_dest_list()
        pol.reset()
        src = [s[0] for s in sdl]
        others = [q for q in blocks.values() if q not in src]
        z0 = {q: float(task.d.qpos[q + 2]) for q in blocks.values()}
        rise = {q: 0.0 for q in blocks.values()}
        near = {q: 9.0 for q in blocks.values()}
        closed, stable, success, steps, min_grip_cmd = False, 0, False, a["max_steps"], 1.0
        first_close = None
        dest_step, lift_step, qhist = [None] * len(src), [None] * len(src), []
        close_events, yaw_at_dest = [], [None] * len(src)   # every close command (at most 60 are kept); site yaw when a block arrives
        n_close, prev_g = 0, 1.0   # number of close commands (open to closed transitions)
        open_events = []   # every open command after a close (at most 60 are kept)
        grip_bin = 1.0   # state of the gripper snap (test option): 1 = open, 0 = closed
        radius = [float(np.hypot(*task.d.qpos[q:q + 2])) for q in src]
        for t in range(a["max_steps"]):
            front, wrist = render_obs(task, ren)
            action = np.asarray(pol.act(dict(front=front, wrist=wrist, state=task.state(), instruction=env.TASKS[tid])), dtype=np.float32)
            g = float(np.clip(action[6], 0.0, 1.0))
            if a["grip_snap"] is not None:   # test option: binary gripper command with hysteresis (close below LO, open above HI)
                lo, hi = a["grip_snap"]
                grip_bin = 0.0 if g < lo else (1.0 if g > hi else grip_bin)
                g = grip_bin
            task.step(np.clip(action[:6], task.arm_range[:, 0], task.arm_range[:, 1]), g)
            min_grip_cmd = min(min_grip_cmd, g)
            if g < 0.5 <= prev_g and len(close_events) < 60:   # pose at this close command, against the nearest source block
                R = task.d.site_xmat[task.site].reshape(3, 3)
                sp = task.d.site_xpos[task.site]
                i = int(np.argmin([np.linalg.norm(task.d.qpos[q:q + 3] - sp) for q in src]))
                rel = sp - task.d.qpos[src[i]:src[i] + 3]
                sy, by = np.degrees(site_yaw(R)), np.degrees(quat_yaw(task.d.qpos[src[i] + 3:src[i] + 7]))
                close_events.append(dict(step=t, pick=i, dz=float(rel[2]), dxy=float(np.hypot(rel[0], rel[1])),
                                         yaw_err_deg=float((sy - by + 45.0) % 90.0 - 45.0), site_yaw_deg=float(sy),
                                         block_yaw_deg=float(by), min_cmd=g))
            elif g < 0.5 and close_events:
                close_events[-1]["min_cmd"] = min(close_events[-1]["min_cmd"], g)
            if prev_g < 0.5 <= g and len(open_events) < 60:   # state at this open command: each source block against its destination
                open_events.append(dict(step=t, block=[dict(dxy=float(np.linalg.norm(task.d.qpos[q:q + 2] - env._dest_pos(task, k)[0])),
                                                             rise=float(task.d.qpos[q + 2]) - z0[q],
                                                             site_dxy=float(np.linalg.norm(task.d.site_xpos[task.site][:2] - task.d.qpos[q:q + 2])),
                                                             site_dz=float(task.d.site_xpos[task.site][2] - task.d.qpos[q + 2]))
                                                        for q, _d, _b, k in sdl]))
            n_close += int(g < 0.5 <= prev_g)
            prev_g = g
            site = task.d.site_xpos[task.site]
            if g < 0.5 and not closed:   # pose at the first close command, against the expert grasp (site at the block center)
                R = task.d.site_xmat[task.site].reshape(3, 3)
                i = int(np.argmin([np.linalg.norm(task.d.qpos[q:q + 3] - site) for q in src]))
                q = src[i]
                rel = site - task.d.qpos[q:q + 3]
                yaw = np.degrees(site_yaw(R) - quat_yaw(task.d.qpos[q + 3:q + 7]))
                first_close = dict(step=t, pick=i, dz=float(rel[2]), dxy=float(np.hypot(rel[0], rel[1])),
                                   yaw_err_deg=float((yaw + 45.0) % 90.0 - 45.0),
                                   tilt_deg=float(np.degrees(np.arccos(np.clip(-R[2, 2], -1.0, 1.0)))),
                                   block_rise=rise[q], grip_state=float(task.grip_state()))
            closed = closed or g < 0.5
            for q in blocks.values():
                rise[q] = max(rise[q], float(task.d.qpos[q + 2]) - z0[q])
                near[q] = min(near[q], float(np.linalg.norm(task.d.qpos[q:q + 3] - site)))
            for i, (q, _d, _b, k) in enumerate(sdl):   # first step at which each source block is lifted / at its destination
                if lift_step[i] is None and rise[q] > LIFT:
                    lift_step[i] = t
                if dest_step[i] is None and env._dest_ok(k, task.d.qpos[q:q + 3], *env._dest_pos(task, k)):
                    dest_step[i] = t
                    yaw_at_dest[i] = float(np.degrees(site_yaw(task.d.site_xmat[task.site].reshape(3, 3))))
            qhist.append(task.d.qpos[task.arm_qadr].copy())
            stable = stable + 1 if env.task_success(task, sdl) else 0
            if stable >= 5:
                success, steps = True, t + 1
                break
        end_motion = float(np.abs(np.diff(np.asarray(qhist[-30:]), axis=0)).max()) if len(qhist) > 1 else 0.0
        at_dest = [bool(env._dest_ok(k, task.d.qpos[q:q + 3], *env._dest_pos(task, k))) for q, _d, _b, k in sdl]
        dest_dist = [float(np.linalg.norm(task.d.qpos[q:q + 2] - env._dest_pos(task, k)[0])) for q, _d, _b, k in sdl]
        final_rise = [float(task.d.qpos[q + 2]) - z0[q] for q in src]
        src_lifted = [rise[q] > LIFT for q in src]
        other_lifted = any(rise[q] > LIFT for q in others)
        if success:
            outcome = "success"
        elif all(at_dest):
            outcome = "placed_not_stable"
        elif any(src_lifted):
            outcome = "lifted_not_placed"
        elif other_lifted:
            outcome = "wrong_object"
        elif not closed:
            outcome = "no_close"
        elif min(near[q] for q in src) > NEAR:
            outcome = "missed_far"
        else:
            outcome = "missed_near"
        rows.append(dict(task=tid, ep=ep, outcome=outcome, success=success, steps=steps, src_radius=radius,
                         src_lifted=src_lifted, other_lifted=other_lifted, at_dest=at_dest, closed=closed,
                         min_grip_cmd=min_grip_cmd, near_src=[near[q] for q in src], near_other=[near[q] for q in others],
                         final_grip=float(task.grip_state()), final_site=site.tolist(), dest_dist=dest_dist, final_rise=final_rise,
                         max_rise=[rise[q] for q in src], first_close=first_close,
                         dest_step=dest_step, lift_step=lift_step, end_motion=end_motion, closes=n_close,
                         close_events=close_events, open_events=open_events, yaw_at_dest=yaw_at_dest))
    ren.close()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--grip-snap", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="test only: send gripper command 0 below LO and 1 above HI, keep the last value between them")
    ap.add_argument("--chunk-snap", type=float, default=None, metavar="K",
                    help="test only: in every predicted chunk set the raw gripper value to -K or 1+K by a threshold at 0.5")
    ap.add_argument("--no-model-snap", action="store_true", help="test only: set grip_snap of the model to False (ACTPlus)")
    ap.add_argument("--cpu", action="store_true", help="run the policy on the CPU (rendering stays on --gpu)")
    ap.add_argument("--replan-every", type=int, default=None, help="override the replan_every attribute of the model (test only)")
    args = ap.parse_args()
    if args.seed == 0:
        raise SystemExit("do not use seed 0")
    a = dict(ckpt=os.path.abspath(args.ckpt), seed=args.seed, episodes=args.episodes, max_steps=args.max_steps, gpu=args.gpu, cpu=args.cpu, grip_snap=args.grip_snap, chunk_snap=args.chunk_snap, no_model_snap=args.no_model_snap,
             replan_every=args.replan_every)
    os.chdir(os.path.join(HERE, "..", "RL_project"))
    sys.path.insert(0, os.getcwd())
    with get_context("spawn").Pool(args.procs) as pool:
        rows = [r for part in pool.map(worker, [(t, a) for t in args.tasks]) for r in part]
    out = args.out if os.path.isabs(args.out) else os.path.join(HERE, args.out)
    json.dump(dict(args=a, rows=rows), open(out, "w"))
    print(f"{'task':>4} " + " ".join(f"{o:>17}" for o in OUTCOMES))
    for t in args.tasks:
        c = [sum(r["task"] == t and r["outcome"] == o for r in rows) for o in OUTCOMES]
        print(f"{t:>4} " + " ".join(f"{n:>17}" for n in c))
    c = [sum(r["outcome"] == o for r in rows) for o in OUTCOMES]
    print(f"{'all':>4} " + " ".join(f"{n:>17}" for n in c))


if __name__ == "__main__":
    main()
