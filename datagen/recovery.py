"""Expert takeover from an arbitrary simulator state (recovery data).

A policy runs first. At a takeover step, RecoveryExpert continues from the current state and finishes the task.
It uses the same segments, targets, yaw rule, gripper ramp and IK as ScriptedExpert (expert v2).
It adds the items below, because the start state is not the home pose with an open gripper:

- "open" before a pick, if the gripper is not open and does not hold the block of the next pick (10 steps, arm holds).
- "raise" before a pick or a carry, if the grasp site is lower than RAISE_BELOW: straight up to RAISE_TO (20 steps).
- If the block of the next pick is already between the fingers and the gripper is closed or closes: no new grasp.
  The plan is close (12 steps, if the last gripper command is not 0), raise (if low), carry, lower, open, retreat.
  The release point is shifted by the offset between the grasp site and the block center.
- A pick is skipped if its block is already at its destination.
- stack_turn (option of ScriptedExpert, 2026-12-03 for RecoveryExpert): for a stack the grasp yaw is the one nearest to the home yaw,
  and the gripper turns during the carry to +90 or -90 degrees from home. If the gripper holds the block and is already more than
  45 degrees from home, the nearer of the two release yaws is used; else the rule of ScriptedExpert (smaller joint-6 angle).
  The offset between the grasp site and a held block turns with the gripper.
"""
import numpy as np

import expert as _expert   # imports gl_select before mujoco
import mujoco
from expert import (SEGMENTS, HOVER_ABOVE_GRASP, HOVER_ABOVE_RELEASE, ScriptedExpert, env, grasp_rotation,
                    rot_z, R_DOWN, site_yaw, slerp, smoothstep)

RAISE_BELOW = 0.12     # raise first if the site is below this height
RAISE_TO = 0.15
N_OPEN, N_RAISE = 10, 20
HOLD_XY, HOLD_Z = 0.03, 0.03   # block center within this distance of the site counts as "between the fingers"
MISSED_GRIP = 0.4              # missed-grasp takeover: a gripper state below this is "closed on nothing" (on a block: 0.70)


class RecoveryExpert(ScriptedExpert):
    def __init__(self, task, move_open=False, **kwargs):
        """move_open: do not hold the arm for the first "open". The gripper opens during the first arm segment (raise or hover)."""
        self.move_open, self.open_left = move_open, 0
        super().__init__(task, **kwargs)

    def situation(self):
        """Describe the current state: gripper opening, and which pick (if any) has its block in the gripper."""
        t = self.task
        grip = t.grip_state()
        site = t.d.site_xpos[t.site].copy()
        held = None
        if grip < 0.9:
            for i, (qadr, _d, _b, _k) in enumerate(self.picks):
                rel = t.d.qpos[qadr:qadr + 3] - site
                if np.hypot(rel[0], rel[1]) < HOLD_XY and abs(rel[2]) < HOLD_Z and 0.5 < grip < 0.9 and t.d.qpos[qadr + 2] > 0.0:
                    held = i
        return grip, site, held

    def _at_dest(self, i):
        qadr, _d, _b, kind = self.picks[i]
        xy, z = env._dest_pos(self.task, kind)
        return bool(env._dest_ok(kind, self.task.d.qpos[qadr:qadr + 3], xy, z))

    def reset(self, last_grip_cmd=None):
        t = self.task
        self.picks = t.source_dest_list()
        self.q_cmd = t.d.qpos[t.arm_qadr].copy()
        grip, site, held = self.situation()
        self.g = float(last_grip_cmd) if last_grip_cmd is not None else (1.0 if grip > 0.9 else 0.0)
        self.log = []
        self.offset = np.zeros(3)
        self.held, self.held_planned = held, False
        self.open_left = 0
        remaining = [i for i in range(len(self.picks)) if not self._at_dest(i) or held == i]
        plan, first = [], True
        low = site[2] < RAISE_BELOW
        for i in remaining:
            if first and held == i:
                plan += ([(i, "close", SEGMENTS[2][1])] if self.g > 0.02 else [])   # finish the grasp before the lift
                plan += ([(i, "raise", N_RAISE)] if low else []) + [(i, n, k) for n, k in SEGMENTS[4:]]
            else:
                if first and (self.g < 0.99 or grip < 0.9):
                    if self.move_open:
                        self.open_left = N_OPEN
                    else:
                        plan.append((i, "pre_open", N_OPEN))
                if first and low:
                    plan.append((i, "raise", N_RAISE))
                plan += [(i, n, k) for n, k in SEGMENTS]
            first = False
        if not remaining and (self.g < 0.99 or grip < 0.9):   # everything is in place, but the gripper is closed
            plan.append((None, "pre_open", N_OPEN))
        self.plan, self.plan_i, self.k = plan, 0, 0
        self.done = len(plan) == 0
        blocks = []   # state of each source block at the takeover (for the analysis of the failure states)
        for qadr, _d, _b, kind in self.picks:
            R = np.zeros(9); mujoco.mju_quat2Mat(R, np.asarray(t.d.qpos[qadr + 3:qadr + 7], dtype=np.float64))
            dxy, _z = env._dest_pos(t, kind)
            blocks.append(dict(z=float(t.d.qpos[qadr + 2]), tilt_deg=float(np.degrees(np.arccos(min(1.0, np.abs(R.reshape(3, 3)[2]).max())))),
                               dest_dist=float(np.hypot(*(t.d.qpos[qadr:qadr + 2] - np.asarray(dxy)[:2])))))
        self.start_info = dict(grip_state=float(grip), site=site.tolist(), held_pick=held, remaining=remaining,
                               plan=[n for _i, n, _k in plan], site_yaw=float(np.arctan2(*[f(site_yaw(self.ik.fk(t.d.qpos[t.arm_qadr])[1])) for f in (np.sin, np.cos)])), blocks=blocks)

    @property
    def n_steps(self):
        return sum(k for _i, _n, k in self.plan)

    def _plan_held_block(self, i, p0, R0):
        """The gripper holds the block of pick i: keep the grasp, record the offset between site and block center."""
        t = self.task
        qadr, _dadr, _bid, kind = self.picks[i]
        self.offset = p0 - t.d.qpos[qadr:qadr + 3]
        self.R_t = rot_z(site_yaw(R0)) @ R_DOWN
        self.offset_yaw = site_yaw(R0)
        self.log.append(dict(block_pos=t.d.qpos[qadr:qadr + 3].tolist(), dest_kind=kind, resumed="holding"))
        self.held_planned = True

    def _start_segment(self):
        t = self.task
        i, name, _n = self.plan[self.plan_i]
        p0, R0 = self.ik.fk(t.d.qpos[t.arm_qadr])
        self.p0, self.R0 = p0, R0
        self.g_t = {"close": 0.0, "open": 1.0, "pre_open": 1.0}.get(name)
        if self.g_t is not None:
            return
        qadr, _dadr, _bid, kind = self.picks[i]
        holding = i == self.held
        if holding and not self.held_planned and name in ("raise", "carry"):
            self._plan_held_block(i, p0, R0)
        if name == "raise":
            if not holding:
                self.R_t = rot_z(site_yaw(R0)) @ R_DOWN
            self.p_t = np.array([p0[0], p0[1], max(RAISE_TO, p0[2])])
        elif name == "hover":
            self.block_pos, block_yaw = self._block_pose(qadr)
            turn = self.stack_turn and kind == "stack_on_yellow"   # the grasp yaw of a stack stays within 45 degrees of home
            self.R_t = grasp_rotation(block_yaw, site_yaw(R0) if self.yaw_rule == "nearest" and not turn else 0.0)
            self.p_hover = self.block_pos + np.array([0.0, 0.0, HOVER_ABOVE_GRASP])
            self.offset = np.zeros(3)
            self.log.append(dict(block_pos=self.block_pos.tolist(), block_yaw=block_yaw, dest_kind=kind))
            self.p_t = self.p_hover
        elif name == "descend":
            self.p_t = self.block_pos
        elif name == "lift":
            self.p_t = self.p_hover
        elif name == "carry":   # read the destination now: the arm can push it during the pick
            offset = self.offset
            if self.stack_turn and kind == "stack_on_yellow":
                cands = [rot_z(sgn * np.pi / 2) @ R_DOWN for sgn in (1.0, -1.0)]
                yaw0 = float(np.arctan2(np.sin(site_yaw(R0)), np.cos(site_yaw(R0))))   # wrapped to [-pi, pi]
                hover = self._release_point(kind) + np.array([0.0, 0.0, HOVER_ABOVE_RELEASE])
                if holding and abs(yaw0) > np.pi / 4:   # the policy turned already: do not turn back through home
                    pick = int(np.argmin([abs(np.arctan2(np.sin(site_yaw(R) - yaw0), np.cos(site_yaw(R) - yaw0))) for R in cands]))
                else:                                   # as ScriptedExpert: the smaller joint-6 angle at the destination hover
                    pick = int(np.argmin([abs(float(self.ik.solve(self.q_cmd.copy(), hover, R)[5])) for R in cands]))
                self.R_t = cands[pick]
                self.log[-1]["release_yaw"] = float(site_yaw(self.R_t))
                if holding:                             # the held block turns with the gripper
                    offset = rot_z(site_yaw(self.R_t) - self.offset_yaw) @ self.offset
            self.p_release = self._release_point(kind) + offset
            self.p_dest_hover = self.p_release + np.array([0.0, 0.0, HOVER_ABOVE_RELEASE])
            self.log[-1]["release_pos"] = self.p_release.tolist()
            self.p_t = self.p_dest_hover
        elif name == "lower":
            self.p_t = self.p_release
        elif name == "retreat":
            self.p_t = self.p_dest_hover

    def act(self):
        if not self.done:
            if self.k == 0:
                self._start_segment()
            _i, _name, n = self.plan[self.plan_i]
            f = smoothstep((self.k + 1) / n)
            if self.g_t is None:
                self.q_cmd = self.ik.solve(self.q_cmd, self.p0 + f * (self.p_t - self.p0), slerp(self.R0, self.R_t, f))
                if self.open_left > 0:   # move_open: the same ramp as "pre_open", but the arm moves
                    self.g += smoothstep((N_OPEN - self.open_left + 1) / N_OPEN) * (1.0 - self.g)
                    self.open_left -= 1
            else:
                self.g += f * (self.g_t - self.g)
            self.k += 1
            if self.k == n:
                self.k, self.plan_i = 0, self.plan_i + 1
                self.done = self.plan_i == len(self.plan)
        return np.concatenate([self.q_cmd, [self.g]]).astype(np.float32)


def rollout_then_takeover(task, policy, expert, renderer, instruction, takeover_step=None, stall_window=10,
                          stall_tol=0.003, stall_min_step=30, max_policy_steps=300, stable_steps=5, settle_steps=10,
                          missed_delay=None, grip_snap=None):
    """Run `policy` from the current reset state. Hand over to `expert` at takeover_step, or (takeover_step=None)
    when the policy stalls: no joint moves more than stall_tol rad in one step for stall_window steps.
    missed_delay (with takeover_step=None): also hand over missed_delay steps after a close command (gripper command
    below 0.5 after an open one), if the gripper does not hold a source block at that step: the gripper is closed on
    nothing (state below MISSED_GRIP), or open again, or no source block is between the fingers.
    The stall test also looks at the gripper state, so a gripper that closes or opens is not a stall.
    grip_snap=(lo, hi): the rollout sends gripper command 0 below lo and 1 above hi and keeps the last value between them.
    Returns a dict. If the policy succeeds before the takeover, there is no expert part (key "expert" is None)."""
    from expert import render_obs
    sdl = task.source_dest_list()
    policy.reset()
    stable, still, prev_q, last_action = 0, 0, None, None
    t_close, grip_bin = None, 1.0
    info = dict(policy_success=False, takeover_step=None, reason=None)
    for t in range(max_policy_steps):
        if takeover_step is None and missed_delay is not None and t_close is not None and t - t_close >= missed_delay:
            grip, site = task.grip_state(), task.d.site_xpos[task.site]
            rel = [task.d.qpos[s[0]:s[0] + 3] - site for s in sdl]
            holds = MISSED_GRIP < grip < 0.9 and any(np.hypot(r[0], r[1]) < HOLD_XY and abs(r[2]) < HOLD_Z for r in rel)
            if not holds:
                info.update(takeover_step=t, reason="missed_grasp", close_step=t_close, grip_at_takeover=float(grip))
                break
            t_close = None   # the gripper holds a source block: wait for the next close command
        if takeover_step is not None and t >= takeover_step:
            info.update(takeover_step=t, reason="random_step")
            break
        if takeover_step is None and t >= stall_min_step and still >= stall_window:
            info.update(takeover_step=t, reason="stall")
            break
        front, wrist = render_obs(task, renderer)
        state = task.state()
        action = np.asarray(policy.act(dict(front=front, wrist=wrist, state=state, instruction=instruction)), dtype=np.float32)
        g = float(np.clip(action[6], 0.0, 1.0))
        if grip_snap is not None:
            grip_bin = 0.0 if g < grip_snap[0] else (1.0 if g > grip_snap[1] else grip_bin)
            g = grip_bin
            action = action.copy()
            action[6] = g
        was_open = last_action is None or float(last_action[6]) >= 0.5
        if g < 0.5 and was_open and t_close is None:
            t_close = t
        task.step(np.clip(action[:6], task.arm_range[:, 0], task.arm_range[:, 1]), g)
        last_action = action
        q = np.append(task.d.qpos[task.arm_qadr], task.grip_state())
        still = still + 1 if prev_q is not None and np.abs(q - prev_q).max() < stall_tol else 0
        prev_q = q
        stable = stable + 1 if env.task_success(task, sdl) else 0
        if stable >= stable_steps:
            info.update(policy_success=True, policy_steps=t + 1, expert=None)
            return info
    else:
        info.update(takeover_step=max_policy_steps, reason="policy_step_limit")

    expert.reset(last_grip_cmd=None if last_action is None else float(np.clip(last_action[6], 0.0, 1.0)))
    info["start"] = expert.start_info
    states, actions, fronts, wrists = [], [], [], []
    stable, first_success = 0, None
    for t in range(expert.n_steps + settle_steps):
        front, wrist = render_obs(task, renderer)
        fronts.append(front)
        wrists.append(wrist)
        states.append(task.state())
        action = expert.act()
        task.step(np.clip(action[:6], task.arm_range[:, 0], task.arm_range[:, 1]), float(np.clip(action[6], 0.0, 1.0)))
        actions.append(action)
        stable = stable + 1 if env.task_success(task, sdl) else 0
        if stable >= stable_steps and first_success is None:
            first_success = t + 1
    info["expert"] = dict(front=np.asarray(fronts, np.uint8), wrist=np.asarray(wrists, np.uint8),
                          state=np.asarray(states, np.float32), action=np.asarray(actions, np.float32),
                          success=bool(stable >= stable_steps and first_success is not None), first_success=first_success,
                          n_plan_steps=expert.n_steps, picks=expert.log)
    return info
