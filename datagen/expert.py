"""Scripted IK expert for the Piper pick-and-place tasks.

This is a re-implementation of the expert that made the released demonstrations.
The released script is not available. The timeline, the Cartesian targets, and the
gripper ramp below were measured from the released action arrays:

- One pick has 8 segments with fixed lengths (187 steps in total).
- A motion segment interpolates the grasp-site pose from the *measured* pose at the
  segment start to the target pose, with smoothstep(s), s = (k + 1) / N.
- The gripper points straight down. Its yaw equals the block yaw modulo 90 degrees,
  wrapped to [-45, 45) degrees.
- Every step solves IK from the previous command. The result is clipped to the joint range.
- The gripper command follows g += smoothstep(s) * (target - g) in the hold segments.

The IK solver itself is not identical to the released one (see STATUS.md).
"""
import os
import sys

PROJ = os.environ.get("PIPER_PROJ", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "RL_project"))
if PROJ not in sys.path:
    sys.path.insert(0, PROJ)

import gl_select  # noqa: F401,E402  (must come before mujoco)
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import env  # noqa: E402

# (name, number of control steps). Order is fixed.
SEGMENTS = (
    ("hover", 40),      # move above the block
    ("descend", 25),    # go down to the block center
    ("close", 12),      # hold, close the gripper
    ("lift", 25),       # go back up to the hover point
    ("carry", 35),      # move above the destination
    ("lower", 20),      # go down to the release point
    ("open", 10),       # hold, open the gripper
    ("retreat", 20),    # go back up above the destination
)
STEPS_PER_PICK = sum(n for _, n in SEGMENTS)   # 187

HOVER_ABOVE_GRASP = 0.12      # hover z = block center z + this
RELEASE_CLEARANCE = 0.03      # release z = resting block center z at the destination + this
HOVER_ABOVE_RELEASE = 0.09    # destination hover z = release z + this

R_DOWN = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])   # site z axis points to -z


def smoothstep(s):
    return 3.0 * s * s - 2.0 * s ** 3


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def mat_to_quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).reshape(9))
    return q


def slerp(R0, R1, s):
    q0, q1 = mat_to_quat(R0), mat_to_quat(R1)
    if q0 @ q1 < 0:
        q1 = -q1
    th = np.arccos(np.clip(q0 @ q1, -1.0, 1.0))
    if th < 1e-6:
        q = (1 - s) * q0 + s * q1
    else:
        q = (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)
    q /= np.linalg.norm(q)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def quat_yaw(quat):
    """Yaw of a body from its (w, x, y, z) quaternion: heading of the body x axis."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, dtype=np.float64))
    return float(np.arctan2(R[3], R[0]))


def site_yaw(R):
    """Yaw of the site relative to R_DOWN (0 at the home pose): heading of the site x axis minus 180 degrees."""
    return float(np.arctan2(R[1, 0], R[0, 0]) - np.pi)


def grasp_rotation(block_yaw, current_yaw=0.0):
    """Straight-down site rotation. The finger axis is aligned with the block yaw modulo 90 degrees;
    of the equivalent yaws, the one nearest to the current site yaw is used (released behaviour:
    within +-45 degrees of the home yaw for the first pick, nearest to the previous grasp yaw for the second)."""
    y = current_yaw + (block_yaw - current_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return rot_z(y) @ R_DOWN


class IKSolver:
    """Damped least-squares IK on the grasp site. It uses its own MjData, never the simulation data."""

    def __init__(self, task, method="dls", damping=1e-2, max_iters=100, tol=1e-10, rot_weight=1.0, lm=1e-5):
        # method "dls": expert v1. method "bounded": expert v2 (see _solve_bounded).
        self.method, self.rot_weight, self.lm = method, rot_weight, lm
        self.m = task.m
        self.d = mujoco.MjData(task.m)
        self.site = task.site
        self.qadr, self.dadr = task.arm_qadr, task.arm_dadr
        self.lo, self.hi = task.arm_range[:, 0].copy(), task.arm_range[:, 1].copy()
        self.damping, self.max_iters, self.tol = damping, max_iters, tol
        self._jp = np.zeros((3, task.m.nv))
        self._jr = np.zeros((3, task.m.nv))

    def fk(self, q):
        d = self.d
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    def pose_error(self, q, p_t, quat_t):
        p, R = self.fk(q)
        qn, qe, er = np.zeros(4), np.zeros(4), np.zeros(3)
        mujoco.mju_negQuat(qn, mat_to_quat(R))
        mujoco.mju_mulQuat(qe, quat_t, qn)
        mujoco.mju_quat2Vel(er, qe, 1.0)
        return np.concatenate([p_t - p, er])

    def solve(self, q0, p_t, R_t):
        return self._solve_bounded(q0, p_t, R_t) if self.method == "bounded" else self._solve_dls(q0, p_t, R_t)

    def _solve_dls(self, q0, p_t, R_t):
        """Damped least squares with a clip to the joint range after every iteration (expert v1)."""
        q = np.array(q0, dtype=np.float64)
        quat_t = mat_to_quat(R_t)
        eye = self.damping * np.eye(6)
        for _ in range(self.max_iters):
            e = self.pose_error(q, p_t, quat_t)
            e[3:] *= self.rot_weight
            mujoco.mj_jacSite(self.m, self.d, self._jp, self._jr, self.site)
            J = np.vstack([self._jp[:, self.dadr], self.rot_weight * self._jr[:, self.dadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + eye, e)
            q_new = np.clip(q + dq, self.lo, self.hi)
            moved = np.abs(q_new - q).max()
            q = q_new
            if moved < self.tol:
                break
        return q

    def _solve_bounded(self, q0, p_t, R_t):
        """Minimize |position error|^2 + rot_weight^2 |rotation error|^2 inside the joint range (expert v2).

        Levenberg-Marquardt steps on the joints that are not held at a limit, with a step-halving line search.
        A reachable pose is solved exactly. For an unreachable pose and a small rot_weight, the site position
        stays on target and the orientation takes the error.
        """
        w = self.rot_weight
        q = np.array(q0, dtype=np.float64)
        quat_t = mat_to_quat(R_t)

        def werr(qq):
            e = self.pose_error(qq, p_t, quat_t)
            e[3:] *= w
            return e

        e = werr(q)
        cost = e @ e
        for _ in range(self.max_iters):
            self.fk(q)
            mujoco.mj_jacSite(self.m, self.d, self._jp, self._jr, self.site)
            J = np.vstack([self._jp[:, self.dadr], w * self._jr[:, self.dadr]])
            g = J.T @ e   # descent direction of the cost in joint space
            free = ~(((q <= self.lo + 1e-9) & (g < 0)) | ((q >= self.hi - 1e-9) & (g > 0)))
            Jf = J[:, free]
            dq = np.zeros(6)
            dq[free] = np.linalg.solve(Jf.T @ Jf + self.lm * np.eye(int(free.sum())), Jf.T @ e)
            step, improved = 1.0, False
            for _ls in range(8):
                q_new = np.clip(q + step * dq, self.lo, self.hi)
                e_new = werr(q_new)
                if e_new @ e_new <= cost:
                    improved = True
                    break
                step *= 0.5
            if not improved:
                break
            moved = np.abs(q_new - q).max()
            q, e, cost = q_new, e_new, e_new @ e_new
            if moved < self.tol:
                break
        return q


class ScriptedExpert:
    """Call reset() after task.reset(rng), then act() once per control step."""

    def __init__(self, task, yaw_rule="nearest", stack_turn=False, **ik_kwargs):
        """yaw_rule "nearest" (released behaviour, expert v1 and v2): of the equivalent grasp yaws, take the one nearest
        to the current gripper yaw. "pose": take the one nearest to the home yaw, always inside [-45, 45] degrees.
        The two rules differ only at the second pick of task 4, where the gripper comes from the first grasp yaw."""
        # stack_turn (t9 rule, 2026-12-01): for a stack, the gripper turns during the carry to a yaw of +90 or -90 degrees from home
        # (the sign with the smaller joint-6 angle), while every grasp and lift yaw is within 45 degrees of home. A policy that sees
        # one frame can then tell "lift near the yellow block" from "release on the yellow block" by the arm state and both cameras.
        if yaw_rule not in ("nearest", "pose"):
            raise ValueError(f"unknown yaw_rule {yaw_rule!r}")
        self.task = task
        self.yaw_rule = yaw_rule
        self.stack_turn = stack_turn
        self.ik = IKSolver(task, **ik_kwargs)

    # ---- privileged scene readout -------------------------------------------------
    def _block_pose(self, qadr):
        qpos = self.task.d.qpos
        return qpos[qadr:qadr + 3].copy(), quat_yaw(qpos[qadr + 3:qadr + 7])

    def _release_point(self, kind):
        t = self.task
        xy, _ = env._dest_pos(t, kind)
        if kind == "basket":
            z = env.BASKET_T + env.CUBE_HALF
        elif kind == "plate":
            z = env.PLATE_T + env.CUBE_HALF
        else:  # stack_on_yellow
            z = float(t.d.qpos[t.yellow_qadr + 2]) + 2 * env.CUBE_HALF
        return np.array([xy[0], xy[1], z + RELEASE_CLEARANCE])

    # ---- episode control ------------------------------------------------------------
    def reset(self):
        t = self.task
        self.picks = t.source_dest_list()
        self.pick_i, self.seg_i, self.k = 0, 0, 0
        self.q_cmd = t.d.qpos[t.arm_qadr].copy()
        self.g = 1.0
        self.done = False
        self.log = []   # one dict per pick: block pose and targets, for the sidecar file

    def _start_segment(self):
        t = self.task
        name, _ = SEGMENTS[self.seg_i]
        qadr, _dadr, _bid, kind = self.picks[self.pick_i]
        p0, R0 = self.ik.fk(t.d.qpos[t.arm_qadr])   # measured pose, not the last command
        if name == "hover":   # plan the pick from the current block pose
            self.block_pos, block_yaw = self._block_pose(qadr)
            self.R_t = grasp_rotation(block_yaw, site_yaw(R0) if self.yaw_rule == "nearest" else 0.0)
            self.p_hover = self.block_pos + np.array([0.0, 0.0, HOVER_ABOVE_GRASP])
            self.log.append(dict(block_pos=self.block_pos.tolist(), block_yaw=block_yaw, dest_kind=kind))
        if name == "carry":   # read the destination now: the arm can push it during the pick
            self.p_release = self._release_point(kind)
            self.p_dest_hover = self.p_release + np.array([0.0, 0.0, HOVER_ABOVE_RELEASE])
            self.log[-1]["release_pos"] = self.p_release.tolist()
            if self.stack_turn and kind == "stack_on_yellow":
                # release yaw = +90 or -90 degrees from home (every grasp and lift yaw is within 45 degrees of home);
                # of the two, take the one with the smaller joint-6 angle at the destination hover (margin to the +-180 degree limit)
                cands = [rot_z(sgn * np.pi / 2) @ R_DOWN for sgn in (1.0, -1.0)]
                j6 = [abs(float(self.ik.solve(self.q_cmd.copy(), self.p_dest_hover, R)[5])) for R in cands]
                self.R_t = cands[int(np.argmin(j6))]
                self.log[-1]["release_yaw"] = float(site_yaw(self.R_t))
        self.p_t = {"hover": self.p_hover, "descend": self.block_pos, "lift": self.p_hover}.get(name)
        if self.p_t is None and name in ("carry", "retreat"):
            self.p_t = self.p_dest_hover
        if name == "lower":
            self.p_t = self.p_release
        self.g_t = {"close": 0.0, "open": 1.0}.get(name)
        self.p0, self.R0 = p0, R0

    def act(self):
        if not self.done:
            if self.k == 0:
                self._start_segment()
            name, n = SEGMENTS[self.seg_i]
            f = smoothstep((self.k + 1) / n)
            if self.g_t is None:
                self.q_cmd = self.ik.solve(self.q_cmd, self.p0 + f * (self.p_t - self.p0), slerp(self.R0, self.R_t, f))
            else:
                self.g += f * (self.g_t - self.g)
            self.k += 1
            if self.k == n:
                self.k, self.seg_i = 0, self.seg_i + 1
                if self.seg_i == len(SEGMENTS):
                    self.seg_i, self.pick_i = 0, self.pick_i + 1
                    self.done = self.pick_i == len(self.picks)
        return np.concatenate([self.q_cmd, [self.g]]).astype(np.float32)

    @property
    def n_steps(self):
        return STEPS_PER_PICK * len(self.picks)


def render_obs(task, renderer):
    renderer.update_scene(task.d, camera="front_cam")
    front = renderer.render().copy()
    renderer.update_scene(task.d, camera="wrist_cam")
    wrist = renderer.render().copy()
    return front, wrist


def run_episode(task, expert, renderer=None, stable_steps=5, extra_steps=0):
    """Run the expert on the current scene (call task.reset(rng) first).

    The control loop is the same as evaluate_multitask.run_episode, but it does not stop at success:
    it runs the full timeline, like the released demonstrations.
    Returns a dict with state/action (and front/wrist if a renderer is given) and the success information.
    """
    expert.reset()
    sdl = task.source_dest_list()
    states, actions, fronts, wrists = [], [], [], []
    stable, first_success = 0, None
    src_zmax = [float(task.d.qpos[s[0] + 2]) for s in sdl]
    src_z0 = list(src_zmax)
    for t in range(expert.n_steps + extra_steps):
        if renderer is not None:
            front, wrist = render_obs(task, renderer)
            fronts.append(front)
            wrists.append(wrist)
        states.append(task.state())
        action = expert.act()
        arm = np.clip(action[:6], task.arm_range[:, 0], task.arm_range[:, 1])
        task.step(arm, float(np.clip(action[6], 0.0, 1.0)))
        actions.append(action)
        for i, s in enumerate(sdl):
            src_zmax[i] = max(src_zmax[i], float(task.d.qpos[s[0] + 2]))
        stable = stable + 1 if env.task_success(task, sdl) else 0
        if stable >= stable_steps and first_success is None:
            first_success = t + 1   # number of steps the evaluation harness would have run
    out = dict(state=np.asarray(states, np.float32), action=np.asarray(actions, np.float32),
               success_at_end=bool(stable >= stable_steps), first_success=first_success, picks=expert.log,
               lifted=[bool(a - b > 0.03) for a, b in zip(src_zmax, src_z0)])
    if renderer is not None:
        out["front"], out["wrist"] = np.asarray(fronts, np.uint8), np.asarray(wrists, np.uint8)
    return out
