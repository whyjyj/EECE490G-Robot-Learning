"""Scene variations like the examples of the TA notice "Evaluation Environment Notice" (2026-12-10): extra objects on the
table (sphere, cylinder, box in colours that are not the task colours), another light level / light direction / light
colour, and another pose of the front camera. Used by the test tools/ta_like.py and by datagen/gen_data.py --dr.
No file of the fixed code changes: the model is built from a temporary scene file that includes scene.xml, and the other
values are fields of the compiled MjModel.
"""
import os

import mujoco
import numpy as np

# (type, size) of the 6 extra bodies; a random subset is on the table in each episode, the others are parked far away.
SHAPES = [("sphere", [0.020]), ("cylinder", [0.018, 0.022]), ("box", [0.018, 0.025, 0.015]),
          ("sphere", [0.025]), ("cylinder", [0.022, 0.030]), ("box", [0.022, 0.022, 0.022]),
          # held-out bodies: not in any training batch, only in the test levels with pool="new"
          ("ellipsoid", [0.030, 0.020, 0.016]), ("box", [0.012, 0.012, 0.035]), ("sphere", [0.030]), ("cylinder", [0.030, 0.008])]
TRAIN_IDX, NEW_IDX = [0, 1, 2, 3, 4, 5], [6, 7, 8, 9]
COLORS = [[0.15, 0.30, 0.90], [0.60, 0.60, 0.62], [0.92, 0.92, 0.92], [0.08, 0.08, 0.08], [0.55, 0.20, 0.70],
          [0.10, 0.75, 0.80], [0.95, 0.50, 0.10], [0.95, 0.50, 0.70], [0.45, 0.28, 0.12]]
NEW_COLORS = [[0.05, 0.10, 0.45], [0.85, 0.10, 0.55], [0.00, 0.45, 0.50], [0.85, 0.78, 0.65], [0.35, 0.38, 0.42], [0.60, 0.85, 0.95]]
TASK_COLORS = [[0.9, 0.1, 0.1], [0.95, 0.80, 0.10], [0.10, 0.55, 0.25], [0.72, 0.58, 0.36]]   # red, yellow, plate, basket
PARK = [0.3, 3.0]

# k = number of extra objects (inclusive range); near = probability that an object is put next
# to a block; light = range of the factor on all lights; tilt = largest angle of the main light from the vertical (deg);
# tint = largest loss of one colour channel of the light; cam = largest shift of the front camera (m); aim = largest
# shift of its target point (m); fov = largest change of its vertical field of view (deg); wrist = (shift m, tilt deg)
# of the wrist camera; floor = largest loss of one colour channel of the floor.
# free = the extra objects are free bodies with mass and collision (the gripper can push them), like the blocks.
LEVELS = {
    "clean": {},
    "distract": dict(k=(2, 3), near=0.5),
    "distract_free": dict(k=(2, 3), near=0.5, free=True),
    "distract_touch": dict(k=(2, 3), near=1.0, free=True),
    "light": dict(light=(0.6, 1.35), tilt=30.0, tint=0.10),
    "camera": dict(cam=0.04, aim=0.03, fov=3.0, wrist=(0.002, 1.5)),
    "ta": dict(k=(0, 3), near=0.5, free=True, light=(0.6, 1.35), tilt=30.0, tint=0.10, cam=0.04, aim=0.03, fov=3.0, wrist=(0.002, 1.5)),
    "ta_hard": dict(k=(2, 4), near=0.6, free=True, light=(0.45, 1.5), tilt=45.0, tint=0.25, cam=0.07, aim=0.05, fov=5.0,
                    wrist=(0.003, 2.0), floor=0.25),
    # levels with the held-out bodies and colours (test only)
    "distract_new": dict(k=(2, 3), near=1.0, free=True, pool="new"),
    "ta_new": dict(k=(1, 3), near=0.5, free=True, pool="new", light=(0.6, 1.35), tilt=30.0, tint=0.10, cam=0.04, aim=0.03, fov=3.0,
                   wrist=(0.002, 1.5)),
    # training level of batch v7_dr: always 1-4 objects, more of them next to a block, a random colour for each
    "ta_train2": dict(k=(1, 4), near=0.65, free=True, rand_color=True, light=(0.5, 1.45), tilt=40.0, tint=0.20, cam=0.06,
                      aim=0.04, fov=4.0, wrist=(0.003, 2.0), floor=0.15),
    "ta_train": dict(k=(0, 4), near=0.5, free=True, light=(0.5, 1.45), tilt=40.0, tint=0.20, cam=0.06, aim=0.04, fov=4.0,
                     wrist=(0.003, 2.0), floor=0.15),
    # stress levels (test only, outside the ranges of every training batch)
    # colours of the task objects (red, yellow, plate green, basket brown) on the extra objects, all next to a block
    "distract_taskcol": dict(k=(2, 3), near=1.0, free=True, colors="task"),
    "distract_many": dict(k=(5, 6), near=0.6, free=True),
    "light_ext": dict(light=(0.3, 1.8), tilt=60.0, tint=0.30),
    "camera_ext": dict(cam=0.08, aim=0.06, fov=6.0, wrist=(0.004, 3.0)),
    "ta_many": dict(k=(4, 6), near=0.6, free=True, light=(0.6, 1.35), tilt=30.0, tint=0.10, cam=0.04, aim=0.03, fov=3.0,
                    wrist=(0.002, 1.5)),
}


def _half_height(gtype, size):
    return size[0] if gtype == "sphere" else size[-1]


def _radius(gtype, size):
    if gtype == "box":
        return float(np.hypot(size[0], size[1]))
    return float(max(size[0], size[1])) if gtype == "ellipsoid" else float(size[0])


class _SpecProxy:
    """The MjSpec of env.build_model; compile() first adds the free extra bodies and their part of the home key."""

    def __init__(self, spec):
        self._spec = spec

    def __getattr__(self, name):
        return getattr(self._spec, name)

    def compile(self):
        spec = self._spec
        types = {"sphere": mujoco.mjtGeom.mjGEOM_SPHERE, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER, "box": mujoco.mjtGeom.mjGEOM_BOX,
                 "ellipsoid": mujoco.mjtGeom.mjGEOM_ELLIPSOID}
        extra = []
        for i, (gtype, size) in enumerate(SHAPES):
            pos = [PARK[0], PARK[1] + 0.15 * i, _half_height(gtype, size)]
            body = spec.worldbody.add_body(name=f"tadis_{i}", pos=pos)
            body.add_freejoint(name=f"tadis_j{i}")
            body.add_geom(name=f"tadis_g{i}", type=types[gtype], size=list(size) + [0.0] * (3 - len(size)),
                          rgba=[0.5, 0.5, 0.5, 1], mass=0.03, friction=[1.0, 0.005, 0.0001])
            extra.append(pos + [1, 0, 0, 0])
        key = spec.key("home")
        if key is not None:
            key.qpos = np.concatenate([key.qpos] + extra)
        return spec.compile()


def build_model(env, tid, free=False):
    """env.build_model_for_task(tid) with the 6 extra bodies in the scene, parked far from the table and invisible.
    free=False: static bodies with no collision (only the picture changes). free=True: free bodies with collision.
    The parked bodies change the automatic model statistics (extent 2.0 -> 4.8, so the near clip plane of the renderer
    moves from 2 cm to 4.8 cm and cuts the gripper in the wrist image); the statistics of the official model are put back."""
    m = _build(env, tid, free)
    ref = env.build_model_for_task(tid)
    m.stat.extent, m.stat.meansize = ref.stat.extent, ref.stat.meansize
    m.stat.meanmass, m.stat.meaninertia = ref.stat.meanmass, ref.stat.meaninertia
    m.stat.center[:] = ref.stat.center
    for i in range(len(SHAPES)):
        m.geom_rgba[m.geom(f"tadis_g{i}").id, 3] = 0.0
    return m


def _build(env, tid, free):
    if free:
        orig = mujoco.MjSpec.from_file
        mujoco.MjSpec.from_file = staticmethod(lambda path: _SpecProxy(orig(path)))
        try:
            return env.build_model_for_task(tid)
        finally:
            mujoco.MjSpec.from_file = orig
    bodies = []
    for i, (gtype, size) in enumerate(SHAPES):
        bodies.append(f'    <body name="tadis_{i}" pos="{PARK[0]} {PARK[1] + 0.15 * i} {_half_height(gtype, size)}">\n'
                      f'      <geom name="tadis_g{i}" type="{gtype}" size="{" ".join(str(x) for x in size)}" '
                      f'rgba="0.5 0.5 0.5 1" contype="0" conaffinity="0"/>\n    </body>')
    xml = ('<mujoco model="piper_scene_ta">\n  <include file="scene.xml"/>\n  <worldbody>\n' + "\n".join(bodies)
           + "\n  </worldbody>\n</mujoco>\n")
    path = env.SCENE.replace(".xml", f"_ta_{os.getpid()}.xml")
    with open(path, "w", newline="\n") as f:
        f.write(xml)
    orig = env.SCENE
    env.SCENE = path
    try:
        return env.build_model_for_task(tid)
    finally:
        env.SCENE = orig
        os.remove(path)


def is_free(level):
    return bool(LEVELS[level].get("free"))


def _unit(rng, dim=3):
    v = rng.normal(size=dim)
    return v / np.linalg.norm(v)


class Randomizer:
    """Per-episode random changes of one MjModel built by build_model(). Call apply(task, rng) after task.reset()."""

    def __init__(self, env, m, level):
        self.env, self.m, self.p = env, m, LEVELS[level]
        self.front, self.wrist = m.camera("front_cam").id, m.camera("wrist_cam").id
        self.ws = m.body("workspace").id
        self.bodies = [m.body(f"tadis_{i}").id for i in range(len(SHAPES))]
        self.geoms = [m.geom(f"tadis_g{i}").id for i in range(len(SHAPES))]
        self.free = m.body_jntnum[self.bodies[0]] > 0
        self.qadr = [int(m.jnt_qposadr[m.body_jntadr[b]]) for b in self.bodies] if self.free else None
        self.floor_mat = m.material("groundplane").id
        self.main_lights = [i for i in range(m.nlight) if m.light(i).name == ""]
        self.nom = dict(cam_pos=m.cam_pos.copy(), cam_quat=m.cam_quat.copy(), cam_fovy=m.cam_fovy.copy(),
                        body_pos=m.body_pos.copy(), light_diffuse=m.light_diffuse.copy(),
                        light_ambient=m.light_ambient.copy(), light_dir=m.light_dir.copy(),
                        head_diffuse=np.array(m.vis.headlight.diffuse), head_ambient=np.array(m.vis.headlight.ambient),
                        mat_rgba=m.mat_rgba.copy())

    def apply(self, task, rng):
        m, p, nom = self.m, self.p, self.nom
        m.cam_pos[:], m.cam_quat[:], m.cam_fovy[:] = nom["cam_pos"], nom["cam_quat"], nom["cam_fovy"]
        m.body_pos[:] = nom["body_pos"]
        m.light_diffuse[:], m.light_ambient[:], m.light_dir[:] = nom["light_diffuse"], nom["light_ambient"], nom["light_dir"]
        m.vis.headlight.diffuse, m.vis.headlight.ambient = nom["head_diffuse"], nom["head_ambient"]
        m.mat_rgba[:] = nom["mat_rgba"]
        for g in self.geoms:          # all extra bodies are invisible; _place() shows the ones on the table
            m.geom_rgba[g, 3] = 0.0
        rec = {}
        if "light" in p:
            f = rng.uniform(*p["light"]) * (1.0 - rng.uniform(0.0, p.get("tint", 0.0), 3))
            m.light_diffuse[:] = np.clip(nom["light_diffuse"] * f, 0, 1)
            m.light_ambient[:] = np.clip(nom["light_ambient"] * f, 0, 1)
            m.vis.headlight.diffuse = np.clip(nom["head_diffuse"] * f, 0, 1)
            m.vis.headlight.ambient = np.clip(nom["head_ambient"] * f, 0, 1)
            a, az = np.deg2rad(rng.uniform(0.0, p.get("tilt", 0.0))), rng.uniform(0, 2 * np.pi)
            for i in self.main_lights:
                m.light_dir[i] = [np.sin(a) * np.cos(az), np.sin(a) * np.sin(az), -np.cos(a)]
            rec.update(light=[round(float(x), 3) for x in f], tilt=round(float(np.rad2deg(a)), 1))
        if "floor" in p:
            m.mat_rgba[self.floor_mat, :3] = nom["mat_rgba"][self.floor_mat, :3] * (1.0 - rng.uniform(0.0, p["floor"], 3))
        if "cam" in p:
            shift = rng.uniform(0.0, p["cam"]) * _unit(rng)
            aim = rng.uniform(0.0, p.get("aim", 0.0)) * _unit(rng, 2)
            dfov = rng.uniform(-p.get("fov", 0.0), p.get("fov", 0.0))
            m.cam_pos[self.front] = nom["cam_pos"][self.front] + shift
            m.body_pos[self.ws, :2] = nom["body_pos"][self.ws, :2] + aim
            m.cam_fovy[self.front] = nom["cam_fovy"][self.front] + dfov
            rec.update(cam=[round(float(x), 3) for x in shift], aim=[round(float(x), 3) for x in aim], fov=round(float(dfov), 2))
        if "wrist" in p:
            m.cam_pos[self.wrist] = nom["cam_pos"][self.wrist] + rng.uniform(0.0, p["wrist"][0]) * _unit(rng)
            dq, q = np.zeros(4), np.zeros(4)
            mujoco.mju_axisAngle2Quat(dq, _unit(rng), np.deg2rad(rng.uniform(0.0, p["wrist"][1])))
            mujoco.mju_mulQuat(q, nom["cam_quat"][self.wrist], dq)
            m.cam_quat[self.wrist] = q
        if "k" in p:
            rec["objects"] = self._place(task, rng)
        mujoco.mj_forward(m, task.d)
        return rec

    def _place(self, task, rng):
        env, m, p = self.env, self.m, self.p
        k = int(rng.integers(p["k"][0], p["k"][1] + 1))
        pool = NEW_IDX if p.get("pool") == "new" else TRAIN_IDX
        colors = NEW_COLORS if p.get("pool") == "new" else COLORS
        if p.get("colors") == "task":
            colors = TASK_COLORS
        chosen = [pool[int(i)] for i in rng.permutation(len(pool))[:k]]
        cubes = [task.d.qpos[task.cube_qadr:task.cube_qadr + 2].copy(), task.d.qpos[task.yellow_qadr:task.yellow_qadr + 2].copy()]
        cube_r = float(np.hypot(env.CUBE_HALF, env.CUBE_HALF))
        placed, out = [], []
        for i in chosen:
            gtype, size = SHAPES[i]
            r = _radius(gtype, size)
            dmin = cube_r + r + 0.004            # next to a block, no overlap for any yaw of the block
            xy = None
            for _ in range(300):
                if rng.uniform() < p.get("near", 0.0):
                    c = cubes[int(rng.integers(2))]
                    ang, dist = rng.uniform(0, 2 * np.pi), rng.uniform(dmin, dmin + 0.03)
                    cand = c + dist * np.array([np.cos(ang), np.sin(ang)])
                else:
                    cand = np.array([rng.uniform(0.14, 0.46), rng.uniform(-0.34, 0.34)])
                if not (0.12 <= cand[0] <= 0.48 and -0.36 <= cand[1] <= 0.36):
                    continue
                if task.basket_xy is not None and abs(cand[0] - task.basket_xy[0]) < env.BASKET_W / 2 + r + 0.01 \
                        and abs(cand[1] - task.basket_xy[1]) < env.BASKET_L / 2 + r + 0.01:
                    continue
                if task.plate_xy is not None and np.hypot(*(cand - task.plate_xy)) < env.PLATE_D / 2 + r + 0.005:
                    continue
                if any(np.hypot(*(cand - c)) < dmin for c in cubes) or any(np.hypot(*(cand - q)) < r + rq + 0.005 for q, rq in placed):
                    continue
                xy = cand
                break
            if xy is None:
                continue
            placed.append((xy, r))
            if self.free:
                a = self.qadr[i]
                task.d.qpos[a:a + 2] = xy
                task.d.qpos[a + 2] = _half_height(gtype, size)
                yaw = rng.uniform(0, 2 * np.pi)
                task.d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            else:
                m.body_pos[self.bodies[i], :2] = xy
            col = colors[int(rng.integers(len(colors)))]
            if p.get("rand_color") and rng.uniform() < 0.7:     # a random colour that is not near a task colour
                for _ in range(50):
                    col = rng.uniform(0.0, 1.0, 3)
                    if min(float(np.linalg.norm(col - np.array(c))) for c in TASK_COLORS) > 0.35:
                        break
            m.geom_rgba[self.geoms[i], :3] = col
            m.geom_rgba[self.geoms[i], 3] = 1.0
            out.append([i, round(float(xy[0]), 3), round(float(xy[1]), 3)])
        return out
