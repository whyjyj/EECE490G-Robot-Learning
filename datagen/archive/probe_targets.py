"""For every released episode matched to a seed-0 scene: commanded Cartesian targets at the end of each segment,
joint-limit hits, and which of the 4 equivalent yaws the gripper uses."""
import sys, json, glob, os
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/RL_project")
import numpy as np, mujoco, env
np.set_printoptions(precision=4, suppress=True, linewidth=220)
rows = json.load(open("analysis/full_stats.json"))
SEG = [40, 25, 12, 25, 35, 20, 10, 20]; ENDS = np.cumsum(SEG) - 1   # 39 64 76 101 136 156 166 186
def yaw_of(q): return 2 * np.arctan2(q[3], q[0])
for tid in range(10):
    m = env.build_model_for_task(tid); t = env.MultiTask(m, tid)
    def fk(q):
        t.d.qpos[t.arm_qadr] = q; mujoco.mj_kinematics(m, t.d)
        return t.d.site_xpos[t.site].copy(), t.d.site_xmat[t.site].reshape(3, 3).copy()
    R0 = fk(np.array([0, 1.57, -1.3485, 0, 0, 0]))[1]
    if tid == 0: print("home site R=\n", R0)
    rr = [r for r in rows if r["task"] == tid and r["match"] is not None]
    if tid in (1, 3): rr = rr[:10]
    rng = np.random.default_rng(0); scenes = {}
    for k in range(max(r["match"] for r in rr) + 1):
        t.reset(rng); sdl = t.source_dest_list()
        scenes[k] = [(t.d.qpos[s[0]:s[0] + 3].copy(), yaw_of(t.d.qpos[s[0] + 3:s[0] + 7]), s[3],
                      env._dest_pos(t, s[3])[0].copy()) for s in sdl]
    out = []
    for r in rr:
        d = np.load(f"RL_project/piper_data/task{tid:02d}/{r['ep']}"); A = d["action"].astype(float)
        for pi, (bpos, byaw, kind, dxy) in enumerate(scenes[r["match"]]):
            o = 187 * pi
            pg, Rg = fk(A[o + 64, :6]); pr, Rr = fk(A[o + 156, :6]); ph, Rh = fk(A[o + 39, :6]); pd, Rd = fk(A[o + 136, :6])
            yg = np.arctan2(Rg[1, 0], Rg[0, 0])           # site x axis heading at grasp
            k4 = ((yg - byaw) / (np.pi / 2))
            out.append(dict(gerr=pg - bpos, rel_xy=pr[:2] - dxy, rel_z=pr[2], hov=ph, hov_err=ph[:2] - bpos[:2], dh=pd, dh_err=pd[:2] - dxy,
                            tilt_g=np.degrees(np.arccos(-Rg[2, 2])), tilt_h=np.degrees(np.arccos(-Rh[2, 2])), yg=np.degrees(yg), byaw=np.degrees(byaw) % 360,
                            k4=k4, j5h=A[o + 39, 4], rad=np.hypot(*bpos[:2]), kind=kind, yr=np.degrees(np.arctan2(Rr[1, 0], Rr[0, 0])),
                            bearing=np.degrees(np.arctan2(bpos[1], bpos[0]))))
    G = np.array([o["gerr"] for o in out])
    print(f"task{tid} n={len(out)} grasp cmd - block: mean={G.mean(0)} max|.|={np.abs(G).max(0)} | tilt@grasp max={max(o['tilt_g'] for o in out):.2f}"
          f" | rel_z by kind: { {k: np.round(np.mean([o['rel_z'] for o in out if o['kind']==k]),4) for k in set(o['kind'] for o in out)} }"
          f" | rel_xy max|.|={np.abs([o['rel_xy'] for o in out]).max(0)} | hover z mean={np.mean([o['hov'][2] for o in out]):.4f} max={np.max([o['hov'][2] for o in out]):.4f}"
          f" dest-hover z max={np.max([o['dh'][2] for o in out]):.4f}")
    if tid in (0, 9):
        for o in out[:25]:
            print(f"   rad={o['rad']:.3f} bearing={o['bearing']:7.1f} block_yaw={o['byaw']:6.1f} site_x_heading@grasp={o['yg']:7.1f} @release={o['yr']:7.1f} (yg-byaw)/90={o['k4']:.3f} tilt_h={o['tilt_h']:.2f} j5@hover={o['j5h']:.3f} hov_err={o['hov_err']} hov_z={o['hov'][2]:.4f}")
