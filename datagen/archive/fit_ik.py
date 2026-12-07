"""Open-loop fit of the released expert's IK. Segment start = recorded state; compare predicted and released actions."""
import sys, json, itertools, os
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/RL_project")
import numpy as np, mujoco, env
np.set_printoptions(precision=5, suppress=True, linewidth=220)
SEG = [40, 25, 12, 25, 35, 20, 10, 20]
STARTS = np.concatenate([[0], np.cumsum(SEG)[:-1]])
def yaw_of(q): return 2 * np.arctan2(q[3], q[0])
def smooth(s): return 3 * s * s - 2 * s ** 3

class IK:
    def __init__(self, m, site, qadr, dadr, rng_):
        self.m, self.d, self.site, self.qadr, self.dadr = m, mujoco.MjData(m), site, qadr, dadr
        self.lo, self.hi = rng_[:, 0], rng_[:, 1]
        self.jp, self.jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    def fk(self, q):
        d = self.d; d.qpos[self.qadr] = q; mujoco.mj_kinematics(self.m, d); mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()
    def solve(self, q, p_t, R_t, lam=1e-4, iters=50, tol=1e-3, wrot=1.0, step=1.0, rotmode="quat", maxdq=None, lam_sq=False):
        q = q.copy(); qt = np.zeros(4); mujoco.mju_mat2Quat(qt, R_t.flatten())
        for it in range(iters):
            p, R = self.fk(q)
            ep = p_t - p
            if rotmode == "quat":
                qc = np.zeros(4); mujoco.mju_mat2Quat(qc, R.flatten()); er = np.zeros(3)
                qn = np.zeros(4); mujoco.mju_negQuat(qn, qc); qe = np.zeros(4); mujoco.mju_mulQuat(qe, qt, qn); mujoco.mju_quat2Vel(er, qe, 1.0)
            else:
                er = 0.5 * (np.cross(R[:, 0], R_t[:, 0]) + np.cross(R[:, 1], R_t[:, 1]) + np.cross(R[:, 2], R_t[:, 2]))
            e = np.concatenate([ep, wrot * er])
            if np.linalg.norm(e) < tol: break
            mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.site)
            J = np.vstack([self.jp[:, self.dadr], wrot * self.jr[:, self.dadr]])
            l = lam * lam if lam_sq else lam
            dq = J.T @ np.linalg.solve(J @ J.T + l * np.eye(6), e)
            if maxdq is not None:
                mx = np.abs(dq).max()
                if mx > maxdq: dq *= maxdq / mx
            q = np.clip(q + step * dq, self.lo, self.hi)
        return q

def slerp(R0, R1, s):
    q0, q1 = np.zeros(4), np.zeros(4); mujoco.mju_mat2Quat(q0, R0.flatten()); mujoco.mju_mat2Quat(q1, R1.flatten())
    if q0 @ q1 < 0: q1 = -q1
    th = np.arccos(np.clip(q0 @ q1, -1, 1))
    q = (1 - s) * q0 + s * q1 if th < 1e-6 else (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)
    q /= np.linalg.norm(q); R = np.zeros(9); mujoco.mju_quat2Mat(R, q); return R.reshape(3, 3)

R_DOWN = np.array([[-1., 0, 0], [0, 1, 0], [0, 0, -1]])
def Rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def grasp_R(byaw):
    y = (byaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return Rz(y) @ R_DOWN

def load_cases(tids, per_task=8):
    rows = json.load(open("analysis/full_stats.json")); cases = []
    for tid in tids:
        m = env.build_model_for_task(tid); t = env.MultiTask(m, tid)
        rr = [r for r in rows if r["task"] == tid and r["match"] is not None][:per_task]
        rng = np.random.default_rng(0); sc = {}
        for k in range(max(r["match"] for r in rr) + 1):
            t.reset(rng)
            sc[k] = [(t.d.qpos[s[0]:s[0] + 3].copy(), yaw_of(t.d.qpos[s[0] + 3:s[0] + 7]), s[3], env._dest_pos(t, s[3])[0].copy()) for s in t.source_dest_list()]
        for r in rr:
            d = np.load(f"RL_project/piper_data/task{tid:02d}/{r['ep']}")
            cases.append(dict(tid=tid, ep=r["ep"], S=d["state"].astype(float), A=d["action"].astype(float), picks=sc[r["match"]]))
    m = env.build_model_for_task(0); t = env.MultiTask(m, 0)
    return cases, IK(m, t.site, t.arm_qadr, t.arm_dadr, t.arm_range)

REL_Z = {"basket": env.BASKET_T + env.CUBE_HALF + 0.03, "plate": env.PLATE_T + env.CUBE_HALF + 0.03, "stack_on_yellow": 3 * env.CUBE_HALF + 0.03}
def predict(ik, c, hover_z=0.15, hover_rel=None, seed_mode="prev", **kw):
    S, A = c["S"], c["A"]; P = np.full_like(A[:, :6], np.nan)
    for pi, (bpos, byaw, kind, dxy) in enumerate(c["picks"]):
        o = 187 * pi; R1 = grasp_R(byaw)
        hz = hover_z if hover_rel is None else bpos[2] + hover_rel
        tg = {0: np.r_[bpos[:2], hz], 1: bpos, 3: np.r_[bpos[:2], hz], 4: np.r_[dxy, hover_z], 5: np.r_[dxy, REL_Z[kind]], 7: np.r_[dxy, hover_z]}
        for si, tgt in tg.items():
            t0, N = o + STARTS[si], SEG[si]
            q = S[t0, :6].copy(); p0, R0 = ik.fk(q)
            for k in range(N):
                f = smooth((k + 1) / N)
                if seed_mode == "state": q = S[t0 + k, :6].copy()
                q = ik.solve(q, p0 + f * (tgt - p0), slerp(R0, R1, f), **kw)
                P[t0 + k] = q
        for si in (2, 6):
            t0, N = o + STARTS[si], SEG[si]; P[t0:t0 + N] = P[t0 - 1]
    return P

if __name__ == "__main__":
    cases, ik = load_cases([0, 9], per_task=3)
    c = cases[0]
    for kw in [dict(lam=1e-4, iters=100, tol=1e-3), dict(lam=1e-2, iters=100, tol=1e-3), dict(lam=1e-4, iters=100, tol=1e-4), dict(lam=1e-4, iters=20, tol=1e-3),
               dict(lam=1e-3, iters=100, tol=1e-3, rotmode="cross"), dict(lam=1e-4, iters=100, tol=1e-3, wrot=0.5), dict(lam=1e-4, iters=100, tol=1e-3, seed_mode="state")]:
        P = predict(ik, c, **kw); E = np.abs(P - c["A"][:, :6])
        print(kw, "MAE/joint", E.mean(0), "max", E.max(0))
        for t in (0, 3, 20, 26, 39, 40, 64, 77, 101, 136, 156):
            print("    t", t, "pred", P[t], "rel", c["A"][t, :6])
