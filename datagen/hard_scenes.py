"""Hard scenes of the leading models (coordinator request, 2026-12-04): scene properties, expert success, coverage of a training view.
Tasks 0-4 share one scene sequence for a seed. Input: results/diag_RUN_seedS_replan20_nosnap.json. No rendering, no GPU.
Usage: python hard_scenes.py VIEW_DIR RUN [RUN ...]
"""
import collections
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SETB, SEL = (8101, 8202, 8303, 8404), (42, 101, 202, 303)
HARD = [(8101, 37), (8202, 22), (8101, 40), (8202, 47), (202, 17), (202, 38), (202, 42), (42, 6)]
BINS = [(0, .05), (.05, .07), (.07, .09), (.09, .11), (.11, .15), (.15, .20), (.20, 9)]
KW = {t: {"rot_weight": 0.03} for t in range(4)}
KW[4] = {"rot_weight": 0.03, "yaw_rule": "pose"}


def scenes(args):
    """Scene list of (task, seed): rebuilt from the seed. With run=True the expert also runs on each scene."""
    tid, seed, n, run = args
    from expert import ScriptedExpert, run_episode, env, quat_yaw
    task = env.MultiTask(env.build_model_for_task(tid), tid)
    ex = ScriptedExpert(task, **KW.get(tid, {"rot_weight": 0.03}))
    rng = np.random.default_rng(seed)
    names = {task.cube_qadr: "red", task.yellow_qadr: "yellow"}
    out = []
    for k in range(n):
        task.reset(rng)
        q = task.d.qpos
        r, y = q[task.cube_qadr:task.cube_qadr + 7].copy(), q[task.yellow_qadr:task.yellow_qadr + 7].copy()
        row = dict(task=tid, seed=seed, ep=k, red=r[:2].tolist(), yel=y[:2].tolist(), red_yaw=float(quat_yaw(r[3:7])), yel_yaw=float(quat_yaw(y[3:7])),
                   src=[names[s[0]] for s in task.source_dest_list()], dest=[s[3] for s in task.source_dest_list()])
        if run:
            row["expert"] = run_episode(task, ex)["first_success"] is not None
        out.append(row)
    return out


def feat(s):
    red, yel = np.array(s["red"]), np.array(s["yel"])
    d = float(np.hypot(*(red - yel)))
    f = dict(d=d, r_red=float(np.hypot(*red)), r_yel=float(np.hypot(*yel)))
    for name, a, b, yaw in (("red", red, yel, s["red_yaw"]), ("yellow", yel, red, s["yel_yaw"])):
        g = (np.degrees(yaw) + 45) % 90 - 45                      # grasp yaw of the source block
        ang = np.degrees(np.arctan2(*(b - a)[::-1])) - g          # direction of the other block in the grasp frame
        f["dir_" + name] = float((ang + 90) % 180 - 90)           # 0 = on the x axis of the grasp frame, +-90 = on its y axis
        f["gyaw_" + name] = float(g)
    f["az_diff"] = float(np.degrees(abs(np.arctan2(red[1], red[0]) - np.arctan2(yel[1], yel[0]))))
    return f


def binof(d):
    return next(i for i, (lo, hi) in enumerate(BINS) if lo <= d < hi)


def main():
    view, runs = sys.argv[1], sys.argv[2:]
    with Pool(40) as p:
        res = p.map(scenes, [(t, s, 50, True) for t in range(5) for s in SETB + SEL])
    sc = {(r["task"], r["seed"], r["ep"]): r for part in res for r in part}
    out = collections.defaultdict(dict)                             # (task, seed, ep) -> run -> outcome
    for run in runs:
        for s in SETB + SEL:
            fn = f"{HERE}/results/diag_{run}_seed{s}_replan20_nosnap.json"
            if os.path.exists(fn):
                for r in json.load(open(fn))["rows"]:
                    if r["task"] < 5:
                        out[(r["task"], s, r["ep"])][run] = r["outcome"]
    print("== 1. hard scenes (m, degrees). dir = direction of the other block in the grasp frame of the source block")
    for seed, ep in HARD:
        f = feat(sc[(0, seed, ep)])
        print(f"seed {seed} ep {ep}: d={f['d']:.3f} r_red={f['r_red']:.3f} r_yel={f['r_yel']:.3f} az_diff={f['az_diff']:.0f} "
              f"gyaw_red={f['gyaw_red']:.0f} gyaw_yel={f['gyaw_yellow']:.0f} dir_red={f['dir_red']:.0f} dir_yel={f['dir_yellow']:.0f}")
        for t in range(5):
            o = out[(t, seed, ep)]
            fails = collections.Counter(v for v in o.values() if v != "success")
            print(f"   t{t} src={'+'.join(sc[(t, seed, ep)]['src'])} expert={'ok' if sc[(t, seed, ep)]['expert'] else 'FAIL'} "
                  f"policy fails {sum(fails.values())}/{len(o)} {dict(fails)}")
    print("== 2. expert on all scenes of tasks 0-4 (8 seeds x 50): failures by distance bin")
    for name, seeds in (("set B", SETB), ("selection", SEL)):
        tot, pf, n_o, ef, wo = [0] * len(BINS), [0] * len(BINS), [0] * len(BINS), [0] * len(BINS), [0] * len(BINS)
        for (t, s, ep), r in sc.items():
            if s in seeds:
                b = binof(feat(r)["d"])
                tot[b] += 1
                ef[b] += not r["expert"]
                o = out[(t, s, ep)]
                n_o[b] += len(o)
                pf[b] += sum(v != "success" for v in o.values())
                wo[b] += sum(v == "wrong_object" for v in o.values())
        print(f"{name}: bins {BINS}")
        print(f"   scene-task pairs {tot} | expert failures {ef} | policy failures {pf} of {n_o} (wrong_object {wo})")
    print("== 3. policy failures of near scenes (d < 0.11) on set B + selection by direction of the other block and by source radius")
    for key, edges in (("dir", [0, 30, 60, 90.01]), ("r_src", [0, .30, .38, .44, 9]), ("r_other_minus_src", [-9, -.03, .03, 9])):
        cnt = collections.defaultdict(lambda: [0, 0])
        for (t, s, ep), r in sc.items():
            f = feat(r)
            if f["d"] >= 0.11 or not out[(t, s, ep)]:
                continue
            src = r["src"][0]
            oth = "yellow" if src == "red" else "red"
            v = {"dir": abs(f["dir_" + src]), "r_src": f["r_" + src[:3]], "r_other_minus_src": f["r_" + oth[:3]] - f["r_" + src[:3]]}[key]
            b = next(i for i in range(len(edges) - 1) if edges[i] <= v < edges[i + 1])
            cnt[b][0] += sum(x != "success" for x in out[(t, s, ep)].values())
            cnt[b][1] += len(out[(t, s, ep)])
        print(f"{key} edges {edges}: " + "  ".join(f"{cnt[b][0]}/{cnt[b][1]}" for b in sorted(cnt)))
    print("== 4. coverage of the view: episodes of tasks 0-4 by distance bin and by batch")
    side, need = {}, collections.defaultdict(int)
    rows = [json.loads(l) for l in open(os.path.join(view, "view_mapping.jsonl"))]
    for bdir in {os.path.dirname(os.path.dirname(r["source"])) for r in rows}:
        for fn in glob.glob(bdir + "/attempts/*.jsonl"):
            for l in open(fn):
                a = json.loads(l)
                if a.get("episode"):
                    side[os.path.join(bdir, a["episode"])] = a
    miss, todo = 0, []
    for r in rows:
        t = int(r["view"][4:6])
        if t > 4:
            continue
        a = side.get(r["source"]) or side.get(os.path.realpath(r["source"]))
        if a is None:
            miss += 1
        elif "red_xy" in a:
            todo.append((os.path.basename(os.path.dirname(os.path.dirname(r["source"]))), t, float(np.hypot(*(np.array(a["red_xy"]) - np.array(a["yellow_xy"])))), None))
        else:
            need[(t, a["seed"])] = max(need[(t, a["seed"])], a["reset_idx"] + 1)
            todo.append((os.path.basename(os.path.dirname(os.path.dirname(r["source"]))), t, None, (a["seed"], a["reset_idx"], a["src_radius"][0])))
    with Pool(40) as p:
        res = p.map(scenes, [(t, s, n, False) for (t, s), n in need.items()])
    rb = {(r["task"], r["seed"], r["ep"]): r for part in res for r in part}
    table, bad = collections.defaultdict(lambda: [0] * len(BINS)), 0
    for batch, t, d, key in todo:
        if d is None:
            s = rb[(t, key[0], key[1])]
            f = feat(s)
            if abs(f["r_" + s["src"][0][:3]] - key[2]) > 1e-6:
                bad += 1
            d = f["d"]
        table[batch][binof(d)] += 1
        table[f"task {t}"][binof(d)] += 1
        table["all"][binof(d)] += 1
    print(f"bins {BINS}; episodes without a sidecar line {miss}; rebuilt scenes with another source radius {bad}")
    for k in sorted(table):
        print(f"   {k:16s} {table[k]}  sum {sum(table[k])}")
    ev = [0] * len(BINS)
    for (t, s, ep), r in sc.items():
        if t == 0:
            ev[binof(feat(r)["d"])] += 1
    print(f"   evaluation scenes (8 seeds x 50) {ev}  sum {sum(ev)}")


if __name__ == "__main__":
    main()
