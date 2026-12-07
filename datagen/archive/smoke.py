"""Milestone (a): run the expert end to end on one task with a new seed, with rendering."""
import sys, time
sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/datagen")
from expert import ScriptedExpert, run_episode, env
import numpy as np, mujoco
tid, seed, n = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
m = env.build_model_for_task(tid); task = env.MultiTask(m, tid); ex = ScriptedExpert(task)
ren = mujoco.Renderer(m, height=env.IMG_H, width=env.IMG_W); rng = np.random.default_rng(seed); ok = 0; t0 = time.time()
for ep in range(n):
    task.reset(rng); out = run_episode(task, ex, renderer=ren)
    ok += out["success_at_end"]
    print(f"ep{ep} T={len(out['action'])} success_at_end={out['success_at_end']} first_success_step={out['first_success']} front={out['front'].shape} block={np.round(out['picks'][0]['block_pos'],3)}")
ren.close(); print(f"task {tid} seed {seed}: {ok}/{n} in {time.time()-t0:.1f}s")
