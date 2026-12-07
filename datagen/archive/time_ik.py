import sys, time; sys.path.insert(0, "/path/to/EECE490G-Robot-Learning/datagen")
import numpy as np
from expert import ScriptedExpert, run_episode, env
task = env.MultiTask(env.build_model_for_task(0), 0)
for name, kw in (("v1 dls", {}), ("v2a dls w=0.03", dict(rot_weight=0.03)), ("v2b bounded w=0.03 lm=1e-5", dict(method="bounded", rot_weight=0.03)), ("bounded w=0.1", dict(method="bounded", rot_weight=0.1)), ("bounded w=0.03 lm=1e-6", dict(method="bounded", rot_weight=0.03, lm=1e-6))):
    ex = ScriptedExpert(task, **kw); rng = np.random.default_rng(404); t0 = time.time(); ok = 0; jump = []
    for k in range(20):
        task.reset(rng); res = run_episode(task, ex); ok += res["first_success"] is not None; jump.append(np.abs(np.diff(res["action"][:, :6], axis=0)).max())
    print(f"{name}: {ok}/20, {(time.time() - t0) / 20:.2f} s per episode, largest one-step command change: median {np.median(jump):.3f} max {np.max(jump):.3f} rad")
