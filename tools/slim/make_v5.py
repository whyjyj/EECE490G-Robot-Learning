"""Slim model.py v5 for a model that was fine-tuned with the class act_plus_d256_cos_rob3g from a act_plus_d256_cos_rob2 run.
   python3 make_v5.py <full model.py> <course-skeleton reference .py> <out.py> <sched steps of the rob3g stage>
= make_slim.py for act_plus_d256_cos_rob3g, then the same edits as v4 of the rob2 file (imports below the marker, defaults =
submitted inference setting, ACT_INIT_FROM hook), plus the registered class of stage 1 (act_plus_d256_cos_rob2). No torch needed."""
import re
import subprocess
import sys
import os

src, ta, out, sched = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
here = os.path.dirname(os.path.abspath(__file__))
raw = out + ".raw"
subprocess.run([sys.executable, os.path.join(here, "make_slim.py"), src, ta, "act_plus_d256_cos_rob3g", raw], check=True)
t = open(raw).read()
os.remove(raw)
full = open(src).read()
v4 = open(os.path.join(here, "model_slim_rob2_v4.py")).read()


def sub1(old, new, n=1):
    global t
    assert t.count(old) == n, (old[:60], t.count(old))
    t = t.replace(old, new)


# 1. the two extra imports go below the marker (the part above it is then byte-identical to the course file)
sub1("import inspect\nimport math\nimport os\n", "import inspect\n")
m = "# Add new models below here as @register_model(\"name\") classes\n# ---------------------------------------------------------------------------\n"
sub1(m, m + "import math\nimport os\n\n")
# 2. defaults = submitted inference setting
sub1("replan_every=10, grip_snap=True, grip_snap_gain=2.0):", "replan_every=20, grip_snap=False, grip_snap_gain=2.0):", 2)
sub1('    """Round 2: act_hires_d256_aug (B + D) with replan_every 10 and the gripper snap.\n',
     '    """Round 2: act_hires_d256_aug (B + D) with a replan interval and an optional gripper snap.\n'
     '    The defaults of this file are the submitted inference setting: replan_every 20, no gripper snap.\n')
# 3. ACT_INIT_FROM hook, text taken from the v4 file
i = v4.index("def _init_from_env(model):"); j = v4.index("class ACTPlusD256Cos(ACTPlusD256):")
hook = v4[i:j]
sub1("class ACTPlusD256Cos(ACTPlusD256):", hook + "class ACTPlusD256Cos(ACTPlusD256):")
sub1('        return _cosine_optimizer(super().configure_optimizer(lr), self.sched_steps, "act_plus_d256_cos")',
     '        _init_from_env(self)\n        return _cosine_optimizer(super().configure_optimizer(lr), self.sched_steps, "act_plus_d256_cos")')
# 4. the class of training stage 1, registered, with the schedule length of that stage
i = full.index('@register_model("act_plus_d256_cos_rob2")'); j = full.index('@register_model("act_plus_d256_cos_rob15")')
rob2 = full[i:j].rstrip("\n") + "\n\n    sched_steps = 524000   # stage 1: 27 epochs x 19,407 steps (rounded), batch 32\n\n\n"
sub1("def _distractor_aug(", rob2 + "def _distractor_aug(")
# 5. schedule length of the fine-tuning stage on the submitted class
t = t.rstrip("\n") + f"\n    sched_steps = {sched}   # last training stage (fine-tuning): epochs x steps per epoch, batch 32\n"
compile(t, out, "exec")
open(out, "w").write(t)
print("wrote", out, t.count("\n"), "lines; registered:", re.findall(r'@register_model\("([^"]+)"\)\nclass', t))
