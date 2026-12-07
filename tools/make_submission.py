#!/usr/bin/env python3
"""Build the team submission folder from one checkpoint (run on serverA with the project venv).

Usage (on serverA, from /path/to/EECE490G-Robot-Learning/datagen):
  ../.venv/bin/python /path/make_submission.py --ckpt /path/to/data/checkpoints/RUN \
      --team-id team06 --train-seed 0 --train-hours 12.4 --data-note "..." --out /path/to/data/submission

What it does:
  1. Copies RL_project/model.py and the checkpoint folder (4 files) into OUT/TEAM_ID/.
  2. Sets the submission inference setting in checkpoint/config.json: replan_every 20, grip_snap false.
  3. Counts the parameters from weights.safetensors and writes manifest.json (SPEC.md section 9).
  4. Writes an empty requirements-extra.txt.
  5. Checks the limits: <= 50M parameters, checkpoint folder <= 250 MB, model_name registered in model.py.
report.pdf is added by hand afterwards.
"""
import argparse
import json
import os
import re
import shutil
import sys

CKPT_FILES = ["weights.safetensors", "config.json", "normalization.npz", "vocab.json"]


def count_params(path):
    from safetensors import safe_open
    n = 0
    with safe_open(path, framework="pt") as f:
        for k in f.keys():
            if k.endswith(("running_mean", "running_var", "num_batches_tracked")):
                continue  # BatchNorm buffers are not parameters
            t = f.get_slice(k)
            size = 1
            for d in t.get_shape():
                size *= d
            n += size
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--team-id", required=True)
    ap.add_argument("--train-seed", type=int, required=True)
    ap.add_argument("--train-hours", type=float, required=True)
    ap.add_argument("--data-note", required=True, help="text for pretrained_or_external_data")
    ap.add_argument("--model-py", default="/path/to/EECE490G-Robot-Learning/RL_project/model.py")
    ap.add_argument("--out", default="/path/to/data/submission")
    a = ap.parse_args()

    dst = os.path.join(a.out, a.team_id)
    if os.path.exists(dst):
        sys.exit(f"{dst} exists; move it away first")
    os.makedirs(os.path.join(dst, "checkpoint"))
    shutil.copy2(a.model_py, os.path.join(dst, "model.py"))
    for f in CKPT_FILES:
        shutil.copy2(os.path.join(a.ckpt, f), os.path.join(dst, "checkpoint", f))

    cfg_path = os.path.join(dst, "checkpoint", "config.json")
    cfg = json.load(open(cfg_path))
    cfg["model_kwargs"]["replan_every"] = 20
    cfg["model_kwargs"]["grip_snap"] = False
    json.dump(cfg, open(cfg_path, "w"), indent=2)

    name = cfg["model_name"]
    src = open(os.path.join(dst, "model.py")).read()
    if not re.search(r'@register_model\("%s"\)' % re.escape(name), src):
        sys.exit(f"model_name {name} is not registered in model.py")

    n = count_params(os.path.join(dst, "checkpoint", "weights.safetensors"))
    size_mb = sum(os.path.getsize(os.path.join(dst, "checkpoint", f)) for f in CKPT_FILES) / 1e6
    if n > 50_000_000 or size_mb > 250:
        sys.exit(f"limit broken: {n} params, {size_mb:.1f} MB")

    manifest = {
        "team_id": a.team_id,
        "api_version": "1",
        "algorithm": f"ACT ({name}): two ResNet18 encoders, cosine LR decay, train-time image augmentation",
        "pretrained_or_external_data": a.data_note,
        "num_parameters": n,
        "train_seed": a.train_seed,
        "train_hours": a.train_hours,
    }
    json.dump(manifest, open(os.path.join(dst, "manifest.json"), "w"), indent=2, ensure_ascii=False)
    open(os.path.join(dst, "requirements-extra.txt"), "w").close()
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"OK {dst}: {n} params, checkpoint {size_mb:.1f} MB; add report.pdf, then run check_submission.py")


if __name__ == "__main__":
    main()
