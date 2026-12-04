"""Check a checkpoint folder against the submission limits of the course project.

  - at most 50M parameters in total, frozen weights included
  - at most 250 MB folder size
  - exactly four files: weights.safetensors, config.json, normalization.npz, vocab.json (no pickle checkpoint)
  - the model rebuilds from the folder alone and returns a (1, chunk_size, 7) finite prediction

Usage: python check_submission.py CKPT_DIR [CKPT_DIR ...]      (CPU only)
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "RL_project"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch
import artifacts
from tasks import TASKS

EXPECTED = {"weights.safetensors", "config.json", "normalization.npz", "vocab.json"}
MAX_PARAMS, MAX_BYTES = 50_000_000, 250 * 1000 * 1000


def check(ckpt):
    files = set(os.listdir(ckpt))
    size = sum(os.path.getsize(os.path.join(ckpt, f)) for f in files)
    model, norm, config = artifacts.load_artifacts(ckpt, device="cpu")
    n_params = sum(p.numel() for p in model.parameters())
    n_buffers = sum(b.numel() for b in model.buffers())
    obs = dict(front=torch.rand(1, 3, 240, 320), wrist=torch.rand(1, 3, 240, 320), state=torch.zeros(1, 7), instruction=[TASKS[0]])
    out = model.predict(obs)
    checks = {
        f"parameters {n_params / 1e6:.2f}M <= 50M (buffers: {n_buffers})": n_params <= MAX_PARAMS,
        f"folder size {size / 1e6:.1f} MB <= 250 MB (decimal; {size / 2**20:.1f} MiB)": size <= MAX_BYTES,
        f"files are exactly the four expected ones (found {sorted(files)})": files == EXPECTED,
        f"prediction shape {tuple(out.shape)} is (1, {config['chunk_size']}, 7) and finite": tuple(out.shape) == (1, config["chunk_size"], 7) and bool(torch.isfinite(out).all()),
        f"bf16 autocast is off ({getattr(model, 'autocast_bf16', False)})": not getattr(model, "autocast_bf16", False),
    }
    print(f"{ckpt}\n  model_name={config['model_name']} kwargs={json.dumps(config['model_kwargs'])}")
    for k, ok in checks.items():
        print(f"  [{'ok' if ok else 'FAIL'}] {k}")
    return all(checks.values())


if __name__ == "__main__":
    results = [check(c) for c in sys.argv[1:]]
    sys.exit(0 if all(results) else 1)
