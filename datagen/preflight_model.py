"""Pre-flight for a model variant: parameter count, peak GPU memory at batch 32, and it/s for several --num-workers values.
It uses train.py's own dataset, batch code and training step. It does not save anything.

Usage: CUDA_VISIBLE_DEVICES=1 python preflight_model.py MODEL [--workers 8 16 24] [--iters 200]
"""
import argparse, glob, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "RL_project"))
import numpy as np, torch
from torch.utils.data import DataLoader
import train as T
from model import build_model, resolve_kwargs

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--data", default="/path/to/data/piper_gen/v2_train")
ap.add_argument("--episodes-per-task", type=int, default=100); ap.add_argument("--workers", type=int, nargs="+", default=[8, 16, 24])
ap.add_argument("--iters", type=int, default=200); ap.add_argument("--batch-size", type=int, default=32)
a = ap.parse_args()
torch.manual_seed(0); np.random.seed(0)
files = [f for td in sorted(glob.glob(os.path.join(a.data, "task*"))) for f in sorted(glob.glob(os.path.join(td, "episode_*.npz")))[:a.episodes_per_task]]
ds = T.ChunkDataset(files, 50, a.data)
dev = "cuda"
mean = {"state": torch.tensor(ds.state.mean(0), device=dev), "action": torch.tensor(np.concatenate(ds.episode_actions).mean(0), device=dev)}
std = {"state": torch.tensor(ds.state.std(0) + 1e-6, device=dev), "action": torch.tensor(np.concatenate(ds.episode_actions).std(0) + 1e-6, device=dev)}
kw = resolve_kwargs(a.model, chunk_size=50); kw.pop("chunk_size")
model = build_model(a.model, chunk_size=50, **kw).to(dev); opt = model.configure_optimizer(1e-4)
print(f"{a.model}: params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M, frames {len(ds)}, iterations per epoch at batch {a.batch_size}: {int(len(ds) * 0.9) // a.batch_size}", flush=True)
for nw in a.workers:
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=nw, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    torch.cuda.reset_peak_memory_stats(); model.train(); it = iter(loader); warm = 30
    for i in range(warm + a.iters):
        if i == warm: torch.cuda.synchronize(); t0 = time.time()
        batch = T.make_batch(next(it), mean, std, dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=model.autocast_bf16):
            loss, _ = model.compute_loss(batch)
        opt.zero_grad(); loss.backward(); opt.step(); loss.item()
    torch.cuda.synchronize(); dt = time.time() - t0
    print(f"  num_workers {nw:2d}: {a.iters / dt:5.1f} it/s | peak GPU memory allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GB | loss {loss.item():.3f}", flush=True)
    del it, loader
# GPU-only speed (no data loading): the upper limit for it/s
torch.cuda.synchronize(); t0 = time.time()
for i in range(50):
    loss, _ = model.compute_loss(batch); opt.zero_grad(); loss.backward(); opt.step(); loss.item()
torch.cuda.synchronize(); print(f"  same batch repeated (no data loading): {50 / (time.time() - t0):5.1f} it/s", flush=True)
