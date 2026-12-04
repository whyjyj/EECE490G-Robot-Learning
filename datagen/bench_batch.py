"""Measure the training throughput of one model at several batch sizes (no checkpoint, no result of a training).

It uses the dataset, the batch code and the step of the unmodified train.py (ChunkDataset, make_batch, the body of run_epoch).
It reads episodes that are already in the image cache, so it writes nothing to the data disk.

Usage: CUDA_VISIBLE_DEVICES=1 python bench_batch.py --model act_hires_d256_aug --batch-sizes 32 64 128 256 --workers 8 16
Output: one line per (batch size, workers): steps per second, samples per second, peak GPU memory (allocated and reserved).
"""
import argparse, glob, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "RL_project")
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import numpy as np
import torch
from torch.utils.data import DataLoader
import train as T
from model import DEFAULT_CHUNK_SIZE, build_model, resolve_kwargs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="act_hires_d256_aug")
    ap.add_argument("--data", default="/path/to/data/piper_gen/v2_train")
    ap.add_argument("--episodes-per-task", type=int, default=20)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 64, 128, 256])
    ap.add_argument("--workers", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--steps", type=int, default=120)
    args = ap.parse_args()
    files = []
    for td in sorted(glob.glob(os.path.join(args.data, "task*"))):
        files += sorted(glob.glob(os.path.join(td, "episode_*.npz")))[:args.episodes_per_task]
    ds = T.ChunkDataset(files, DEFAULT_CHUNK_SIZE, args.data)
    device = "cuda"
    acts = np.concatenate(ds.episode_actions, axis=0)
    mean = {"state": torch.tensor(ds.state.mean(axis=0), device=device), "action": torch.tensor(acts.mean(axis=0), device=device)}
    std = {"state": torch.tensor(ds.state.std(axis=0) + 1e-6, device=device), "action": torch.tensor(acts.std(axis=0) + 1e-6, device=device)}
    kw = resolve_kwargs(args.model, chunk_size=DEFAULT_CHUNK_SIZE)
    kw.pop("chunk_size")
    print(f"model={args.model} frames={len(ds)} gpu={torch.cuda.get_device_name(0)}", flush=True)
    for bs in args.batch_sizes:
        for nw in args.workers:
            torch.manual_seed(0)
            model = build_model(args.model, chunk_size=DEFAULT_CHUNK_SIZE, **kw).to(device)
            opt = model.configure_optimizer(1e-4)
            model.train(True)
            loader = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=True, persistent_workers=True,
                                prefetch_factor=4, drop_last=True)
            torch.cuda.reset_peak_memory_stats()
            n, t0 = 0, None
            try:
                while n < args.warmup + args.steps:
                    for raw in loader:
                        if n == args.warmup:
                            torch.cuda.synchronize()
                            t0 = time.time()
                        batch = T.make_batch(raw, mean, std, device)
                        loss, _m = model.compute_loss(batch)
                        opt.zero_grad()
                        loss.backward()
                        if model.grad_clip_norm:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), model.grad_clip_norm)
                        opt.step()
                        loss.item()
                        n += 1
                        if n >= args.warmup + args.steps:
                            break
                torch.cuda.synchronize()
                dt = time.time() - t0
                print(f"batch {bs:4d} workers {nw:2d}: {args.steps / dt:6.2f} steps/s  {args.steps * bs / dt:7.1f} samples/s  "
                      f"peak allocated {torch.cuda.max_memory_allocated() / 2**30:5.2f} GiB  reserved {torch.cuda.max_memory_reserved() / 2**30:5.2f} GiB",
                      flush=True)
            except torch.cuda.OutOfMemoryError:
                print(f"batch {bs:4d} workers {nw:2d}: out of memory", flush=True)
            del loader, model, opt
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
