"""Robustness test (coordinator request, 2026-12-05): the official evaluate_multitask.py with changed camera images.
The script wraps evaluate_multitask.build_obs. It changes the front and wrist images before the policy sees them.
It does not change env.py, evaluate_multitask.py or policy.py. Seeds, episodes and the success rule stay the same.
Sets (one per run, deterministic for a seed):
  A colour : hue +0.08 rad (YIQ rotation), saturation x0.7, channel gains R/G/B 1.1/1.0/0.9
  B light  : brightness x0.8, contrast x0.85 (around the mean grey value of the image)
  C sensor : Gaussian blur sigma 1, Gaussian noise sigma 0.03 (noise RNG from (seed, set, task index))
  D hard   : brightness x0.65, saturation x0.5, channel gains 1.1/1.0/0.9, 5x5 Gaussian blur (sigma 1.1, the
             OpenCV default for a 5x5 kernel), then Gaussian noise sigma 0.03 (the hardest test of a teammate)
  E geometry: shift +10 px right and +6 px down, scale x1.05 about the image centre (bilinear, edge pixels repeated)
  F strong colour: brightness x0.5, hue +0.15 rad, saturation x0.6, channel gains 1.15/1.0/0.85
Usage (from RL_project): python ../datagen/eval_perturbed.py --perturb A --ckpt-dir DIR --seed 42
All other arguments go to evaluate_multitask.py unchanged.
"""
import os
import sys

import numpy as np

RL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "RL_project")
sys.path.insert(0, RL)
import evaluate_multitask as em  # noqa: E402

_YIQ = np.array([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], dtype=np.float32)
_RGB = np.linalg.inv(_YIQ).astype(np.float32)
_LUM = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _hue(x, rad):
    c, s = np.cos(rad), np.sin(rad)
    rot = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)
    return x @ (_RGB @ rot @ _YIQ).T


def _blur(x, sigma, r=None):
    r = int(np.ceil(3 * sigma)) if r is None else r
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2).astype(np.float32)
    k /= k.sum()
    p = np.pad(x, ((r, r), (r, r), (0, 0)), mode="reflect")
    h = sum(k[i] * p[:, i:i + x.shape[1]] for i in range(2 * r + 1))
    return sum(k[i] * h[i:i + x.shape[0]] for i in range(2 * r + 1))


def _affine(x, dx, dy, scale):
    """Output pixel p samples the source at (p - centre - shift) / scale + centre. Bilinear; edge pixels repeat."""
    h, w = x.shape[:2]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    sy = np.clip((np.arange(h) - cy - dy) / scale + cy, 0, h - 1)
    sx = np.clip((np.arange(w) - cx - dx) / scale + cx, 0, w - 1)
    y0, x0 = np.floor(sy).astype(int), np.floor(sx).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    fy, fx = (sy - y0)[:, None, None], (sx - x0)[None, :, None]
    top = x[y0][:, x0] * (1 - fx) + x[y0][:, x1] * fx
    bot = x[y1][:, x0] * (1 - fx) + x[y1][:, x1] * fx
    return top * (1 - fy) + bot * fy


def perturb(img, kind, rng):
    x = img.astype(np.float32) / 255.0
    if kind == "A":
        x = _hue(x, 0.08)
        g = (x @ _LUM)[..., None]
        x = g + 0.7 * (x - g)
        x = x * np.array([1.1, 1.0, 0.9], dtype=np.float32)
    elif kind == "B":
        x = x * 0.8
        m = float((x @ _LUM).mean())
        x = m + 0.85 * (x - m)
    elif kind == "C":
        x = _blur(x, 1.0)
        x = x + rng.normal(0.0, 0.03, x.shape).astype(np.float32)
    elif kind == "D":
        x = x * 0.65
        g = (x @ _LUM)[..., None]
        x = g + 0.5 * (x - g)
        x = x * np.array([1.1, 1.0, 0.9], dtype=np.float32)
        x = _blur(np.clip(x, 0.0, 1.0), 1.1, r=2)
        x = x + rng.normal(0.0, 0.03, x.shape).astype(np.float32)
    elif kind == "E":
        x = _affine(x, 10.0, 6.0, 1.05)
    elif kind == "F":
        x = x * 0.5
        x = _hue(x, 0.15)
        g = (x @ _LUM)[..., None]
        x = g + 0.6 * (x - g)
        x = x * np.array([1.15, 1.0, 0.85], dtype=np.float32)
    else:
        raise ValueError(kind)
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def main():
    argv = sys.argv[1:]
    i = argv.index("--perturb")
    kind = argv[i + 1]
    del argv[i:i + 2]
    seed = int(argv[argv.index("--seed") + 1])
    orig = em.build_obs
    state = {"task": None, "tid": -1, "rng": None}

    def build_obs(task, instruction):
        if task is not state["task"]:               # a new task object = the next task in the official loop
            state["task"], state["tid"] = task, state["tid"] + 1
            state["rng"] = np.random.default_rng([seed, "ABCDEF".index(kind), state["tid"]])
        obs = orig(task, instruction)
        obs["front"] = perturb(obs["front"], kind, state["rng"])
        obs["wrist"] = perturb(obs["wrist"], kind, state["rng"])
        return obs

    em.build_obs = build_obs
    print(f"[eval_perturbed] set {kind}")
    sys.argv = [os.path.join(RL, "evaluate_multitask.py")] + argv
    em.main()


if __name__ == "__main__":
    main()
