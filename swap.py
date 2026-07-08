"""
swap_seeds.py
=============
Run the reaction map for multiple SEEDS and save each separately, so we can
average reaction maps (averaging noise out) and check whether the averaged
signal stably beats ray_count.

Single-seed reaction was unstable (seed 0: corr +0.31, another seed: -0.04,
another: +0.17). The signal is real but weak relative to the isotropic-delta
noise; averaging several seeds' reaction maps should stabilize the voxel ranking.

This ONLY generates + saves reaction maps. Scoring (contrast-loss AUSE on the
averaged map) is done afterward by average_score.py.

Run from project root (tmux recommended):
    python swap_seeds.py
"""
import os
import os.path as osp
import glob
import pickle
import numpy as np
from scipy.ndimage import gaussian_filter

from src.tigre_ops import safe_ax, safe_atb, geo_params_from_pickle_data

PICKLE_PATH = "/workspace/activeNAF/data/pickles/005.pickle"
EVAL_GLOB   = "/workspace/activeNAF/logs/headneck_uniform12_005/eval/views_012_epoch_*"
OUT_DIR     = "/workspace/activeNAF/swap_seeds_005"

ACTIVE_DEG  = [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165]

SEEDS       = [4, 5, 6, 7]        # this batch
K           = 30
SIGMAS      = [8.0, 16.0, 32.0]
AMP_FRAC    = 0.05

os.makedirs(OUT_DIR, exist_ok=True)


def latest_eval_dir(glob_pat):
    for d in reversed(sorted(glob.glob(glob_pat))):
        if osp.exists(osp.join(d, "image_pred.npy")):
            return d
    raise FileNotFoundError(glob_pat)


def make_lowfreq_delta(shape, sigma, amp, rng):
    raw = rng.standard_normal(size=shape).astype(np.float32)
    d = gaussian_filter(raw, sigma=sigma, mode="nearest")
    s = d.std()
    if s > 0:
        d = d / s * amp
    return d.astype(np.float32)


def reaction_for_seed(pred, geo_params, angles, seed):
    rng = np.random.default_rng(seed)
    amp = AMP_FRAC * float(pred.std())
    base_proj = safe_ax(pred, geo_params, angles)
    n_ang = len(angles)
    react_sum = np.zeros(pred.shape, dtype=np.float64)
    for k in range(K):
        sigma = float(rng.choice(SIGMAS))
        delta = make_lowfreq_delta(pred.shape, sigma, amp, rng)
        pert_proj = safe_ax(pred + delta, geo_params, angles)
        react_proj = np.abs(pert_proj - base_proj).astype(np.float32)
        vox = np.zeros(pred.shape, dtype=np.float64)
        for a in range(n_ang):
            vox += safe_atb(react_proj[a:a+1], geo_params, angles[a:a+1])
        vox /= n_ang
        react_sum += vox
        print(f"    [seed {seed}][k {k+1:2d}/{K}] sigma={sigma:.0f} mean_react={vox.mean():.3e}")
    return (react_sum / K).astype(np.float32)


def main():
    eval_dir = latest_eval_dir(EVAL_GLOB)
    pred = np.load(osp.join(eval_dir, "image_pred.npy")).astype(np.float32)
    with open(PICKLE_PATH, "rb") as f:
        d = pickle.load(f)
    geo_params = geo_params_from_pickle_data(d)
    angles = np.deg2rad(np.asarray(ACTIVE_DEG, dtype=np.float64))
    print(f"[load] {eval_dir}\n[cfg] seeds={SEEDS} K={K} sigmas={SIGMAS}")

    for seed in SEEDS:
        print(f"\n===== seed {seed} =====")
        react = reaction_for_seed(pred, geo_params, angles, seed)
        out = osp.join(OUT_DIR, f"reaction_seed{seed}.npy")
        np.save(out, react)
        print(f"  saved {out}  mean={react.mean():.3e}")

    print(f"\n[done] per-seed reaction maps in {OUT_DIR}")
    print("       next: python average_score.py")


if __name__ == "__main__":
    main()