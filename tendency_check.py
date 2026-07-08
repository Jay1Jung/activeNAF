"""
diag_sign.py
============
Diagnostic ONLY. Question: is the sign of the (perturbation reaction <-> error)
relationship stable across view counts? If it flips between 12-view and 50-view,
the reaction signal is view-dependent and cannot be used as a GT-free
uncertainty (we'd never know the sign at test time).

For each reconstruction we:
  - perturb it with low-frequency delta (K realizations, its OWN active angles)
  - measure per-voxel reaction magnitude (mean over angles, mean over K)
  - correlate reaction vs |pred - gt| (Spearman), in lesion+shell ROI and whole
  - also report reaction ratio lesion/non-lesion and autocorr hint

No AUSE, no sign assumption baked in -- we look at the raw correlation sign.

Run from project root:  python diag_sign.py
"""
import os.path as osp
import pickle
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr

from src.tigre_ops import safe_ax, safe_atb, geo_params_from_pickle_data
from src.evaluation import make_lesion_background

PICKLE_PATH = "/workspace/activeNAF/data/pickles/005.pickle"

# (name, pred/gt dir, active angles in degrees)
CASES = [
    ("12-view",
     "/workspace/activeNAF/logs/headneck_uniform12_005/eval/views_012_epoch_01500",
     [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165]),
    ("50-view",
     "/workspace/activeNAF/logs/naf_cbct/headneck_measure_005/eval/epoch_03000",
     None),   # None -> use all pool angles from the pickle (the 50 train angles)
]

K        = 10                 # small; we only want the correlation SIGN
SIGMAS   = [8.0, 16.0, 32.0]  # data-driven scale (autocorr ~40-60)
AMP_FRAC = 0.05
SEED     = 0
EPS      = 1e-12


def make_lowfreq_delta(shape, sigma, amp, rng):
    raw = rng.standard_normal(size=shape).astype(np.float32)
    d = gaussian_filter(raw, sigma=sigma, mode="nearest")
    s = d.std()
    if s > 0:
        d = d / s * amp
    return d.astype(np.float32)


def reaction_map(pred, geo_params, angles, rng):
    """mean-over-angles, mean-over-K perturbation reaction, per voxel."""
    base_proj = safe_ax(pred, geo_params, angles)          # [n,H,W]
    n_ang = len(angles)
    acc = np.zeros(pred.shape, dtype=np.float64)
    amp = AMP_FRAC * float(pred.std())
    for k in range(K):
        sigma = float(rng.choice(SIGMAS))
        delta = make_lowfreq_delta(pred.shape, sigma, amp, rng)
        pert_proj = safe_ax(pred + delta, geo_params, angles)
        react_proj = np.abs(pert_proj - base_proj).astype(np.float32)
        # mean over angles in voxel domain
        vox = np.zeros(pred.shape, dtype=np.float64)
        for a in range(n_ang):
            vox += safe_atb(react_proj[a:a+1], geo_params, angles[a:a+1])
        acc += vox / n_ang
        print(f"    [k {k+1:2d}/{K}] sigma={sigma:.0f} mean_react={ (vox/n_ang).mean():.3e}")
    return (acc / K).astype(np.float32)


def main():
    with open(PICKLE_PATH, "rb") as f:
        d = pickle.load(f)
    geo_params = geo_params_from_pickle_data(d)
    pool_angles = np.asarray(d["train"]["angles"])   # radians, 50 of them
    les, bg = make_lesion_background(d["lesion_mask"], 3, 1)
    roi = les | bg

    print(f"[roi] lesion={int(les.sum())} shell={int(bg.sum())}")
    print(f"[pool] {len(pool_angles)} train angles available\n")

    for name, ddir, deg in CASES:
        print(f"===== {name} =====")
        pred = np.load(osp.join(ddir, "image_pred.npy")).astype(np.float32)
        gt   = np.load(osp.join(ddir, "image_gt.npy")).astype(np.float32)
        err  = np.abs(pred - gt).astype(np.float32)

        if deg is None:
            angles = pool_angles                      # all 50
        else:
            angles = np.deg2rad(np.asarray(deg, dtype=np.float64))
        print(f"  pred std={pred.std():.4e}  n_angles={len(angles)}")

        rng = np.random.default_rng(SEED)
        react = reaction_map(pred, geo_params, angles, rng)

        # correlations (raw reaction, NO sign assumption)
        sp_roi   = spearmanr(react[roi], err[roi]).correlation
        sp_whole = spearmanr(react.ravel(), err.ravel()).correlation

        # reaction ratio lesion / non-lesion
        r_les = react[les].mean()
        r_non = react[~les].mean()
        e_les = err[les].mean()
        e_non = err[~les].mean()

        print(f"  spearman(reaction, err) ROI  : {sp_roi:+.4f}")
        print(f"  spearman(reaction, err) whole: {sp_whole:+.4f}")
        print(f"  reaction lesion/non-lesion   : {r_les:.3e} / {r_non:.3e} "
              f"= {r_les/max(r_non,EPS):.3f}")
        print(f"  error    lesion/non-lesion   : {e_les:.3e} / {e_non:.3e} "
              f"= {e_les/max(e_non,EPS):.3f}")
        print()

    print("KEY: if spearman sign is the SAME for 12-view and 50-view -> reaction")
    print("     signal is sign-stable (usable). If it FLIPS -> view-dependent,")
    print("     unusable as a GT-free uncertainty. That is the whole question.")


if __name__ == "__main__":
    main()