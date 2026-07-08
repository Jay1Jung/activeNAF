"""
average_score.py
================
Load all per-seed reaction maps, average them (noise cancels, signal remains),
and score the AVERAGED reaction against the contrast-loss target. Compare:
  - each individual seed (unstable)
  - the averaged map (should be stable and beat ray_count)
  - ray_count baseline, random floor

Run from project root:  python average_score.py
"""
import os.path as osp
import glob
import pickle
import numpy as np
from scipy.stats import spearmanr

from src.evaluation import make_lesion_background

PICKLE_PATH  = "/workspace/activeNAF/data/pickles/005.pickle"
EVAL_DIR     = "/workspace/activeNAF/logs/headneck_uniform12_005/eval/views_012_epoch_01500"
SEED_GLOB    = "/workspace/activeNAF/swap_seeds_005/reaction_seed*.npy"
RAYCOUNT_NPY = "/workspace/activeNAF/swap_cone_v1_005/ray_count.npy"

SHELL_ITERS, EXCLUDE_ITERS = 3, 1
EPS = 1e-12


def ause(unc, target, roi, n_steps=50):
    u = unc[roi].astype(np.float64)
    e = np.abs(target[roi].astype(np.float64))
    n = u.size
    e_by_u = e[np.argsort(-u)]; e_by_e = e[np.argsort(-e)]
    fr = np.linspace(0, 1, n_steps, endpoint=False)
    rem = lambda es, f: es[int(f*n):].mean() if int(f*n) < n else 0.0
    s = np.array([rem(e_by_u, f) for f in fr]); o = np.array([rem(e_by_e, f) for f in fr])
    s0 = s[0] if s[0] > 0 else 1.0
    return float(np.trapz(s/s0 - o/s0, fr))


def main():
    pred = np.load(osp.join(EVAL_DIR, "image_pred.npy")).astype(np.float64)
    gt   = np.load(osp.join(EVAL_DIR, "image_gt.npy")).astype(np.float64)
    with open(PICKLE_PATH, "rb") as f:
        d = pickle.load(f)
    lesion, background = make_lesion_background(d["lesion_mask"], SHELL_ITERS, EXCLUDE_ITERS)
    roi = lesion | background

    # contrast-loss target
    c_gt   = gt   - gt[background].mean()
    c_pred = pred - pred[background].mean()
    contrast_loss = (c_gt - c_pred).astype(np.float32)

    files = sorted(glob.glob(SEED_GLOB))
    if not files:
        raise FileNotFoundError(SEED_GLOB)
    print(f"[load] {len(files)} seed reaction maps")

    reacts = []
    print("\n=== individual seeds (unstable) ===")
    for f in files:
        r = np.load(f).astype(np.float64)
        reacts.append(r)
        corr = spearmanr(r[roi], np.abs(contrast_loss[roi])).correlation
        a = ause(r, contrast_loss, roi)
        print(f"  {osp.basename(f):22s} corr={corr:+.4f}  AUSE={a:.4f}")

    # averaged reaction map
    react_avg = np.mean(reacts, axis=0)
    corr_avg = spearmanr(react_avg[roi], np.abs(contrast_loss[roi])).correlation
    ause_avg = ause(react_avg, contrast_loss, roi)

    ray_count = np.load(RAYCOUNT_NPY).astype(np.float64)
    U_ray = 1.0 / (ray_count + EPS)
    rng = np.random.default_rng(999)
    U_rand = rng.standard_normal(size=pred.shape)

    print(f"\n=== AVERAGED reaction ({len(files)} seeds) ===")
    print(f"  corr(avg, |contrast_loss|) = {corr_avg:+.4f}")
    print(f"  AUSE reaction_avg = {ause_avg:.4f}")
    print(f"  AUSE ray_count    = {ause(U_ray, contrast_loss, roi):.4f}")
    print(f"  AUSE random       = {ause(U_rand, contrast_loss, roi):.4f}")
    print("\n  -> if avg is stable and < ray_count, the method holds.")


if __name__ == "__main__":
    main()