"""
contrast_target.py
==================
Build a lesion-detectability-aware error target (CONTRAST LOSS) and check:
  (1) does it actually point to the lesion?  (abs-error failed: ratio 0.67)
  (2) does the reaction signal predict it better than abs-error?
  (3) does ray-count fail on it? (baseline)

Contrast loss (voxel-wise), using the SAME background definition as CNR/CRC
(make_lesion_background, shell_iters=3). This is independent of the perturbation
sigma -- it comes purely from the clinical contrast definition. Evaluation only;
never touches the reaction signal's construction.

    bg_gt   = mean(gt   over background shell)      # background level
    bg_pred = mean(pred over background shell)
    c_gt(v)   = gt(v)   - bg_gt                      # gt local contrast
    c_pred(v) = pred(v) - bg_pred                    # pred local contrast
    loss(v)   = c_gt(v) - c_pred(v)                  # contrast that vanished

Positive loss where gt had contrast that pred lost -> detectability loss.

Reaction is loaded from the saved swap run (U_A.npy = 1/reaction there; we invert
back). If you regenerated reaction elsewhere, point REACTION_NPY at it.

Run from project root:  python contrast_target.py
"""
import os.path as osp
import pickle
import numpy as np
from scipy.stats import spearmanr

from src.evaluation import make_lesion_background

PICKLE_PATH  = "/workspace/activeNAF/data/pickles/005.pickle"
EVAL_DIR     = "/workspace/activeNAF/logs/headneck_uniform12_005/eval/views_012_epoch_01500"
# reaction from the earlier swap run (U_A = 1/(reaction+eps) there)
REACTION_FROM_UA = "/workspace/activeNAF/swap_cone_v0_005/U_A.npy"
RAYCOUNT_NPY = "/workspace/activeNAF/swap_cone_v0_005/ray_count.npy"

SHELL_ITERS   = 3
EXCLUDE_ITERS = 1
EPS = 1e-12


def ause(unc, target, n_steps=50):
    """AUSE: lower = uncertainty ranks high-target voxels well. Uses |target|."""
    u = unc.astype(np.float64)
    e = np.abs(target).astype(np.float64)
    n = u.size
    ou = np.argsort(-u); oe = np.argsort(-e)
    eu = e[ou]; ee = e[oe]
    fr = np.linspace(0, 1, n_steps, endpoint=False)
    s = np.array([eu[int(f*n):].mean() if int(f*n) < n else 0.0 for f in fr])
    o = np.array([ee[int(f*n):].mean() if int(f*n) < n else 0.0 for f in fr])
    s0 = s[0] if s[0] > 0 else 1.0
    return float(np.trapz(s/s0 - o/s0, fr))


def main():
    with open(PICKLE_PATH, "rb") as f:
        d = pickle.load(f)
    pred = np.load(osp.join(EVAL_DIR, "image_pred.npy")).astype(np.float64)
    gt   = np.load(osp.join(EVAL_DIR, "image_gt.npy")).astype(np.float64)

    lesion, background = make_lesion_background(d["lesion_mask"], SHELL_ITERS, EXCLUDE_ITERS)
    roi = lesion | background
    print(f"[roi] lesion={int(lesion.sum())} shell={int(background.sum())} roi={int(roi.sum())}")

    # ---- contrast loss target (shell-based, CNR/CRC-consistent) ----
    bg_gt   = gt[background].mean()
    bg_pred = pred[background].mean()
    c_gt   = gt   - bg_gt
    c_pred = pred - bg_pred
    contrast_loss = c_gt - c_pred          # gt contrast minus pred contrast
    print(f"[bg level] gt={bg_gt:.4f}  pred={bg_pred:.4f}")

    # ---- abs error (old target) for comparison ----
    abs_err = np.abs(pred - gt)

    # ---- (1) does contrast loss point to lesion? ----
    def ratio(m):
        return m[lesion].mean() / max(m[~lesion].mean(), EPS)
    print("\n=== (1) does target point to lesion? (want > 1) ===")
    print(f"  abs_error       lesion/non-lesion = {ratio(abs_err):.3f}   (old, failed)")
    print(f"  |contrast_loss| lesion/non-lesion = {ratio(np.abs(contrast_loss)):.3f}")
    print(f"   contrast_loss  lesion mean = {contrast_loss[lesion].mean():+.4e}  "
          f"non-lesion mean = {contrast_loss[~lesion].mean():+.4e}")

    # ---- load reaction (invert U_A) and ray_count ----
    U_A = np.load(REACTION_FROM_UA).astype(np.float64)
    reaction = 1.0 / U_A - EPS             # recover reaction (U_A = 1/(reaction+eps))
    ray_count = np.load(RAYCOUNT_NPY).astype(np.float64)

    # ---- (2)/(3) correlations in ROI ----
    r = reaction[roi]; rc = ray_count[roi]
    cl = contrast_loss[roi]; ae = abs_err[roi]
    print("\n=== (2) reaction vs targets (Spearman, ROI) ===")
    print(f"  reaction vs abs_error       : {spearmanr(r, np.abs(ae)).correlation:+.4f}")
    print(f"  reaction vs |contrast_loss| : {spearmanr(r, np.abs(cl)).correlation:+.4f}")
    print(f"  reaction vs  contrast_loss  : {spearmanr(r, cl).correlation:+.4f}")
    print("\n=== (3) ray_count vs contrast_loss (baseline, ROI) ===")
    print(f"  ray_count vs |contrast_loss|: {spearmanr(rc, np.abs(cl)).correlation:+.4f}")

    # ---- AUSE on contrast-loss target ----
    print("\n=== AUSE on |contrast_loss| target (ROI, lower=better) ===")
    rng = np.random.default_rng(0)
    print(f"  reaction : {ause(reaction[roi], cl):.4e}")
    print(f"  ray_count: {ause(ray_count[roi], cl):.4e}")
    print(f"  random   : {ause(rng.standard_normal(cl.size), cl):.4e}")

    print("\n=== AUSE on abs_error target (ROI, for reference) ===")
    print(f"  reaction : {ause(reaction[roi], ae):.4e}")
    print(f"  ray_count: {ause(ray_count[roi], ae):.4e}")


if __name__ == "__main__":
    main()