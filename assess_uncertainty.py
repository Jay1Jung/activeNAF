"""
score_uncertainty.py
=====================
Apples-to-apples scorer for ANY voxel-wise uncertainty map, against the
contrast-loss detectability target. Use it to compare, in one table:

    - reaction   (current swap baseline, seed-averaged)
    - mc         (weight-perturbation MC map, once generated)
    - fisher     (Jacobian/Fisher posterior map, once generated)
    - ray_count  (geometry baseline)
    - random     (floor)

For each map it reports, in the CNR/CRC ROI (lesion|shell) and lesion-only:
    - Spearman(unc, signed contrast_loss)    <- does it track WHERE contrast is lost
    - Spearman(unc, |contrast_loss|)         <- does it track HOW MUCH
    - AUSE on |contrast_loss| (lower = better ranking)

Edit MAPS below to point at each .npy you want scored. Missing files are skipped.
Run from project root:  python score_uncertainty.py
"""
import os.path as osp
import pickle
import numpy as np
from scipy.stats import spearmanr
from src.evaluation import make_lesion_background

# ---------------------------------------------------------------- config
BASE          = "/workspace/activeNAF"
EVAL_DIR      = osp.join(BASE, "logs/headneck_uniform50_005/eval/views_050_epoch_01500")
PICKLE        = osp.join(BASE, "data/pickles/005.pickle")
SHELL_ITERS   = 3
EXCLUDE_ITERS = 1
EPS           = 1e-12

# name -> path (add mc / fisher once generated). reaction here = seed-avg dir.
MAPS = {
    "reaction":  osp.join(BASE, "swap_seeds_005"),   # dir -> auto-average reaction_seed*.npy
    "ray_count": osp.join(BASE, "swap_cone_v0_005/ray_count.npy"),
    "mc":        osp.join(BASE, "mc_005/mc_uncertainty.npy"),
    "sens":      osp.join(BASE, "fisher_005_50/sens_uncertainty.npy"),   # fisher WITHOUT /F (control)
    "fisher":    osp.join(BASE, "fisher_005_50/fisher_uncertainty.npy"),
}
# -----------------------------------------------------------------------

def load_map(path):
    """accept a .npy file, or a directory of reaction_seed*.npy to average."""
    import glob
    if osp.isdir(path):
        fs = sorted(glob.glob(osp.join(path, "reaction_seed*.npy")))
        if not fs:
            return None
        return np.mean([np.load(f).astype(np.float64) for f in fs], axis=0)
    return np.load(path).astype(np.float64) if osp.exists(path) else None

def ause(unc, target, n_steps=50):
    u = unc.astype(np.float64); e = np.abs(target).astype(np.float64); n = u.size
    eu = e[np.argsort(-u)]; ee = e[np.argsort(-e)]
    fr = np.linspace(0, 1, n_steps, endpoint=False)
    s = np.array([eu[int(f*n):].mean() if int(f*n) < n else 0.0 for f in fr])
    o = np.array([ee[int(f*n):].mean() if int(f*n) < n else 0.0 for f in fr])
    s0 = s[0] if s[0] > 0 else 1.0
    return float(np.trapz(s/s0 - o/s0, fr))

def main():
    pred = np.load(osp.join(EVAL_DIR, "image_pred.npy")).astype(np.float64)
    gt   = np.load(osp.join(EVAL_DIR, "image_gt.npy")).astype(np.float64)
    with open(PICKLE, "rb") as f:
        d = pickle.load(f)
    lesion, background = make_lesion_background(d["lesion_mask"], SHELL_ITERS, EXCLUDE_ITERS)
    lesion = lesion > 0.5; background = background > 0.5
    roi = lesion | background

    bg_gt, bg_pred = gt[background].mean(), pred[background].mean()
    contrast_loss = (gt - bg_gt) - (pred - bg_pred)
    cl_roi, cl_les = contrast_loss[roi], contrast_loss[lesion]

    # target anchor (target property, not signal quality)
    print(f"target anchor: signed contrast lesion/non = "
          f"{contrast_loss[lesion].mean()/contrast_loss[~lesion].mean():.3f}\n")

    hdr = (f"{'map':10s} | {'ROI signed':>10s} {'ROI |cl|':>9s} | {'les signed':>10s} {'les |cl|':>9s} "
           f"| {'AUSE ROI':>9s} {'AUSE les':>9s}")
    print(hdr); print("-"*len(hdr))
    rng = np.random.default_rng(0)
    rows = list(MAPS.items()) + [("random", None)]
    for name, path in rows:
        if name == "random":
            u = rng.standard_normal(pred.shape)
        else:
            u = load_map(path)
            if u is None:
                print(f"{name:10s} | (missing: {path})"); continue
            if u.shape != pred.shape:
                print(f"{name:10s} | (shape {u.shape} != {pred.shape})"); continue
        u_roi, u_les = u[roi], u[lesion]
        rs  = spearmanr(u_roi, cl_roi).correlation
        ra  = spearmanr(u_roi, np.abs(cl_roi)).correlation
        ls  = spearmanr(u_les, cl_les).correlation
        la  = spearmanr(u_les, np.abs(cl_les)).correlation
        au_roi = ause(u_roi, cl_roi)     # ROI (lesion|shell)
        au_les = ause(u_les, cl_les)     # lesion-only  (matches earlier 'on lesion' AUSE)
        print(f"{name:10s} | {rs:+10.3f} {ra:+9.3f} | {ls:+10.3f} {la:+9.3f} | {au_roi:9.4f} {au_les:9.4f}")

if __name__ == "__main__":
    main()