"""
viz_compare.py
==============
Side-by-side visual: reaction (coverage, fails) vs fisher (model-aware, works)
against the signed contrast-loss target, cropped to the lesion and body-masked.

Columns:  [GT + lesion]  [reaction]  [fisher]  [contrast loss (signed)]
Rows:     sagittal / coronal / axial through the lesion centroid.

Prints Spearman(map, |contrast_loss|) in ROI + lesion for each map, and puts
them in the title so the figure is self-describing.
"""
import os, glob, pickle
import os.path as osp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from src.evaluation import make_lesion_background

BASE        = "/workspace/activeNAF"
EVAL_DIR    = osp.join(BASE, "logs/headneck_uniform12_005/eval/views_012_epoch_01500")
PICKLE      = osp.join(BASE, "data/pickles/005.pickle")
REACTION_DIR= osp.join(BASE, "swap_seeds_005")                 # reaction_seed*.npy
FISHER_NPY  = osp.join(BASE, "fisher_005/fisher_uncertainty.npy")
OUT_PNG     = osp.join(BASE, "viz_compare_005_12_views.png")
SHELL_ITERS, EXCLUDE_ITERS = 3, 1
CROP, BODY_FRAC, PCLIP = 45, 0.05, 99.0

def load_reaction():
    fs = sorted(glob.glob(osp.join(REACTION_DIR, "reaction_seed*.npy")))
    return np.mean([np.load(f).astype(np.float64) for f in fs], axis=0)

def main():
    pred = np.load(osp.join(EVAL_DIR, "image_pred.npy")).astype(np.float64)
    gt   = np.load(osp.join(EVAL_DIR, "image_gt.npy")).astype(np.float64)
    with open(PICKLE, "rb") as f:
        d = pickle.load(f)
    lesion, background = make_lesion_background(d["lesion_mask"], SHELL_ITERS, EXCLUDE_ITERS)
    lesion = lesion > 0.5; background = background > 0.5
    roi = lesion | background
    bg_gt, bg_pred = gt[background].mean(), pred[background].mean()
    cl = (gt - bg_gt) - (pred - bg_pred)                       # signed contrast loss

    reaction = load_reaction()
    fisher   = np.load(FISHER_NPY).astype(np.float64)

    def rho(u):
        return (spearmanr(u[roi], np.abs(cl[roi])).correlation,
                spearmanr(u[lesion], np.abs(cl[lesion])).correlation)
    rr, fr = rho(reaction), rho(fisher)
    print(f"reaction  Spearman|cl|  ROI={rr[0]:+.3f}  lesion={rr[1]:+.3f}", flush=True)
    print(f"fisher    Spearman|cl|  ROI={fr[0]:+.3f}  lesion={fr[1]:+.3f}", flush=True)

    lo, hi = float(gt.min()), float(gt.max())
    body = gt > (lo + BODY_FRAC * (hi - lo))
    xs, ys, zs = np.where(lesion)
    cx, cy, cz = int(xs.mean()), int(ys.mean()), int(zs.mean())
    X, Y, Z = gt.shape

    def crop1(c, n): return max(0, c-CROP), min(n, c+CROP)
    def take(axis, A):
        if axis == 0: a,b=crop1(cy,Y); e,f=crop1(cz,Z); sl=(cx,slice(a,b),slice(e,f))
        elif axis==1: a,b=crop1(cx,X); e,f=crop1(cz,Z); sl=(slice(a,b),cy,slice(e,f))
        else:         a,b=crop1(cx,X); e,f=crop1(cy,Y); sl=(slice(a,b),slice(e,f),cz)
        return A[sl]

    def prep_pos(img, bmask):
        m = img.astype(np.float32).copy(); v = m[bmask]
        hiv = np.percentile(v, PCLIP) if v.size else 1.0
        m = np.clip(m, 0, hiv if hiv > 0 else None); m[~bmask] = np.nan
        return m
    def prep_signed(img, bmask):
        m = img.astype(np.float32).copy(); v = np.abs(m[bmask])
        hiv = np.percentile(v, PCLIP) if v.size else 1.0; hiv = hiv or 1.0
        m = np.clip(m, -hiv, hiv); m[~bmask] = np.nan
        return m, hiv

    rows = [("sagittal", 0), ("coronal", 1), ("axial", 2)]
    titles = ["GT + lesion", "reaction (coverage)", "fisher (model-aware)", "contrast loss (signed)"]
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    for r, (label, axis) in enumerate(rows):
        g2 = take(axis, gt); re2 = take(axis, reaction); fi2 = take(axis, fisher)
        cl2 = take(axis, cl); m2 = take(axis, lesion); b2 = take(axis, body)
        # GT
        ax = axes[r,0]; cm = plt.get_cmap("gray").copy(); cm.set_bad("black")
        ax.imshow(g2.T, origin="lower", cmap=cm, aspect="auto"); ax.contour(m2.T,[0.5],colors="cyan",linewidths=1)
        # reaction
        ax = axes[r,1]; cm = plt.get_cmap("inferno").copy(); cm.set_bad("black")
        ax.imshow(prep_pos(re2,b2).T, origin="lower", cmap=cm, aspect="auto"); ax.contour(m2.T,[0.5],colors="cyan",linewidths=1)
        # fisher
        ax = axes[r,2]; cm = plt.get_cmap("inferno").copy(); cm.set_bad("black")
        ax.imshow(prep_pos(fi2,b2).T, origin="lower", cmap=cm, aspect="auto"); ax.contour(m2.T,[0.5],colors="cyan",linewidths=1)
        # contrast loss
        ax = axes[r,3]; cm = plt.get_cmap("coolwarm").copy(); cm.set_bad("black")
        disp,hiv = prep_signed(cl2,b2)
        ax.imshow(disp.T, origin="lower", cmap=cm, aspect="auto", vmin=-hiv, vmax=hiv); ax.contour(m2.T,[0.5],colors="lime",linewidths=1)
        for c in range(4):
            if r==0: axes[r,c].set_title(titles[c], fontsize=11)
            if c==0: axes[r,c].set_ylabel(label, fontsize=10)
            axes[r,c].set_xticks([]); axes[r,c].set_yticks([])

    fig.suptitle("activeNAF 005 -- reaction vs fisher, against contrast-loss target (lesion crop)\n"
                 f"Spearman(., |contrast_loss|) lesion:  reaction={rr[1]:+.3f}   fisher={fr[1]:+.3f}",
                 fontsize=12)
    fig.tight_layout(rect=[0,0,1,0.95])
    fig.savefig(OUT_PNG, dpi=140)
    print(f"\n[saved] {OUT_PNG}", flush=True)

if __name__ == "__main__":
    main()