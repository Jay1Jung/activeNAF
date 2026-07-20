
import os, glob, pickle
import os.path as osp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.stats import spearmanr
from src.evaluation import make_lesion_background

BASE        = "/workspace/activeNAF"
EVAL_DIR    = osp.join(BASE, "logs/headneck_uniform100_005/eval/views_100_epoch_01500")
PICKLE      = osp.join(BASE, "data/pickles/005_100views.pickle") 
FISHER_NPY  = osp.join(BASE, "fisher_005_100/fisher_uncertainty.npy")
OUT_PNG     = osp.join(BASE, "viz_compare_005_100_views.png")
SHELL_ITERS, EXCLUDE_ITERS = 3, 1
CROP, BODY_FRAC, PCLIP = 45, 0.05, 99.0

# ---- adjustable UQ color scale (set to None for auto = [0, global p-th percentile]) ----
UQ_VMIN     = None        # None -> auto = UQ_VMIN_PCTL percentile (cuts dark background)
UQ_VMAX     = None        # None -> auto = UQ_VMAX_PCTL percentile
UQ_VMIN_PCTL= 5.0        # raise (60,70) to darken background more; lower (30,20) to show more
UQ_VMAX_PCTL= 85.0        # lower = brighter top end
UQ_GAMMA    = 0.5         # <1 spreads out low values (0.5=sqrt). 0.35 brighter, 0.7 flatter

def main():
    pred = np.load(osp.join(EVAL_DIR, "image_pred.npy")).astype(np.float64)
    gt   = np.load(osp.join(EVAL_DIR, "image_gt.npy")).astype(np.float64)
    with open(PICKLE, "rb") as f:
        d = pickle.load(f)
    lesion, background = make_lesion_background(d["lesion_mask"], SHELL_ITERS, EXCLUDE_ITERS)
    lesion = lesion > 0.5; background = background > 0.5
    roi = lesion | background
    bg_gt, bg_pred = gt[background].mean(), pred[background].mean()
    cl = (gt - bg_gt) - (pred - bg_pred)
    fisher = np.load(FISHER_NPY).astype(np.float64)

    fr = spearmanr(fisher[lesion], np.abs(cl[lesion])).correlation
    print(f"fisher Spearman|cl| lesion = {fr:+.3f}", flush=True)

    lo, hi = float(gt.min()), float(gt.max())
    body = gt > (lo + BODY_FRAC * (hi - lo))
    xs, ys, zs = np.where(lesion)
    cx, cy, cz = int(xs.mean()), int(ys.mean()), int(zs.mean())
    X, Y, Z = gt.shape

    # ---- GLOBAL color scales (from in-body voxels) ----
    gmin, gmax = float(np.percentile(gt, 1)), float(np.percentile(gt, 99))
    uq_vmax = UQ_VMAX if UQ_VMAX is not None else float(np.percentile(fisher[body], UQ_VMAX_PCTL))
    uq_vmin = UQ_VMIN if UQ_VMIN is not None else float(np.percentile(fisher[body], UQ_VMIN_PCTL))
    if uq_vmin >= uq_vmax: uq_vmin = 0.0
    cl_v    = float(np.percentile(np.abs(cl[body]), PCLIP))

    def crop1(c, n): return max(0, c-CROP), min(n, c+CROP)
    def take(axis, A):
        if axis == 0: a,b=crop1(cy,Y); e,f=crop1(cz,Z); sl=(cx,slice(a,b),slice(e,f))
        elif axis==1: a,b=crop1(cx,X); e,f=crop1(cz,Z); sl=(slice(a,b),cy,slice(e,f))
        else:         a,b=crop1(cx,X); e,f=crop1(cy,Y); sl=(slice(a,b),slice(e,f),cz)
        return A[sl]
    def mask_body(img, bmask):
        m = img.astype(np.float32).copy(); m[~bmask] = np.nan; return m

    rows = [("sagittal", 0), ("coronal", 1), ("axial", 2)]
    titles = ["GT + lesion", "fisher UQ", "reconstruction (pred)", "contrast loss (signed)"]
    fig, axes = plt.subplots(3, 4, figsize=(17, 12))
    ims = [None, None, None, None]
    for r, (label, axis) in enumerate(rows):
        g2=take(axis,gt); fi2=take(axis,fisher); pr2=take(axis,pred)
        cl2=take(axis,cl); m2=take(axis,lesion); b2=take(axis,body)
        cmg = plt.get_cmap("gray").copy();   cmg.set_bad("black")
        cmi = plt.get_cmap("inferno").copy();cmi.set_bad("black")
        cmc = plt.get_cmap("coolwarm").copy();cmc.set_bad("black")
        ims[0]=axes[r,0].imshow(g2.T, origin="lower", cmap=cmg, aspect="auto", vmin=gmin, vmax=gmax)
        axes[r,0].contour(m2.T,[0.5],colors="cyan",linewidths=1)
        uq_norm = mcolors.PowerNorm(gamma=UQ_GAMMA, vmin=uq_vmin, vmax=uq_vmax)
        ims[1]=axes[r,1].imshow(mask_body(fi2,b2).T, origin="lower", cmap=cmi, aspect="auto", norm=uq_norm)
        axes[r,1].contour(m2.T,[0.5],colors="cyan",linewidths=1)
        ims[2]=axes[r,2].imshow(pr2.T, origin="lower", cmap=cmg, aspect="auto", vmin=gmin, vmax=gmax)
        axes[r,2].contour(m2.T,[0.5],colors="cyan",linewidths=1)
        ims[3]=axes[r,3].imshow(mask_body(cl2,b2).T, origin="lower", cmap=cmc, aspect="auto", vmin=-cl_v, vmax=cl_v)
        axes[r,3].contour(m2.T,[0.5],colors="lime",linewidths=1)
        for c in range(4):
            if r==0: axes[r,c].set_title(titles[c], fontsize=11)
            if c==0: axes[r,c].set_ylabel(label, fontsize=10)
            axes[r,c].set_xticks([]); axes[r,c].set_yticks([])

    # ---- one color bar per column (global scale) ----
    for c in range(4):
        cb = fig.colorbar(ims[c], ax=axes[:,c].tolist(), fraction=0.046, pad=0.02, location="bottom")
        cb.ax.tick_params(labelsize=8)

    fig.suptitle(f"activeNAF 005 -- 100 views (lesion crop)   |   UQ scale [{uq_vmin:.2e}, {uq_vmax:.2e}]   "
                 f"Spearman(fisher,|cl|) lesion={fr:+.3f}", fontsize=11)
    fig.savefig(OUT_PNG, dpi=140, bbox_inches="tight")
    print(f"[saved] {OUT_PNG}  (uq_vmax={uq_vmax:.3e})", flush=True)

if __name__ == "__main__":
    main()