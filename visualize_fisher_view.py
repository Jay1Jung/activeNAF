"""
viz_fisher_views.py
===================
Visualize fisher uncertainty at 12 vs 50 views, side by side, cropped to the
lesion and body-masked. Each map is normalized to ITS OWN percentile (absolute
scales differ across view counts), so we compare spatial structure only.

Columns: [GT + lesion]  [fisher 12v]  [fisher 50v]
Rows:    sagittal / coronal / axial through the lesion centroid.
"""
import os.path as osp, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE     = "/workspace/activeNAF"
GT_NPY   = osp.join(BASE, "logs/headneck_uniform12_005/eval/views_012_epoch_01500/image_gt.npy")
PICKLE   = osp.join(BASE, "data/pickles/005.pickle")
F12      = osp.join(BASE, "fisher_005/fisher_uncertainty.npy")
F50      = osp.join(BASE, "fisher_005_50/fisher_uncertainty.npy")
OUT_PNG  = osp.join(BASE, "viz_fisher_12_vs_50_reverse.png")
CROP, BODY_FRAC, PCLIP = 45, 0.05, 99.0

def main():
    gt  = np.load(GT_NPY).astype(np.float64)
    with open(PICKLE, "rb") as f:
        lesion = (np.asarray(pickle.load(f)["lesion_mask"]) > 0.5)
    f12 = np.load(F12).astype(np.float64)
    f50 = np.load(F50).astype(np.float64)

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
    def prep(img, bmask):
        m = img.astype(np.float32).copy(); v = m[bmask]
        hiv = np.percentile(v, PCLIP) if v.size else 1.0
        m = np.clip(m, 0, hiv if hiv > 0 else None); m[~bmask] = np.nan
        return m

    rows = [("sagittal", 0), ("coronal", 1), ("axial", 2)]
    titles = ["GT + lesion", "fisher 12v", "fisher 50v"]
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    for r, (label, axis) in enumerate(rows):
        g2 = take(axis, gt); a12 = take(axis, f12); a50 = take(axis, f50)
        m2 = take(axis, lesion); b2 = take(axis, body)
        ax = axes[r,0]; cm = plt.get_cmap("gray").copy(); cm.set_bad("black")
        ax.imshow(g2.T, origin="lower", cmap=cm, aspect="auto"); ax.contour(m2.T,[0.5],colors="cyan",linewidths=1)
        for c, A in [(1,a12),(2,a50)]:
            # inferno_r: bright = CERTAIN (low uncertainty), dark = uncertain
            ax = axes[r,c]; cm = plt.get_cmap("inferno_r").copy(); cm.set_bad("black")
            ax.imshow(prep(A,b2).T, origin="lower", cmap=cm, aspect="auto"); ax.contour(m2.T,[0.5],colors="cyan",linewidths=1)
        for c in range(3):
            if r==0: axes[r,c].set_title(titles[c], fontsize=11)
            if c==0: axes[r,c].set_ylabel(label, fontsize=10)
            axes[r,c].set_xticks([]); axes[r,c].set_yticks([])

    fig.suptitle("activeNAF 005 -- CERTAINTY (bright=certain, dark=uncertain): 12 views vs 50 views "
                 "(each self-normalized, lesion crop)", fontsize=11)
    fig.tight_layout(rect=[0,0,1,0.96])
    fig.savefig(OUT_PNG, dpi=140)
    print(f"[saved] {OUT_PNG}", flush=True)

if __name__ == "__main__":
    main()