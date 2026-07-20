"""
viz_uncertainty.py  (v2 — body mask + lesion crop)
==================================================
Visualize the swap-based uncertainty map against anatomy and the actual
recoverable error (err_data from decompose), zoomed to the lesion and with
the FOV-boundary / air region masked out so the interior is readable.

Layout: 3 rows (slices through lesion centroid), 3 columns:
    [GT anatomy + lesion outline]  [uncertainty]  [err_data (recoverable)]

Everything outside the body is set transparent/dark, and each panel is
cropped to a box around the lesion. Percentile contrast is computed only
over in-body voxels of the crop, so boundary streaks no longer dominate.

Prints Spearman(unc, err_data):
    - inside lesion only
    - inside lesion + surrounding shell (near-lesion neighbourhood)
"""
import os, glob, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- config
BASE        = "/workspace/activeNAF"
SEED_GLOB   = os.path.join(BASE, "**", "reaction_seed*.npy")   # recursive
GT          = os.path.join(BASE, "logs/naf_cbct/headneck_measure_005/eval/epoch_03000/image_gt.npy")
PICKLE      = os.path.join(BASE, "data/pickles/005.pickle")
ERR_DATA    = os.path.join(BASE, "logs/headneck_uniform12_005/eval/views_012_epoch_01500/err_data.npy")
OUT_PNG     = os.path.join(BASE, "uncertainty_viz_005.png")

CROP        = 45          # half-width of the zoom box (voxels) around lesion centroid
BODY_FRAC   = 0.05        # body = gt > min + BODY_FRAC*(max-min)  (drops air/FOV edge)
SHELL_ITER  = 6           # dilation iters for the near-lesion neighbourhood
PCLIP       = 99.0        # percentile clip for display contrast (in-body only)
# -----------------------------------------------------------------------

def load(path, name):
    if not os.path.exists(path):
        raise FileNotFoundError(f"[{name}] not found: {path}")
    a = np.load(path)
    print(f"[load] {name:12s} shape={a.shape} dtype={a.dtype}", flush=True)
    return a

def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])

def main():
    # --- uncertainty: average all reaction_seed*.npy ---
    seed_files = sorted(glob.glob(SEED_GLOB, recursive=True))
    if not seed_files:
        raise FileNotFoundError(f"no seed maps matched {SEED_GLOB}")
    print(f"[seeds] averaging {len(seed_files)} maps:", flush=True)
    for f in seed_files:
        print(f"        {f}", flush=True)
    unc = np.mean([np.load(f).astype(np.float32) for f in seed_files], axis=0)

    gt  = load(GT, "gt").astype(np.float32)
    with open(PICKLE, "rb") as f:
        les = (np.asarray(pickle.load(f)["lesion_mask"]) > 0.5)
    err = load(ERR_DATA, "err_data").astype(np.float32) if os.path.exists(ERR_DATA) else None
    if err is None:
        print(f"[warn] err_data not found, error column skipped: {ERR_DATA}", flush=True)

    for nm, a in (("unc", unc), ("gt", gt), ("les", les)):
        if a.shape != gt.shape:
            raise ValueError(f"shape mismatch {nm}={a.shape} vs gt={gt.shape}")

    # --- body mask (drops air + FOV-boundary bands) ---
    lo, hi = float(gt.min()), float(gt.max())
    body = gt > (lo + BODY_FRAC * (hi - lo))
    print(f"[ok] body voxels={int(body.sum())} ({100*body.mean():.1f}% of volume)", flush=True)

    # --- near-lesion shell (dilated lesion, intersect body) ---
    try:
        from scipy.ndimage import binary_dilation
        near = binary_dilation(les, iterations=SHELL_ITER) & body
    except Exception as e:
        print(f"[warn] scipy dilation failed ({e}); near=lesion", flush=True)
        near = les & body

    # --- centroid + crop box ---
    xs, ys, zs = np.where(les)
    cx, cy, cz = int(xs.mean()), int(ys.mean()), int(zs.mean())
    X, Y, Z = gt.shape
    print(f"[ok] lesion voxels={les.sum()} centroid=({cx},{cy},{cz})", flush=True)

    # --- correlations ---
    if err is not None:
        rho_les  = spearman(unc[les],  err[les])
        rho_near = spearman(unc[near], err[near])
        print(f"[ok] Spearman(unc, err_data) | lesion-only = {rho_les:+.3f}", flush=True)
        print(f"[ok] Spearman(unc, err_data) | near-lesion = {rho_near:+.3f}  (shell iters={SHELL_ITER})", flush=True)
    else:
        rho_les = rho_near = None

    # --- slicing helpers (return cropped 2d + mask, with body applied) ---
    def crop1(c, n):
        return max(0, c - CROP), min(n, c + CROP)

    def take(axis):
        if axis == 0:      # fix x
            a, b = crop1(cy, Y); e, f = crop1(cz, Z)
            sl = (cx, slice(a, b), slice(e, f))
        elif axis == 1:    # fix y
            a, b = crop1(cx, X); e, f = crop1(cz, Z)
            sl = (slice(a, b), cy, slice(e, f))
        else:              # fix z
            a, b = crop1(cx, X); e, f = crop1(cy, Y)
            sl = (slice(a, b), slice(e, f), cz)
        return gt[sl], unc[sl], (err[sl] if err is not None else None), les[sl], body[sl]

    def prep(img, bmask):
        """mask out-of-body -> NaN; percentile clip on in-body voxels."""
        m = img.astype(np.float32).copy()
        vals = m[bmask]
        hiv = np.percentile(vals, PCLIP) if vals.size else 1.0
        m = np.clip(m, 0, hiv if hiv > 0 else None)
        m[~bmask] = np.nan
        return m

    rows = [("x=%d" % cx, 0), ("y=%d" % cy, 1), ("z=%d" % cz, 2)]
    ncol = 3 if err is not None else 2
    col_titles = ["GT + lesion", "uncertainty", "err_data (recoverable)"][:ncol]
    fig, axes = plt.subplots(3, ncol, figsize=(4*ncol, 12))

    for r, (label, axis) in enumerate(rows):
        g2, u2, e2, m2, b2 = take(axis)
        cmaps = ["gray", "inferno", "viridis"]
        imgs  = [g2, u2, e2][:ncol]
        for c, img in enumerate(imgs):
            ax = axes[r, c] if ncol > 1 else axes[r]
            cmap = plt.get_cmap(cmaps[c]).copy(); cmap.set_bad("black")
            disp = img.T if c == 0 else prep(img, b2).T   # keep GT full (anatomy context)
            ax.imshow(disp, origin="lower", cmap=cmap, aspect="auto")
            ax.contour(m2.T, levels=[0.5], colors="cyan", linewidths=1.0)
            if r == 0: ax.set_title(col_titles[c], fontsize=11)
            if c == 0: ax.set_ylabel(label, fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])

    sup = "activeNAF 005 — uncertainty vs recoverable error (lesion crop, body-masked)"
    if rho_les is not None:
        sup += f"\nSpearman  lesion={rho_les:+.3f}   near-lesion={rho_near:+.3f}"
    fig.suptitle(sup, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_PNG, dpi=140)
    print(f"\n[saved] {OUT_PNG}", flush=True)

if __name__ == "__main__":
    main()