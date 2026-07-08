"""
autocorr_sigma.py
=================
Derive a data-driven sigma range for the perturbation field, WITHOUT using the
lesion mask (blind). We measure the spatial autocorrelation length of the
reconstruction along each axis: the shift distance (in voxels) at which the
normalized autocorrelation drops to 1/e (~0.368).

- lower bound of useful sigma  ~ a few voxels (below this, blur ~ high-freq,
  averaged out by projection anyway)
- upper bound  ~ the autocorrelation length (above this, the blob is a global
  brightness shift, not structure)

The lesion region is EXCLUDED from the statistics so the scale is set by the
surrounding tissue, not the target we later score on.

Run from project root:  python autocorr_sigma.py
"""
import os.path as osp
import glob
import pickle
import numpy as np
from scipy.ndimage import binary_dilation

EVAL_GLOB   = "/workspace/activeNAF/logs/headneck_uniform12_005/eval/views_012_epoch_*"
PICKLE_PATH = "/workspace/activeNAF/data/pickles/005.pickle"
LESION_GUARD_ITERS = 3          # dilate lesion before excluding, to be safe
MAX_SHIFT   = 60                # how far (voxels) to probe the autocorrelation


def latest_eval_dir(glob_pat):
    for d in reversed(sorted(glob.glob(glob_pat))):
        if osp.exists(osp.join(d, "image_pred.npy")):
            return d
    raise FileNotFoundError(glob_pat)


def autocorr_length_axis(vol, mask_valid, axis, max_shift):
    """
    Normalized autocorrelation vs shift along `axis`, over valid voxels only.
    Returns (shifts, corr[shifts]) and the 1/e crossing (interpolated).
    """
    v = vol.astype(np.float64)
    # zero-mean over valid region
    mu = v[mask_valid].mean()
    vc = (v - mu)
    var = (vc[mask_valid] ** 2).mean()
    if var <= 0:
        return None

    shifts = np.arange(0, max_shift + 1)
    corr = np.empty(len(shifts), dtype=np.float64)
    for i, s in enumerate(shifts):
        if s == 0:
            corr[i] = 1.0
            continue
        a = np.take(vc, np.arange(0, vc.shape[axis] - s), axis=axis)
        b = np.take(vc, np.arange(s, vc.shape[axis]), axis=axis)
        # valid where BOTH positions are valid
        ma = np.take(mask_valid, np.arange(0, mask_valid.shape[axis] - s), axis=axis)
        mb = np.take(mask_valid, np.arange(s, mask_valid.shape[axis]), axis=axis)
        m = ma & mb
        if m.sum() == 0:
            corr[i] = np.nan
            continue
        corr[i] = (a * b)[m].mean() / var

    # 1/e crossing (first shift where corr drops below 1/e), linear-interpolated
    thr = 1.0 / np.e
    cross = None
    for i in range(1, len(shifts)):
        if corr[i] < thr <= corr[i - 1]:
            # interpolate between i-1 and i
            c0, c1 = corr[i - 1], corr[i]
            frac = (c0 - thr) / (c0 - c1 + 1e-12)
            cross = shifts[i - 1] + frac
            break
    return shifts, corr, cross


def main():
    eval_dir = latest_eval_dir(EVAL_GLOB)
    pred = np.load(osp.join(eval_dir, "image_pred.npy")).astype(np.float32)
    gt   = np.load(osp.join(eval_dir, "image_gt.npy")).astype(np.float32)
    print(f"[load] {eval_dir}")
    print(f"[load] pred {pred.shape}, gt {gt.shape}")

    with open(PICKLE_PATH, "rb") as f:
        d = pickle.load(f)
    lesion = np.asarray(d["lesion_mask"]) > 0.5
    lesion_guard = binary_dilation(lesion, iterations=LESION_GUARD_ITERS)

    # valid = everything except lesion+guard, and only inside the object
    # (object ~ where gt has meaningful attenuation; use a loose threshold)
    obj = gt > (0.05 * gt.max())
    valid = obj & (~lesion_guard)
    print(f"[valid] object voxels excl. lesion guard: {int(valid.sum())} "
          f"({100*valid.sum()/valid.size:.1f}% of volume)")

    for name, vol in [("PRED (12-view)", pred), ("GT", gt)]:
        print(f"\n=== autocorrelation length: {name} ===")
        crossings = []
        for axis, axname in [(0, "x"), (1, "y"), (2, "z")]:
            res = autocorr_length_axis(vol, valid, axis, MAX_SHIFT)
            if res is None:
                print(f"  axis {axname}: (no variance)")
                continue
            shifts, corr, cross = res
            cstr = f"{cross:.2f}" if cross is not None else f">{MAX_SHIFT}"
            crossings.append(cross if cross is not None else MAX_SHIFT)
            # print a compact corr profile
            prof = "  ".join(f"{s}:{corr[s]:.2f}" for s in [1, 2, 4, 8, 16] if s < len(corr))
            print(f"  axis {axname}: 1/e length = {cstr:>6} voxels   | {prof}")
        if crossings:
            L = float(np.mean(crossings))
            print(f"  --> mean autocorr length ~ {L:.2f} voxels")
            print(f"  --> suggested sigma range: [~2, ~{L:.0f}]  "
                  f"(octaves within this, e.g. {octaves(2, L)})")


def octaves(lo, hi):
    vals = []
    s = lo
    while s <= hi + 1e-6:
        vals.append(int(round(s)))
        s *= 2
    return vals


if __name__ == "__main__":
    main()