"""
rank_angles_from_U.py
=====================
Cheap decisive test of the "uncertainty map -> which angle" idea, BEFORE
building the full retraining loop.

Forward-project the fisher uncertainty volume U through many candidate angles
(TIGRE line integral) and score each angle by the total uncertainty its rays
traverse:

    score(a) = sum over detector of  A_a( U )

High score = this angle's rays pass through the most currently-uncertain volume
=> most informative to acquire. We sweep 0..180 deg densely and mark the 12
active angles, to see whether U prefers NEW angles (coverage gaps) or has
structure beyond uniform.

Run from project root:  python rank_angles_from_U.py
"""
import os.path as osp, pickle
import numpy as np
from src.tigre_ops import safe_ax, geo_params_from_pickle_data
from src.evaluation import make_lesion_background

BASE     = "/workspace/activeNAF"
U_NPY    = osp.join(BASE, "fisher_005/fisher_uncertainty.npy")
PICKLE   = osp.join(BASE, "data/pickles/005.pickle")
ACTIVE_DEG = [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165]
SWEEP_DEG  = np.arange(0.0, 180.0, 2.0)
OUT_PNG    = osp.join(BASE, "angle_scores_from_U.png")

def main():
    U = np.load(U_NPY).astype(np.float32)
    with open(PICKLE, "rb") as f:
        d = pickle.load(f)
    geo = geo_params_from_pickle_data(d)
    # lesion+shell mask (path is flat across angle, so NO geometry control needed)
    lesion, background = make_lesion_background(d["lesion_mask"], 3, 1)
    roi = ((np.asarray(lesion) > 0.5) | (np.asarray(background) > 0.5)).astype(np.float32)
    U_les = U * roi
    print(f"[U] shape={U.shape} mean={U.mean():.3e}  roi voxels={int(roi.sum())}", flush=True)

    angles = np.deg2rad(SWEEP_DEG)
    raw  = np.asarray(safe_ax(U,     geo, angles)).reshape(len(angles), -1).sum(1)  # full U
    rles = np.asarray(safe_ax(U_les, geo, angles)).reshape(len(angles), -1).sum(1)  # lesion-only U

    def norm(x): return (x - x.min()) / (x.max() - x.min() + 1e-12)
    s      = norm(raw)     # full-U angle preference
    s_les  = norm(rles)    # lesion-restricted-U angle preference
    s_raw  = s             # (kept for print compatibility)
    s_path = s_les         # second curve = lesion-U
    print("\n[test] full-U vs lesion-U angle preference:", flush=True)
    print("       if they peak at DIFFERENT angles => lesion has directional info (headroom).", flush=True)
    print("       if SAME => no lesion-specific angle signal.", flush=True)

    print("\nangle    full   lesion   active?   (bar = lesion-U)")
    for i, ang in enumerate(SWEEP_DEG):
        mark = "  <-- ACTIVE" if any(abs(ang - a) < 1.0 for a in ACTIVE_DEG) else ""
        bar = "#" * int(s_les[i] * 40)
        print(f"  {ang:6.1f}  {s[i]:5.3f}  {s_les[i]:5.3f}   {bar}{mark}", flush=True)

    def top5(score, tag):
        print(f"\ntop-5 NON-active candidate angles by {tag}:")
        shown = 0
        for k in np.argsort(-score):
            ang = SWEEP_DEG[k]
            if any(abs(ang - a) < 1.0 for a in ACTIVE_DEG):
                continue
            print(f"  {ang:6.1f} deg   score(norm)={norm(score)[k]:.3f}", flush=True)
            shown += 1
            if shown >= 5:
                break
    top5(raw,  "FULL-U projection")
    top5(rles, "LESION-U projection")
    # do they agree? rank correlation between the two angle preferences
    ru = np.argsort(np.argsort(raw)); rl = np.argsort(np.argsort(rles))
    print(f"\n[agreement] Spearman(full-U angles, lesion-U angles) = "
          f"{np.corrcoef(ru, rl)[0,1]:+.3f}  (near 1 => same angles => no lesion-specific signal)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(11, 4))
        plt.plot(SWEEP_DEG, s,     "-",  lw=1.8, label="full U")
        plt.plot(SWEEP_DEG, s_les, "-",  lw=1.8, label="lesion+shell U")
        for a in ACTIVE_DEG:
            plt.axvline(a, color="r", ls="--", lw=0.7, alpha=0.4)
        plt.xlabel("angle (deg)"); plt.ylabel("U-projection score (norm)"); plt.legend(fontsize=9)
        plt.title("angle preference: full U vs lesion U  (different peaks = lesion directional info)")
        plt.tight_layout(); plt.savefig(OUT_PNG, dpi=140)
        print(f"\n[saved] {OUT_PNG}", flush=True)
    except Exception as e:
        print(f"[warn] plot skipped: {e}", flush=True)

if __name__ == "__main__":
    main()