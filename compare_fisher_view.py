"""
compare_fisher_views.py
=======================
Diagnostic control: is the fisher/sens map genuine data-fragility, or just a
density-structure confound?

Key idea: density structure is ~the same at 12 and 50 views, but genuine
data-under-determination should RESOLVE with more views. So compare the
lesion's RELATIVE uncertainty (lesion / non-lesion) at 12 vs 50 views.

  lesion/non ratio DROPS 12->50   => resolves with data  => real fragility
  lesion/non ratio ~ SAME         => view-independent     => density confound

Absolute magnitudes are NOT comparable across view counts (F scales with #rays),
so we only compare the RATIO.

Run from project root:  python compare_fisher_views.py
"""
import os.path as osp, pickle
import numpy as np
from src.evaluation import make_lesion_background

BASE   = "/workspace/activeNAF"
PICKLE = osp.join(BASE, "data/pickles/005.pickle")
SHELL_ITERS, EXCLUDE_ITERS = 3, 1

# (label, 12-view npy, 50-view npy)
PAIRS = [
    ("fisher", "fisher_005/fisher_uncertainty.npy",    "fisher_005_50/fisher_uncertainty.npy"),
    ("sens",   "fisher_005/sens_uncertainty.npy",      "fisher_005_50/sens_uncertainty.npy"),
]

def main():
    with open(PICKLE, "rb") as f:
        d = pickle.load(f)
    lesion, background = make_lesion_background(d["lesion_mask"], SHELL_ITERS, EXCLUDE_ITERS)
    lesion = lesion > 0.5; background = background > 0.5
    nonles = ~lesion

    print(f"{'map':8s} | {'ratio 12v':>10s} {'ratio 50v':>10s} | {'shell 12v':>10s} {'shell 50v':>10s} | verdict")
    print("-"*80)
    for name, p12, p50 in PAIRS:
        p12, p50 = osp.join(BASE, p12), osp.join(BASE, p50)
        if not (osp.exists(p12) and osp.exists(p50)):
            print(f"{name:8s} | (missing: {p12 if not osp.exists(p12) else p50})"); continue
        u12, u50 = np.load(p12).astype(np.float64), np.load(p50).astype(np.float64)
        # lesion / non-lesion relative uncertainty
        r12 = u12[lesion].mean() / u12[nonles].mean()
        r50 = u50[lesion].mean() / u50[nonles].mean()
        # lesion / shell (tighter local reference)
        s12 = u12[lesion].mean() / u12[background].mean()
        s50 = u50[lesion].mean() / u50[background].mean()
        drop = (r12 - r50) / r12 * 100 if r12 else 0.0
        verdict = "FRAGILITY (resolves)" if drop > 15 else ("confound (flat)" if abs(drop) < 8 else "mixed")
        print(f"{name:8s} | {r12:10.3f} {r50:10.3f} | {s12:10.3f} {s50:10.3f} | {verdict}  (lesion/non drop {drop:+.0f}%)")

    print("\ninterpretation:")
    print("  lesion/non ratio drops a lot 12->50  => uncertainty resolves with data => real fragility")
    print("  lesion/non ratio ~ unchanged         => density-structure confound (view-independent)")

if __name__ == "__main__":
    main()