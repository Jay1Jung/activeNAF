"""
debug_projection.py
===================
Diagnose why safe_ax gives ~0 projection at some angles (84, 174, ...).
Projects a constant (ones) volume and checks:
  - geometry params (angle convention / detector)
  - per-angle projection sum in a BATCH call
  - the same problem angles called INDIVIDUALLY (batch-position bug?)
"""
import os.path as osp, pickle
import numpy as np
from src.tigre_ops import safe_ax, geo_params_from_pickle_data

BASE   = "/workspace/activeNAF"
PICKLE = osp.join(BASE, "data/pickles/005.pickle")

def main():
    with open(PICKLE, "rb") as f:
        d = pickle.load(f)
    geo = geo_params_from_pickle_data(d)

    # what does geo look like?
    print("=== geo_params ===")
    try:
        for k in ("DSD","DSO","nDetector","dDetector","nVoxel","dVoxel","mode","accuracy"):
            v = getattr(geo, k, None)
            if v is not None:
                print(f"  {k} = {v}")
    except Exception as e:
        print(f"  (geo introspection failed: {e}); type={type(geo)}")
    # what angles does the pickle store, and in what units?
    for key in ("angles","train","projs"):
        if key in d:
            try:
                a = np.asarray(d[key])
                print(f"  pickle['{key}'] shape={a.shape} "
                      f"{'range='+str((float(a.min()),float(a.max()))) if a.ndim==1 else ''}")
            except Exception:
                print(f"  pickle['{key}'] present (non-array)")

    ones = np.ones(tuple(geo.nVoxel) if hasattr(geo,'nVoxel') else (200,200,310), dtype=np.float32)

    sweep = np.arange(0.0, 180.0, 2.0)
    print("\n=== BATCH: sum of A(ones) per angle (looking for zeros) ===")
    proj = np.asarray(safe_ax(ones, geo, np.deg2rad(sweep)))
    sums = proj.reshape(proj.shape[0], -1).sum(1)
    for ang, s in zip(sweep, sums):
        flag = "  <== NEAR ZERO" if s < 1e-3 * sums.max() else ""
        if flag or ang % 10 == 0:
            print(f"  {ang:6.1f} deg : sum={s:.4e}{flag}")

    print("\n=== INDIVIDUAL calls at the problem angles ===")
    for ang in (6.0, 84.0, 96.0, 174.0, 90.0, 0.0):
        p = np.asarray(safe_ax(ones, geo, np.deg2rad([ang])))
        print(f"  {ang:6.1f} deg : shape={p.shape} sum={p.sum():.4e} "
              f"min={p.min():.3e} max={p.max():.3e}")

    print("\n=== does DEGREES-as-input change anything? (convention check) ===")
    for ang in (84.0, 174.0):
        p_rad = np.asarray(safe_ax(ones, geo, np.deg2rad([ang])))
        p_deg = np.asarray(safe_ax(ones, geo, np.array([ang])))
        print(f"  {ang:6.1f}: sum(rad-input)={p_rad.sum():.4e}  sum(deg-input)={p_deg.sum():.4e}")

if __name__ == "__main__":
    main()