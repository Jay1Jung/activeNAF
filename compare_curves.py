"""
compare_curves.py
=================
Load all acq_curve_*.csv and compare lesion detectability (crc, cnr_ratio)
vs #views across selection strategies. Prints a table and saves a plot.

Run from project root:  python compare_curves.py
"""
import glob, os.path as osp, csv
import numpy as np

BASE   = "/workspace/activeNAF"
CEIL_CRC = None   # set to the 50-view crc if you have it, to draw the ceiling line
OUT_PNG  = osp.join(BASE, "acq_curves.png")
METRICS  = ["crc", "cnr_ratio", "roi_psnr"]

def load(path):
    rows = list(csv.DictReader(open(path)))
    d = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    return d

def main():
    files = sorted(glob.glob(osp.join(BASE, "acq_curve_*.csv")))
    if not files:
        print("no acq_curve_*.csv found"); return
    curves = {}
    for f in files:
        name = osp.basename(f).replace("acq_curve_", "").replace(".csv", "")
        curves[name] = load(f)
        print(f"[load] {name}: {len(curves[name]['n_views'])} points  "
              f"views {curves[name]['n_views'].min():.0f}..{curves[name]['n_views'].max():.0f}")

    for metric in METRICS:
        if not all(metric in c for c in curves.values()): continue
        print(f"\n=== {metric} vs n_views ===")
        allv = sorted(set(int(v) for c in curves.values() for v in c["n_views"]))
        hdr = "views | " + " | ".join(f"{n:>18s}" for n in curves)
        print(hdr); print("-"*len(hdr))
        for v in allv:
            cells = []
            for c in curves.values():
                idx = np.where(c["n_views"].astype(int) == v)[0]
                cells.append(f"{c[metric][idx[0]]:18.4f}" if len(idx) else " "*18)
            print(f"{v:5d} | " + " | ".join(cells))

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len([m for m in METRICS if all(m in c for c in curves.values())]),
                                 figsize=(14, 4))
        if not hasattr(axes, "__len__"): axes = [axes]
        mi = 0
        for metric in METRICS:
            if not all(metric in c for c in curves.values()): continue
            ax = axes[mi]; mi += 1
            for name, c in curves.items():
                o = np.argsort(c["n_views"])
                ax.plot(c["n_views"][o], c[metric][o], "-o", ms=3, label=name)
            if metric == "crc" and CEIL_CRC:
                ax.axhline(CEIL_CRC, color="k", ls="--", lw=1, label="50v ceiling")
            ax.set_xlabel("n_views"); ax.set_ylabel(metric); ax.set_title(metric); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(OUT_PNG, dpi=140)
        print(f"\n[saved] {OUT_PNG}")
    except Exception as e:
        print(f"[warn] plot skipped: {e}")

if __name__ == "__main__":
    main()