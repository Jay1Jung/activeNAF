"""
parallel_bias_test.py
=====================
Decisive test of the hypothesis that Gaussian posterior variance is BLIND to the
bias component of reconstruction error, run on REAL anatomy (not a synthetic
prior sample), using an EXACT explicit parallel-beam operator (no swap-probe,
no NAF, no cone-beam).

Why parallel-beam:
  - each axial slice decouples into an independent 2D Radon problem, so we can
    build A explicitly and invert (A^T A + lambda L) directly.
  - real head-and-neck slice + embedded lesion => a genuine non-prior-sample
    object, which is exactly the regime where the bias argument bites.

Linear-Gaussian model:
    b = A x_true + eps,   eps ~ N(0, sigma^2 I)
    x_hat = (A^T A + lambda L)^{-1} A^T b            (Tikhonov / MAP, smoothness prior L)

Let  M = A^T A + lambda L.  Then the error decomposes EXACTLY as
    e = x_hat - x_true
      = -lambda * M^{-1} L x_true      (BIAS  term, sigma-independent)
      + M^{-1} A^T eps                 (NOISE term, ~ sigma)

Posterior covariance (Bayesian linear-Gaussian):   Sigma = sigma^2 M^{-1}
    -> the uncertainty map we score is  diag(Sigma) = sigma^2 * diag(M^{-1}).

Exact per-pixel expected squared error (over noise draws, fixed object):
    E[e^2] = bias^2 + diag(sandwich),   sandwich = sigma^2 M^{-1} A^T A M^{-1}

Everything above is computed ANALYTICALLY (no Monte-Carlo) because A, L, x_true,
sigma are all known. That makes the result maximally decisive.

Central question:  does diag(Sigma) correlate with E[e^2] ?
  - If bias dominates (sparse / limited-angle, low noise): expected NO
    (posterior variance cannot see bias) -> hypothesis (B) confirmed on real anatomy.
  - Sigma-sweep: as sigma grows, noise term overtakes bias; if correlation
    recovers only there, the method merely maps aleatoric noise.

Dependencies:  numpy, scipy, matplotlib.  (No astra / skimage / torch.)

Usage:
    python parallel_bias_test.py            # uses CONFIG below
    (edit CONFIG for pickle path, resolution, angle setup, lambda, sigma, sweep)
"""

import os
import os.path as osp
import pickle
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
from scipy.stats import spearmanr, pearsonr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================== CONFIG ============================== #
CONFIG = dict(
    pickle_path = "/workspace/activeNAF/data/pickles/005.pickle",
    out_dir     = "/workspace/activeNAF/parallel_bias_005",

    # ---- geometry / resolution ----
    N           = 96,          # reconstruction grid is N x N (exact inverse cost ~ (N^2)^2 memory)
    crop        = 128,         # crop this many native voxels around the lesion, THEN resize to N
    # If crop is None the whole slice is downsampled to N (lesion may vanish -> keep crop).

    # ---- sparse / limited-angle acquisition (bias MUST exist) ----
    n_angles       = 30,       # number of parallel projection angles
    angle_range_deg = 180.0,   # full 180 => sparse-view; set e.g. 120 for a limited-angle wedge
    angle_start_deg = 0.0,

    # ---- inverse problem ----
    lam         = 1e-2,        # lambda: smoothness-prior weight (L = graph Laplacian)
    sigma       = 1e-2,        # noise std of projections (in the same units as A x_true)
    ridge       = 1e-8,        # tiny Tikhonov floor for numerical PD safety

    # ---- ROI thresholds (mu-domain percentiles inside the object) ----
    bone_pct    = 90.0,        # voxels above this intensity percentile -> "bone" ROI
    soft_lo_pct = 40.0,        # "soft tissue" band
    soft_hi_pct = 70.0,
    air_pct     = 20.0,        # object = above this percentile (exclude air/background)

    # ---- sigma sweep for the correlation-recovery curve ----
    sigma_sweep = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0],

    seed        = 0,
)


# ============================== operators ============================== #
def build_parallel_matrix(N, angles_rad, n_det=None):
    """
    Explicit pixel-driven parallel-beam forward operator A.

    Image is N x N with pixel centers on a centered grid. For angle theta a pixel
    at (x, y) projects to detector coordinate t = x cos(theta) + y sin(theta);
    its value is split onto the two nearest detector bins by linear interpolation.

    Returns (A, n_det):
      A : scipy CSR, shape (n_angles * n_det, N*N)
      x is flattened row-major (i * N + j), i indexes the first image axis.
    """
    angles_rad = np.asarray(angles_rad, dtype=np.float64)
    n_ang = angles_rad.shape[0]

    if n_det is None:
        n_det = int(np.ceil(N * np.sqrt(2.0))) + 2   # cover the corners
    det_center = (n_det - 1) / 2.0

    # centered pixel coordinates
    c = (N - 1) / 2.0
    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    xs = (ii.ravel() - c).astype(np.float64)     # first axis -> x
    ys = (jj.ravel() - c).astype(np.float64)     # second axis -> y
    col = (ii.ravel() * N + jj.ravel()).astype(np.int64)

    rows = []
    cols = []
    vals = []
    for a, th in enumerate(angles_rad):
        t = xs * np.cos(th) + ys * np.sin(th) + det_center   # [N*N]
        t0 = np.floor(t).astype(np.int64)
        w1 = t - t0
        w0 = 1.0 - w1
        base = a * n_det

        for tb, w in ((t0, w0), (t0 + 1, w1)):
            valid = (tb >= 0) & (tb < n_det) & (w > 0)
            rows.append(base + tb[valid])
            cols.append(col[valid])
            vals.append(w[valid])

    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    vals = np.concatenate(vals)
    A = sp.coo_matrix((vals, (rows, cols)),
                      shape=(n_ang * n_det, N * N)).tocsr()
    return A, n_det


def build_laplacian(N):
    """2D graph Laplacian (5-point, Neumann boundary) as a sparse (N*N, N*N) PSD matrix."""
    # 1D second-difference with Neumann (reflecting) boundaries
    main = 2.0 * np.ones(N)
    main[0] = 1.0
    main[-1] = 1.0
    D1 = sp.diags([main, -np.ones(N - 1), -np.ones(N - 1)], [0, 1, -1], format="csr")
    I = sp.identity(N, format="csr")
    L = sp.kron(D1, I) + sp.kron(I, D1)
    return L.tocsr()


# ============================== data ============================== #
def _resize2d(arr, N, order=1):
    """Lightweight resize to N x N without pulling in skimage (uses scipy.ndimage.zoom)."""
    from scipy.ndimage import zoom
    zy = N / arr.shape[0]
    zx = N / arr.shape[1]
    return zoom(arr, (zy, zx), order=order)


def load_slice(pickle_path, N, crop):
    """
    Pick the axial slice with the most lesion voxels, optionally crop around the
    lesion, resize image (linear) and lesion mask (max-preserving) to N x N.
    Returns image2d (N,N) float, lesion2d (N,N) bool.
    """
    with open(pickle_path, "rb") as f:
        d = pickle.load(f)
    image = np.asarray(d["image"], dtype=np.float64)          # (x, y, z)
    lesion = np.asarray(d["lesion_mask"]) > 0.5

    z = int(np.argmax(lesion.sum(axis=(0, 1))))
    img2d = image[:, :, z]
    les2d = lesion[:, :, z]
    if les2d.sum() == 0:
        raise RuntimeError("selected slice has no lesion voxels")

    if crop is not None:
        yy, xx = np.where(les2d)
        cy, cx = int(round(yy.mean())), int(round(xx.mean()))
        h = crop // 2
        y0 = max(0, min(img2d.shape[0] - crop, cy - h))
        x0 = max(0, min(img2d.shape[1] - crop, cx - h))
        img2d = img2d[y0:y0 + crop, x0:x0 + crop]
        les2d = les2d[y0:y0 + crop, x0:x0 + crop]

    img_r = _resize2d(img2d, N, order=1)
    # max-preserving downsample for the mask so a tiny lesion never disappears
    les_r = _resize2d(les2d.astype(np.float64), N, order=1) > 0.25
    if les_r.sum() == 0:                      # fallback: keep the single hottest pixel
        les_r = _resize2d(les2d.astype(np.float64), N, order=0) > 0.5
    return img_r.astype(np.float64), les_r


def build_rois(image_flat, lesion_flat, cfg):
    """object / lesion / bone / soft-tissue boolean masks over flattened pixels."""
    obj = image_flat > np.percentile(image_flat, cfg["air_pct"])
    inside = obj & (~lesion_flat)
    vals = image_flat[inside]
    bone = inside & (image_flat > np.percentile(vals, cfg["bone_pct"]))
    soft = inside & (image_flat > np.percentile(vals, cfg["soft_lo_pct"])) \
                  & (image_flat < np.percentile(vals, cfg["soft_hi_pct"]))
    return dict(object=obj, lesion=lesion_flat.copy(), bone=bone, soft=soft)


# ============================== exact solve ============================== #
def solve_exact(A, L, x_true, lam, sigma, ridge):
    """
    Compute all exact quantities. Dense inverse of M (size N^2 x N^2).
    Returns a dict of per-pixel arrays and one sampled reconstruction.
    """
    n = A.shape[1]
    AtA = (A.T @ A).toarray()
    M = AtA + lam * L.toarray() + ridge * np.eye(n)

    # exact inverse via Cholesky
    cfac = sla.cho_factor(M, lower=True, check_finite=False)
    Minv = sla.cho_solve(cfac, np.eye(n), check_finite=False)   # dense N^2 x N^2

    # --- bias term:  -lam * Minv L x_true ---
    bias = -lam * (Minv @ (L @ x_true))

    # --- posterior variance:  diag(Sigma) = sigma^2 diag(Minv) ---
    sigma_var = (sigma ** 2) * np.diag(Minv)

    # --- sandwich (true noise variance of x_hat): sigma^2 diag(Minv AtA Minv) ---
    #     diag(Minv AtA Minv) = sum over k of (Minv AtA)_{ik} Minv_{ki}
    MinvAtA = Minv @ AtA
    sandwich = (sigma ** 2) * np.einsum("ij,ji->i", MinvAtA, Minv)

    # --- exact expected squared error ---
    e2_expected = bias ** 2 + sandwich

    # --- one sampled reconstruction (for visualization / identity check) ---
    rng = np.random.default_rng(0)
    eps = rng.normal(0.0, sigma, size=A.shape[0])
    b = A @ x_true + eps
    x_hat = Minv @ (A.T @ b)
    e_sample = x_hat - x_true
    noise_sample = Minv @ (A.T @ eps)

    return dict(
        Minv_diag=np.diag(Minv),
        sigma_var=sigma_var,
        sandwich=sandwich,
        bias=bias,
        e2_expected=e2_expected,
        x_hat=x_hat,
        e_sample=e_sample,
        noise_sample=noise_sample,
        AtA=AtA, Minv=Minv,          # kept for the sigma-sweep (avoid recompute)
        L=L, x_true=x_true,
    )


# ============================== correlations ============================== #
def _corr(x, y, mask):
    xm, ym = x[mask], y[mask]
    if xm.size < 3 or np.std(xm) == 0 or np.std(ym) == 0:
        return float("nan"), float("nan")
    return spearmanr(xm, ym)[0], pearsonr(xm, ym)[0]


def correlation_table(res, rois):
    """Correlate posterior variance against error components, per ROI."""
    sv = res["sigma_var"]
    e2 = res["e2_expected"]
    bias2 = res["bias"] ** 2
    sw = res["sandwich"]

    comparisons = [
        ("sigma_var vs E[e^2]",   sv, e2),
        ("sigma_var vs bias^2",   sv, bias2),
        ("sigma_var vs sandwich", sv, sw),
        ("sandwich  vs E[e^2]",   sw, e2),   # correct predictor sanity check
    ]
    lines = []
    header = f"{'comparison':24s} | " + " | ".join(f"{k:>16s}" for k in rois)
    lines.append(header)
    lines.append("-" * len(header))
    table = {}
    for name, x, y in comparisons:
        row = {}
        cells = []
        for roi_name, mask in rois.items():
            sp_, pe_ = _corr(x, y, mask)
            row[roi_name] = (sp_, pe_)
            cells.append(f"{sp_:+6.3f}/{pe_:+6.3f}")
        table[name] = row
        lines.append(f"{name:24s} | " + " | ".join(f"{c:>16s}" for c in cells))
    lines.append("\n(values are Spearman/Pearson; ROI columns)")
    return "\n".join(lines), table


def bias_vs_noise_dominance(res, rois):
    """Report which term dominates E[e^2] per ROI (mean bias^2 vs mean sandwich)."""
    bias2 = res["bias"] ** 2
    sw = res["sandwich"]
    lines = ["\n[dominance] mean bias^2 vs mean noise-var (sandwich), per ROI:"]
    for roi_name, mask in rois.items():
        if mask.sum() == 0:
            continue
        mb = float(bias2[mask].mean())
        mn = float(sw[mask].mean())
        frac = mb / (mb + mn + 1e-30)
        lines.append(f"  {roi_name:8s}: bias^2={mb:.3e}  noise={mn:.3e}  "
                     f"bias fraction={frac:5.1%}")
    return "\n".join(lines)


def sigma_sweep(res, rois, A, lam, sigma_list):
    """
    For each sigma, recompute E[e^2] = bias^2 + sigma^2 diag(Minv AtA Minv) and
    correlate diag(Sigma)=sigma^2 diag(Minv) against it. bias is sigma-independent,
    so only the noise share scales. Returns dict roi -> list of spearman.
    """
    Minv = res["Minv"]; AtA = res["AtA"]; bias = res["bias"]
    minv_diag = res["Minv_diag"]
    sandwich_unit = np.einsum("ij,ji->i", Minv @ AtA, Minv)   # sigma-independent part
    bias2 = bias ** 2

    out = {roi: [] for roi in rois}
    for s in sigma_list:
        sv = (s ** 2) * minv_diag
        e2 = bias2 + (s ** 2) * sandwich_unit
        for roi, mask in rois.items():
            sp_, _ = _corr(sv, e2, mask)
            out[roi].append(sp_)
    return out


# ============================== plotting ============================== #
def save_maps(res, rois, N, out_dir):
    def m(v):
        img = np.full(N * N, np.nan)
        img[rois["object"]] = v[rois["object"]]
        return img.reshape(N, N)

    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    panels = [
        ("x_true",              res["x_true"]),
        ("x_hat (sampled)",     res["x_hat"]),
        ("|e| (sampled)",       np.abs(res["e_sample"])),
        ("sigma_var = diag(Sigma)", res["sigma_var"]),
        ("bias^2",              res["bias"] ** 2),
        ("sandwich (noise var)",res["sandwich"]),
    ]
    for a, (title, v) in zip(ax.ravel(), panels):
        im = a.imshow(m(v), cmap="viridis")
        a.set_title(title); a.axis("off")
        plt.colorbar(im, ax=a, fraction=0.046)
    # lesion contour on every panel
    les_img = rois["lesion"].reshape(N, N)
    for a in ax.ravel():
        a.contour(les_img, colors="red", linewidths=0.6)
    plt.tight_layout()
    plt.savefig(osp.join(out_dir, "maps.png"), dpi=110)
    plt.close()


def save_scatter(res, rois, out_dir):
    sv = res["sigma_var"]; e2 = res["e2_expected"]
    bias2 = res["bias"] ** 2
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    for roi, color in [("bone", "steelblue"), ("soft", "seagreen"), ("lesion", "crimson")]:
        mk = rois[roi]
        if mk.sum() == 0:
            continue
        ax[0].scatter(sv[mk], e2[mk], s=8, alpha=0.5, color=color, label=roi)
        ax[1].scatter(sv[mk], bias2[mk], s=8, alpha=0.5, color=color, label=roi)
    ax[0].set_xlabel("posterior variance diag(Sigma)"); ax[0].set_ylabel("E[e^2]")
    ax[0].set_title("posterior variance vs expected error"); ax[0].legend()
    ax[1].set_xlabel("posterior variance diag(Sigma)"); ax[1].set_ylabel("bias^2")
    ax[1].set_title("posterior variance vs bias^2"); ax[1].legend()
    for a in ax:
        a.set_xscale("log"); a.set_yscale("log")
    plt.tight_layout()
    plt.savefig(osp.join(out_dir, "scatter.png"), dpi=110)
    plt.close()


def save_sweep(sweep, sigma_list, out_dir):
    fig, ax = plt.subplots(figsize=(7, 5))
    for roi, color in [("object", "black"), ("bone", "steelblue"),
                       ("soft", "seagreen"), ("lesion", "crimson")]:
        if roi in sweep:
            ax.plot(sigma_list, sweep[roi], "o-", color=color, label=roi)
    ax.set_xscale("log")
    ax.set_xlabel("noise sigma"); ax.set_ylabel("Spearman( diag(Sigma), E[e^2] )")
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    ax.set_title("does posterior variance predict error as noise grows?")
    ax.legend()
    plt.tight_layout()
    plt.savefig(osp.join(out_dir, "sigma_sweep.png"), dpi=110)
    plt.close()


# ============================== main ============================== #
def main(cfg=CONFIG):
    os.makedirs(cfg["out_dir"], exist_ok=True)
    np.random.seed(cfg["seed"])

    N = cfg["N"]
    print(f"[load] {cfg['pickle_path']}  (N={N}, crop={cfg['crop']})")
    img2d, les2d = load_slice(cfg["pickle_path"], N, cfg["crop"])
    x_true = img2d.ravel()
    lesion_flat = les2d.ravel()
    print(f"[data] lesion pixels after resize: {int(lesion_flat.sum())} / {N*N}")

    angles = np.deg2rad(
        cfg["angle_start_deg"] +
        np.linspace(0, cfg["angle_range_deg"], cfg["n_angles"], endpoint=False)
    )
    A, n_det = build_parallel_matrix(N, angles)
    L = build_laplacian(N)
    print(f"[geom] A: {A.shape}  (n_angles={cfg['n_angles']}, n_det={n_det}, "
          f"range={cfg['angle_range_deg']} deg)")

    print(f"[solve] exact inverse of M ({N*N} x {N*N}) ...")
    res = solve_exact(A, L, x_true, cfg["lam"], cfg["sigma"], cfg["ridge"])

    # sanity: decomposition identity  e = bias + noise (sampled)
    ident = np.max(np.abs(res["e_sample"] - (res["bias"] + res["noise_sample"])))
    print(f"[check] max|e - (bias+noise)| = {ident:.2e}  (should be ~1e-10)")

    rois = build_rois(x_true, lesion_flat, cfg)
    for k, v in rois.items():
        print(f"[roi] {k:8s}: {int(v.sum())} px")

    table_str, _ = correlation_table(res, rois)
    dom_str = bias_vs_noise_dominance(res, rois)
    print("\n" + table_str)
    print(dom_str)

    sweep = sigma_sweep(res, rois, A, cfg["lam"], cfg["sigma_sweep"])

    # ---- save everything ----
    save_maps(res, rois, N, cfg["out_dir"])
    save_scatter(res, rois, cfg["out_dir"])
    save_sweep(sweep, cfg["sigma_sweep"], cfg["out_dir"])
    with open(osp.join(cfg["out_dir"], "summary.txt"), "w") as f:
        f.write(f"pickle: {cfg['pickle_path']}\n")
        f.write(f"N={N} crop={cfg['crop']} n_angles={cfg['n_angles']} "
                f"range={cfg['angle_range_deg']} lam={cfg['lam']} sigma={cfg['sigma']}\n")
        f.write(f"lesion px: {int(lesion_flat.sum())}\n\n")
        f.write(table_str + "\n" + dom_str + "\n\n")
        f.write("sigma sweep  Spearman(diag Sigma, E[e^2]):\n")
        f.write("sigma      : " + " ".join(f"{s:9.2e}" for s in cfg["sigma_sweep"]) + "\n")
        for roi in ("object", "bone", "soft", "lesion"):
            f.write(f"{roi:10s} : " +
                    " ".join(f"{v:+9.3f}" for v in sweep[roi]) + "\n")

    print(f"\n[done] results in {cfg['out_dir']}")
    return res, rois, sweep


if __name__ == "__main__":
    main()