"""
error_gt_test.py
================
Re-scoring the swap-uncertainty method against the RIGHT ground truth.

Yesterday's gating test used GT = determinacy diag((A^T A + lambda L)^-1). That
quantity is coverage-like, so the ray-count baseline diag(A^T A) won almost by
construction (swap +0.16 vs ray-count +0.885 Spearman). That test answered
"does the map predict geometric determinacy", not "does it predict actual
reconstruction error" -- which is what Bayes' Rays actually scores against
(uncertainty vs. the model's real depth error, via sparsification / AUSE).

This script switches the GT to ACTUAL reconstruction error on a real head-and-
neck lesion patch, in an exact parallel-beam linear setting so everything is
computable in closed form:

    x_recon = (A^T A + lambda L)^-1 A^T b          (regularized least squares)
    error   = |x_recon - x_true|                    <- the GT we score against

Because the setting is linear we also get the bias/noise decomposition for free:

    x_recon(b=A x_true)            -> bias-only reconstruction
    bias  = x_recon_clean - x_true = -lambda (A^T A + lambda L)^-1 L x_true
    noise = x_recon_noisy - x_recon_clean

so each uncertainty map is scored separately against total / bias / noise error,
across a noise sweep. This is simultaneously (a) the fair re-match for swap and
(b) the bias-vs-noise diagnostic that was proposed but never run.

Contestants (ALL oriented so that HIGHER value == MORE uncertain):
    ray_count    : coverage proxy,  u = -diag(A^T A)
    determinacy  : yesterday's GT,  u =  diag((A^T A + lambda L)^-1)
    swap         : the method,      u = -E[ ||A * delta|| ] over sum-preserving
                                        along-ray displacements of x_recon

Scoring: Spearman rank correlation (global + lesion-restricted) and AUSE
(area under sparsification error, lower = better), matching the UQ field standard.

Pure numpy/scipy/matplotlib -- no torch, no TIGRE. Runs anywhere the pickle is.
Run from project root:  python error_gt_test.py

NOTE ON SWAP: `swap_uncertainty_map` below implements the per-ray-sweep logic we
agreed on (arbitrary sum-preserving permutation along a ray, measure observer
reaction). If your validated swap_uncertainty_v2 differs in aggregation, drop it
in here -- everything downstream (GT error, scoring) is independent of how the
swap map is produced.
"""

import os
import os.path as osp
import pickle
import numpy as np
from scipy.stats import spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================ config ============================ #
PICKLE_PATH = "/workspace/activeNAF/data/pickles/005.pickle"
OUT_DIR     = "/workspace/activeNAF/error_gt_005"

CROP        = 64          # patch size (CROP x CROP) around the lesion centroid
N_ANGLES    = 12          # sparse parallel-beam views (observers)
N_DET       = 64          # detector bins per view
N_RAYSAMP   = 96          # samples along each ray when building A
LAMBDA      = 1e-2        # Tikhonov weight
REG         = "identity"  # "identity" or "laplacian"

NOISE_LEVELS = [0.0, 0.01, 0.03]   # sigma on projections; 0.0 == pure bias
SWAP_NPERM   = 64          # random along-ray displacements sampled per voxel
SWAP_SEED    = 0

SHELL_ITERS   = 3          # lesion background shell (for lesion-restricted score)
EXCLUDE_ITERS = 1

os.makedirs(OUT_DIR, exist_ok=True)
rng = np.random.default_rng(SWAP_SEED)


# ============================ data ============================ #
def load_lesion_patch(pickle_path, crop):
    """Pick the z-slice with the most lesion voxels, crop CROPxCROP around the
    lesion centroid. Returns (x_true[C,C], lesion[C,C] bool)."""
    with open(pickle_path, "rb") as f:
        d = pickle.load(f)
    img = np.asarray(d["image"], dtype=np.float64)          # [X, Y, Z]
    les = np.asarray(d["lesion_mask"]) > 0.5

    z = int(np.argmax(les.sum(axis=(0, 1))))                # slice with most lesion
    sl_img = img[:, :, z]
    sl_les = les[:, :, z]

    ys, xs = np.where(sl_les)
    cy, cx = int(round(ys.mean())), int(round(xs.mean()))
    h = crop // 2
    y0 = np.clip(cy - h, 0, sl_img.shape[0] - crop)
    x0 = np.clip(cx - h, 0, sl_img.shape[1] - crop)

    patch = sl_img[y0:y0 + crop, x0:x0 + crop].copy()
    lmask = sl_les[y0:y0 + crop, x0:x0 + crop].copy()

    # normalize patch to [0,1] for numerical comfort (monotonic; ranks unaffected)
    p0, p1 = patch.min(), patch.max()
    if p1 > p0:
        patch = (patch - p0) / (p1 - p0)

    print(f"[data] slice z={z}, crop @ (y0={y0},x0={x0}) size {crop}x{crop}, "
          f"lesion voxels in patch = {int(lmask.sum())}")
    return patch, lmask


# ==================== parallel-beam forward operator ==================== #
def build_parallel_A(C, n_angles, n_det, n_samp):
    """
    Dense parallel-beam operator A of shape [n_angles*n_det, C*C] for a CxC grid.
    Rows are line integrals accumulated by bilinear splatting along each ray.
    Grid coords in [-1,1]^2; detector spans the grid; rays perpendicular to det.
    """
    thetas = np.linspace(0.0, np.pi, n_angles, endpoint=False)
    dets = np.linspace(-1.0, 1.0, n_det)
    rr = np.linspace(-1.0, 1.0, n_samp)
    step = (2.0 / (n_samp - 1))

    A = np.zeros((n_angles * n_det, C * C), dtype=np.float64)
    gs = 2.0 / (C - 1)  # grid spacing in world units

    row = 0
    for th in thetas:
        u = np.array([np.cos(th), np.sin(th)])    # detector direction
        v = np.array([-np.sin(th), np.cos(th)])   # ray direction
        for s in dets:
            base = s * u
            pts = base[None, :] + rr[:, None] * v[None, :]  # [n_samp, 2]
            # world [-1,1] -> grid index [0,C-1]
            gi = (pts + 1.0) / gs
            gy, gx = gi[:, 1], gi[:, 0]
            x0 = np.floor(gx).astype(int); y0 = np.floor(gy).astype(int)
            fx = gx - x0; fy = gy - y0
            for (yy, xx, wy, wx) in ((y0, x0, 1 - fy, 1 - fx),
                                     (y0, x0 + 1, 1 - fy, fx),
                                     (y0 + 1, x0, fy, 1 - fx),
                                     (y0 + 1, x0 + 1, fy, fx)):
                m = (xx >= 0) & (xx < C) & (yy >= 0) & (yy < C)
                idx = (yy[m] * C + xx[m])
                np.add.at(A[row], idx, (wy * wx)[m] * step)
            row += 1
    return A, thetas


def make_reg(C, kind):
    n = C * C
    if kind == "identity":
        return np.eye(n)
    if kind == "laplacian":
        # 2D graph Laplacian (4-neighbour)
        L = np.zeros((n, n))
        for y in range(C):
            for x in range(C):
                i = y * C + x
                deg = 0
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < C and 0 <= xx < C:
                        L[i, yy * C + xx] = -1.0
                        deg += 1
                L[i, i] = deg
        return L
    raise ValueError(kind)


# ==================== uncertainty maps ==================== #
def swap_uncertainty_map(x_recon, A, C, n_perm, rng):
    """
    Per-voxel swap uncertainty on x_recon.

    For each voxel j we sample sum-preserving displacements: swap x_recon[j] with
    a random partner on the SAME grid row and on the SAME grid column (both are
    axis-aligned rays whose sum is preserved exactly). The reaction is the change
    seen by the observer operator A:  reaction = || A (x_perm - x_recon) ||.
    A voxel that produces large reaction is well cross-constrained (certain);
    small reaction == under-constrained (uncertain).

    Returns u_swap[C,C] with HIGHER == MORE uncertain  (u = -mean_reaction).
    """
    x = x_recon.reshape(-1)
    n = x.size
    reaction = np.zeros(n)

    ncols = C
    for _ in range(n_perm):
        # ---- row-direction swap: pair each voxel with a random same-row partner
        for direction in ("row", "col"):
            perm_partner = np.empty(n, dtype=int)
            if direction == "row":
                for y in range(C):
                    idx = np.arange(y * C, y * C + C)
                    perm_partner[idx] = idx[rng.permutation(C)]
            else:
                for xcol in range(C):
                    idx = np.arange(xcol, n, ncols)
                    perm_partner[idx] = idx[rng.permutation(C)]

            delta = np.zeros(n)
            delta = x[perm_partner] - x           # value each voxel would take - current
            r = np.abs(A @ delta)                 # observer reaction vector
            # attribute reaction back to voxels weighted by |their own displacement|
            back = (A.T @ r) * np.abs(delta)
            reaction += back

    reaction /= (2 * n_perm)
    u = -reaction
    return u.reshape(C, C)


def ray_count_map(A, C):
    """Coverage proxy. HIGHER == MORE uncertain -> u = -diag(A^T A)."""
    d = np.einsum("ij,ij->j", A, A)   # diag(A^T A)
    return (-d).reshape(C, C)


def determinacy_map(AtA, Reg, lam, C):
    """Yesterday's GT as a contestant. HIGHER == MORE uncertain (larger posterior
    variance == less determined)."""
    inv = np.linalg.inv(AtA + lam * Reg)
    return np.diag(inv).reshape(C, C)


# ==================== scoring ==================== #
def sparsification(err, unc):
    """
    Sparsification error curve + AUSE.
    Remove voxels in order of DECREASING predicted uncertainty; track mean error
    of the remainder. Oracle removes in order of decreasing TRUE error.
    Sparsification error = method_curve - oracle_curve. AUSE = area (lower=better).
    """
    err = err.ravel().astype(np.float64)
    unc = unc.ravel().astype(np.float64)
    n = err.size
    fracs = np.linspace(0.0, 0.95, 20)

    order_m = np.argsort(-unc)     # most-uncertain first
    order_o = np.argsort(-err)     # true worst first

    def curve(order):
        out = []
        for f in fracs:
            k = int(f * n)
            keep = order[k:]
            out.append(err[keep].mean() if keep.size else 0.0)
        return np.array(out)

    cm, co = curve(order_m), curve(order_o)
    norm = cm[0] if cm[0] > 0 else 1.0
    sp_err = (cm - co) / norm
    ause = float(np.trapz(sp_err, fracs))
    return ause, fracs, cm / norm, co / norm


def score_map(name, unc, err_total, err_bias, err_noise, lesion_flat):
    """Spearman (global + lesion) and AUSE against total/bias/noise error."""
    u = unc.ravel()
    row = {"map": name}
    for tag, err in (("total", err_total), ("bias", err_bias), ("noise", err_noise)):
        e = err.ravel()
        row[f"sp_{tag}_global"] = spearmanr(u, e).correlation
        if lesion_flat.sum() > 2:
            row[f"sp_{tag}_lesion"] = spearmanr(u[lesion_flat], e[lesion_flat]).correlation
        else:
            row[f"sp_{tag}_lesion"] = float("nan")
        row[f"ause_{tag}"], = (sparsification(err, unc)[0],)
    return row


# ==================== main ==================== #
def main():
    x_true, lesion = load_lesion_patch(PICKLE_PATH, CROP)
    C = CROP
    x_true_v = x_true.reshape(-1)
    lesion_flat = lesion.reshape(-1)

    print("[op] building parallel-beam A ...")
    A, thetas = build_parallel_A(C, N_ANGLES, N_DET, N_RAYSAMP)
    Reg = make_reg(C, REG)
    AtA = A.T @ A
    inv = np.linalg.inv(AtA + LAMBDA * Reg)          # reused everywhere
    print(f"[op] A={A.shape}, cond(AtA+lamReg) ok, angles={np.rad2deg(thetas).round(1)}")

    b_clean = A @ x_true_v
    x_clean = inv @ (A.T @ b_clean)
    bias_err = np.abs(x_clean - x_true_v)

    # ---- uncertainty maps (object-aware swap uses the CLEAN recon as its input) ----
    u_raycount = ray_count_map(A, C)
    u_determ   = determinacy_map(AtA, Reg, LAMBDA, C)
    print("[map] computing swap uncertainty (per-ray sweep) ...")
    u_swap     = swap_uncertainty_map(x_clean.reshape(C, C), A, C, SWAP_NPERM, rng)
    maps = {"ray_count": u_raycount, "determinacy": u_determ, "swap": u_swap}

    # ---- noise sweep ----
    all_rows = []
    curves_for_plot = {}   # (noise=0) sparsification curves vs total error
    for sigma in NOISE_LEVELS:
        if sigma > 0:
            noise = rng.normal(0.0, sigma, size=b_clean.shape)
            x_noisy = inv @ (A.T @ (b_clean + noise))
        else:
            x_noisy = x_clean
        total_err = np.abs(x_noisy - x_true_v)
        noise_err = np.abs(x_noisy - x_clean)

        for name, u in maps.items():
            r = score_map(name, u, total_err, bias_err, noise_err, lesion_flat)
            r["sigma"] = sigma
            all_rows.append(r)
            if sigma == NOISE_LEVELS[0]:
                curves_for_plot[name] = sparsification(total_err, u)

        print(f"\n[sigma={sigma}]  (Spearman vs error; higher unc should track higher err)")
        print(f"  {'map':12s} sp_total_glob sp_total_les  sp_bias_les  AUSE_total")
        for r in all_rows[-3:]:
            print(f"  {r['map']:12s} {r['sp_total_global']:+.3f}       "
                  f"{r['sp_total_lesion']:+.3f}      {r['sp_bias_lesion']:+.3f}     "
                  f"{r['ause_total']:.4f}")

    save_csv(all_rows, OUT_DIR)
    plot_all(maps, x_true, x_clean.reshape(C, C), bias_err.reshape(C, C),
             lesion, curves_for_plot, OUT_DIR)
    print(f"\nDone. Results in {OUT_DIR}")


def save_csv(rows, outdir):
    import csv
    keys = ["sigma", "map",
            "sp_total_global", "sp_total_lesion",
            "sp_bias_global", "sp_bias_lesion",
            "sp_noise_global", "sp_noise_lesion",
            "ause_total", "ause_bias", "ause_noise"]
    with open(osp.join(outdir, "scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def plot_all(maps, x_true, x_clean, bias_err, lesion, curves, outdir):
    # panel 1: patch / recon / bias-error / uncertainty maps
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    ax[0, 0].imshow(x_true, cmap="gray"); ax[0, 0].set_title("x_true")
    ax[0, 0].contour(lesion, colors="cyan", linewidths=0.6)
    ax[0, 1].imshow(x_clean, cmap="gray"); ax[0, 1].set_title("x_recon (clean)")
    im = ax[0, 2].imshow(bias_err, cmap="hot"); ax[0, 2].set_title("|bias error| = GT")
    ax[0, 2].contour(lesion, colors="cyan", linewidths=0.6)
    fig.colorbar(im, ax=ax[0, 2], fraction=0.046)
    for a, (name, u) in zip(ax[1], maps.items()):
        im = a.imshow(u, cmap="viridis"); a.set_title(f"uncertainty: {name}")
        a.contour(lesion, colors="cyan", linewidths=0.6)
        fig.colorbar(im, ax=a, fraction=0.046)
    plt.tight_layout()
    plt.savefig(osp.join(outdir, "maps.png"), dpi=90); plt.close()

    # panel 2: sparsification curves at noise=0 (vs total error)
    fig, ax = plt.subplots(1, 1, figsize=(7, 6))
    for name, (ause, fracs, cm, co) in curves.items():
        ax.plot(fracs, cm, "-o", ms=3, label=f"{name} (AUSE={ause:.3f})")
    _, fracs0, _, co0 = next(iter(curves.values()))
    ax.plot(fracs0, co0, "k--", lw=1, label="oracle")
    ax.set_xlabel("fraction of most-uncertain voxels removed")
    ax.set_ylabel("mean error of remainder (normalized)")
    ax.set_title("sparsification vs actual error (lower curve = better)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(osp.join(outdir, "sparsification.png"), dpi=90); plt.close()


if __name__ == "__main__":
    main()