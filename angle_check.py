"""
angle_probe.py  (predict-vs-drop, 3 score variants)
===================================================
Question: does a score computed BEFORE adding a candidate angle predict the
actual lesion-residual drop AFTER adding+retraining it?

We log three predict-score variants per candidate, all from the same baseline
model (no retraining to compute them):

  raw        = mean residual over lesion 2D pixels
  sub_view   = lesion-mean  -  view-wide mean residual      (remove global coverage)
  sub_bone   = lesion-mean  -  bone 2D-region mean residual (remove bone/coverage)

Rationale: raw lesion residual gave a strongly NEGATIVE correlation with drop,
suggesting it actually measures the view's overall coverage deficit rather than a
lesion-specific signal. Subtracting a global/bone baseline should isolate the
lesion-specific part; if residual truly predicts lesion gain, one of the
subtracted variants should flip to POSITIVE correlation.

IMPORTANT: safe_ax (TIGRE) is called BEFORE the PyTorch Trainer is built, on a
clean GPU. Subprocess isolation separates CUDA context but shares GPU memory, so
ordering matters.

Run from project root (/workspace/activeNAF):  python angle_probe.py
"""

import os
import os.path as osp
import pickle
import numpy as np
import torch
from scipy.ndimage import binary_dilation
from scipy.stats import pearsonr, spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config.configloading import load_config
from src.render import render
from src.trainer import Trainer
from src.loss import calc_mse_loss
from src.tigre_ops import safe_ax, geo_params_from_pickle_data


# ===================== config ===================== #
CONFIG_PATH   = "./config/headNeck.yaml"
PICKLE_PATH   = "/workspace/activeNAF/data/pickles/001.pickle"   # small tumor
OUT_DIR       = "/workspace/activeNAF/angle_probe_001_8view_predict3"

BOOTSTRAP_DEG = [0, 22.5, 45, 67.5, 90, 112.5, 135, 157.5]   # 8 uniform views
PROBE_EPOCHS  = 150     # from-scratch epochs per candidate
N_PROBE       = 6       # probe N candidates spread over the angular range

BONE_THRESH      = 0.5
DILATE_ITER      = 3
MASK_PROJ_THRESH = 0.0

os.makedirs(OUT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===================== masks ===================== #
def make_masks(image, lesion_raw, bone_thresh=0.5, dilate_iter=3):
    lesion = (lesion_raw > 0.5)
    lesion_dilated = binary_dilation(lesion, iterations=dilate_iter)
    bone = (image > bone_thresh) & (~lesion_dilated)
    return lesion, bone


# ===================== render (PyTorch only) ===================== #
@torch.no_grad()
def render_full(angle, dataset, net, net_fine, render_conf, device):
    H = int(dataset.geo.nDetector[1])
    W = int(dataset.geo.nDetector[0])
    rays = dataset._rays_for_angle(angle).reshape(-1, 8).to(device)
    rc = dict(render_conf); rc["perturb"] = False
    chunk = rc.get("netchunk", 1024 * 64)
    accs = []
    for i in range(0, rays.shape[0], chunk):
        accs.append(render(rays[i:i+chunk], net, net_fine, **rc)["acc"])
    return torch.cat(accs, 0).reshape(H, W).cpu().numpy()


@torch.no_grad()
def predict_scores(cand_pidx, dataset, net, net_fine, render_conf,
                   lesion_2d_dict, bone_2d_dict, device):
    """
    Before adding the candidate: render its (already-measured, in-pool) projection
    with the current baseline model and read residual. Return 3 score variants.
    """
    ang = float(dataset.pool_angles[cand_pidx])
    measured = dataset.pool_projs[cand_pidx].cpu().numpy()
    pred = render_full(ang, dataset, net, net_fine, render_conf, device)
    res = np.abs(measured - pred)

    lmask = lesion_2d_dict[cand_pidx]
    bmask = bone_2d_dict[cand_pidx]

    raw = float(res[lmask].mean()) if lmask.sum() > 0 else float("nan")
    view_mean = float(res.mean())
    bone_mean = float(res[bmask].mean()) if bmask.sum() > 0 else float("nan")

    sub_view = raw - view_mean
    sub_bone = raw - bone_mean
    return raw, sub_view, sub_bone


@torch.no_grad()
def lesion_residual(dataset, net, net_fine, render_conf, lesion_2d_dict, device):
    """Mean residual over lesion 2D pixels, averaged across active views."""
    angles = dataset.active_angles
    active_inds = dataset.active_inds
    measured = dataset.projs.cpu().numpy()

    vals = []
    for k, (ang, pidx) in enumerate(zip(angles, active_inds)):
        if pidx not in lesion_2d_dict:
            continue
        pred = render_full(float(ang), dataset, net, net_fine, render_conf, device)
        res = np.abs(measured[k] - pred)
        m = lesion_2d_dict[pidx]
        if m.sum() > 0:
            vals.append(res[m].mean())
    return float(np.mean(vals)) if vals else float("nan")


def train_from_scratch(trainer, epochs):
    """Re-init weights/optimizer/scheduler and train on current active set."""
    trainer.reset_model()
    trainer.refresh_dataloader()
    trainer.net.train()
    if trainer.net_fine is not None:
        trainer.net_fine.train()
    trainer.epoch_start = 0
    trainer.train_inner(epochs, tag="[probe]")


# ===================== Trainer ===================== #
cfg = load_config(CONFIG_PATH)
cfg["exp"]["datadir"] = PICKLE_PATH
cfg["train"]["epoch"] = PROBE_EPOCHS
cfg.setdefault("acquisition", {})
cfg["acquisition"]["bootstrap_angles"] = BOOTSTRAP_DEG


class ProbeTrainer(Trainer):
    def __init__(self):
        super().__init__(cfg, device)

    def compute_loss(self, data, global_step, idx_epoch):
        rays = data["rays"].reshape(-1, 8)
        projs = data["projs"].reshape(-1)
        ret = render(rays, self.net, self.net_fine, **self.conf["render"])
        loss = {"loss": 0.}
        calc_mse_loss(loss, projs, ret["acc"])
        return loss["loss"]

    def eval_step(self, global_step, idx_epoch):
        return {}


def main():
    # ---------- data / masks ----------
    with open(PICKLE_PATH, "rb") as f:
        d = pickle.load(f)
    image = d["image"].astype(np.float32)
    geo_params = geo_params_from_pickle_data(d)
    lesion_mask, bone_mask = make_masks(image, d["lesion_mask"], BONE_THRESH, DILATE_ITER)
    print(f"lesion voxels: {int(lesion_mask.sum())}, bone voxels: {int(bone_mask.sum())}")

    # ---------- TIGRE projections BEFORE PyTorch (clean GPU) ----------
    pool_angles = np.asarray(d["train"]["angles"])          # [50] radians, from pickle
    n_pool = len(pool_angles)
    lesion_proj = safe_ax(lesion_mask.astype(np.float32), geo_params, pool_angles)  # [50,H,W]
    bone_proj   = safe_ax(bone_mask.astype(np.float32),   geo_params, pool_angles)  # [50,H,W]

    lesion_2d_dict = {i: (lesion_proj[i] > MASK_PROJ_THRESH) for i in range(n_pool)}
    # bone 2D: projected bone, excluding any lesion overlap
    bone_2d_dict   = {i: ((bone_proj[i] > MASK_PROJ_THRESH) & (~lesion_2d_dict[i]))
                      for i in range(n_pool)}

    # ---------- now build PyTorch Trainer ----------
    trainer = ProbeTrainer()
    bootstrap_inds = list(trainer.train_dset.active_inds)
    print(f"2D lesion pixels (view0): {int(lesion_2d_dict[bootstrap_inds[0]].sum())}, "
          f"bone pixels (view0): {int(bone_2d_dict[bootstrap_inds[0]].sum())}")

    # ============ baseline: bootstrap views only ============
    print(f"\n=== baseline ({len(BOOTSTRAP_DEG)} views) ===")
    train_from_scratch(trainer, PROBE_EPOCHS)
    trainer.net.eval()
    if trainer.net_fine is not None:
        trainer.net_fine.eval()
    base_res = lesion_residual(trainer.train_dset, trainer.net, trainer.net_fine,
                               cfg["render"], lesion_2d_dict, device)
    print(f"baseline lesion residual = {base_res:.4e}")

    # ============ pick candidates + predict scores (baseline net, once) ============
    candidate_inds_all = [i for i in range(n_pool) if i not in bootstrap_inds]
    sel = np.linspace(0, len(candidate_inds_all) - 1, N_PROBE).round().astype(int)
    candidate_inds = [candidate_inds_all[i] for i in sel]

    pred = {}
    for cand in candidate_inds:
        pred[cand] = predict_scores(
            cand, trainer.train_dset, trainer.net, trainer.net_fine,
            cfg["render"], lesion_2d_dict, bone_2d_dict, device)
    print(f"\n=== predict scores done for {len(candidate_inds)} candidates "
          f"(of {len(candidate_inds_all)} available) ===")

    # ============ each candidate: actual drop ============
    # row: (idx, angle_deg, gap_deg, raw, sub_view, sub_bone, lesion_res, drop)
    results = []
    for ci, cand in enumerate(candidate_inds):
        trainer.train_dset.add_view(cand)
        train_from_scratch(trainer, PROBE_EPOCHS)

        trainer.net.eval()
        if trainer.net_fine is not None:
            trainer.net_fine.eval()
        res = lesion_residual(trainer.train_dset, trainer.net, trainer.net_fine,
                              cfg["render"], lesion_2d_dict, device)

        cand_deg = float(np.rad2deg(pool_angles[cand]))
        boot_degs = np.rad2deg(pool_angles[bootstrap_inds])
        gap = float(np.min(np.abs(np.angle(np.exp(1j * np.deg2rad(cand_deg - boot_degs))))) * 180 / np.pi)
        drop = base_res - res
        raw, sub_view, sub_bone = pred[cand]

        results.append((cand, cand_deg, gap, raw, sub_view, sub_bone, res, drop))
        print(f"[{ci+1}/{len(candidate_inds)}] angle={cand_deg:6.1f} "
              f"raw={raw:.3e} sub_view={sub_view:+.3e} sub_bone={sub_bone:+.3e} "
              f"drop={drop:+.3e}")

        # remove candidate -> back to bootstrap-only for next iteration
        trainer.train_dset.active_inds.remove(cand)
        trainer.train_dset.n_samples = len(trainer.train_dset.active_inds)
        keep = len(trainer.train_dset.active_inds)
        trainer.train_dset.rays = trainer.train_dset.rays[:keep]
        trainer.train_dset.projs = trainer.train_dset.projs[:keep]

    save_results(results, base_res, OUT_DIR)
    plot_results(results, OUT_DIR)
    print(f"\nDone. Results: {OUT_DIR}")


def save_results(results, base_res, outdir):
    import csv
    with open(osp.join(outdir, "predict_vs_drop.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cand_idx", "angle_deg", "gap_deg",
                    "raw", "sub_view", "sub_bone", "lesion_res", "drop"])
        for r in results:
            w.writerow(r)
    with open(osp.join(outdir, "baseline.txt"), "w") as f:
        f.write(f"baseline_lesion_residual: {base_res}\n")


def _corr(x, y):
    if len(x) > 2:
        return pearsonr(x, y)[0], spearmanr(x, y)[0]
    return float("nan"), float("nan")


def plot_results(results, outdir):
    rec = np.array([(r[3], r[4], r[5], r[7]) for r in results])  # raw, sub_view, sub_bone, drop
    raw, sub_view, sub_bone, drop = rec[:, 0], rec[:, 1], rec[:, 2], rec[:, 3]
    angles = [r[1] for r in results]

    variants = [("raw", raw), ("sub_view", sub_view), ("sub_bone", sub_bone)]

    print("\n[corr] score vs drop")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (name, score) in zip(axes, variants):
        pr, sr = _corr(score, drop)
        print(f"  {name:9s}: Pearson={pr:+.3f}  Spearman={sr:+.3f}")
        ax.scatter(score, drop, color="purple")
        for a, sx, dy in zip(angles, score, drop):
            ax.annotate(f"{a:.0f}", (sx, dy), fontsize=8,
                        xytext=(4, 4), textcoords="offset points")
        ax.axhline(0, color="gray", ls="--", lw=0.8)
        ax.set_xlabel(f"predict score: {name}")
        ax.set_ylabel("actual drop (baseline - new)")
        ax.set_title(f"{name}\nPearson={pr:+.3f}  Spearman={sr:+.3f}")
    plt.tight_layout()
    plt.savefig(osp.join(outdir, "predict_vs_drop.png"), dpi=90)
    plt.close()


if __name__ == "__main__":
    main()