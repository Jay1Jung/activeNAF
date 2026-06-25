"""
measure_dynamics.py (2D 직접 측정 버전)
===================
3D backprojection의 streak artifact를 피하기 위해, lesion/bone mask를 각 view로
Ax 투영해 2D 마스크를 만들고, residual/variance map에서 그 위치를 직접 읽는다.
"""

import os
import os.path as osp
import pickle
import numpy as np
import torch
from scipy.ndimage import binary_dilation

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config.configloading import load_config
from src.render import render
from src.trainer import Trainer
from src.loss import calc_mse_loss
from src import acquisition
from src.tigre_ops import safe_ax, geo_params_from_pickle_data


# ===================== 설정 ===================== #
CONFIG_PATH   = "./config/headNeck.yaml"
PICKLE_PATH   = "/workspace/activeNAF/data/pickles/001.pickle"
OUT_DIR       = "/workspace/activeNAF/measure_001_2d"

BOOTSTRAP_DEG = [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165]

TOTAL_EPOCHS  = 500
MEASURE_EVERY = 50

BONE_THRESH   = 0.5
DILATE_ITER   = 3
MASK_PROJ_THRESH = 0.0   # Ax 투영 후 이 값 초과면 그 픽셀을 mask로 (lesion이 찍힌 곳)

os.makedirs(OUT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_masks(image, lesion_raw, bone_thresh=0.5, dilate_iter=3):
    lesion = (lesion_raw > 0.5)
    lesion_dilated = binary_dilation(lesion, iterations=dilate_iter)
    bone = (image > bone_thresh) & (~lesion_dilated)
    return lesion, bone


# ===================== render (PyTorch만) ===================== #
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
def render_res_maps(dataset, net, net_fine, render_conf, device):
    angles = np.asarray(dataset.active_angles)
    measured = dataset.projs.cpu().numpy()
    res_maps = []
    for k, ang in enumerate(angles):
        pred = render_full(float(ang), dataset, net, net_fine, render_conf, device)
        res_maps.append(np.abs(measured[k] - pred).astype(np.float32))
    return np.stack(res_maps, axis=0), angles


@torch.no_grad()
def render_var_maps(dataset, net, net_fine, render_conf, acq_conf, device):
    angles = np.asarray(dataset.active_angles)
    var_maps = []
    for ang in angles:
        vm = acquisition.angle_perturbation_variance(
            float(ang), dataset, net, net_fine, render_conf, acq_conf, device
        )
        var_maps.append(vm.cpu().numpy())
    return np.stack(var_maps, axis=0).astype(np.float32), angles


# ===================== 2D mask (Ax 투영, 1회) ===================== #
def project_masks_2d(lesion_mask, bone_mask, geo_params, angles, thresh=0.0):
    """
    lesion/bone 3D mask를 각 view로 Ax 투영 -> 2D 마스크 [n, H, W] (bool).
    lesion 우선: 겹치는 픽셀은 bone에서 제외.
    """
    lesion_proj = safe_ax(lesion_mask.astype(np.float32), geo_params, angles)  # [n,H,W]
    bone_proj   = safe_ax(bone_mask.astype(np.float32),   geo_params, angles)

    lesion_2d = lesion_proj > thresh
    bone_2d   = (bone_proj > thresh) & (~lesion_2d)
    return lesion_2d, bone_2d


def masked_mean(maps_2d, mask_2d):
    """[n,H,W] map에서 [n,H,W] bool mask 위치의 전체 평균."""
    vals = maps_2d[mask_2d]
    if vals.size == 0:
        return float("nan")
    return float(vals.mean())


# ===================== Trainer ===================== #
cfg = load_config(CONFIG_PATH)
cfg["exp"]["datadir"] = PICKLE_PATH
cfg["train"]["epoch"] = TOTAL_EPOCHS
cfg.setdefault("acquisition", {})
cfg["acquisition"]["bootstrap_angles"] = BOOTSTRAP_DEG


class MeasureTrainer(Trainer):
    def __init__(self):
        super().__init__(cfg, device)
        print(f"[MeasureTrainer] active views = {self.train_dset.n_samples}")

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
    with open(PICKLE_PATH, "rb") as f:
        d = pickle.load(f)
    image = d["image"].astype(np.float32)
    geo_params = geo_params_from_pickle_data(d)
    lesion_mask, bone_mask = make_masks(image, d["lesion_mask"], BONE_THRESH, DILATE_ITER)
    print(f"lesion voxels: {int(lesion_mask.sum())}, bone voxels: {int(bone_mask.sum())}")

    trainer = MeasureTrainer()
    acq_conf = cfg["acquisition"]
    acq_conf.setdefault("n_perturb", 5)
    acq_conf.setdefault("perturb_deg", 1.0)
    acq_conf.setdefault("perturb_mode", "linspace")

    # --- 2D mask 한 번만 (view 각도 고정이므로) ---
    angles0 = np.asarray(trainer.train_dset.active_angles)
    lesion_2d, bone_2d = project_masks_2d(lesion_mask, bone_mask, geo_params, angles0,
                                          thresh=MASK_PROJ_THRESH)
    print(f"2D lesion pixels: {int(lesion_2d.sum())}, 2D bone pixels: {int(bone_2d.sum())}")

    records = []
    n_measure = TOTAL_EPOCHS // MEASURE_EVERY

    for m in range(n_measure + 1):
        epoch_now = m * MEASURE_EVERY

        trainer.net.eval()
        if trainer.net_fine is not None:
            trainer.net_fine.eval()
        with torch.no_grad():
            res_stack, _ = render_res_maps(
                trainer.train_dset, trainer.net, trainer.net_fine, cfg["render"], device)
            var_stack, _ = render_var_maps(
                trainer.train_dset, trainer.net, trainer.net_fine, cfg["render"], acq_conf, device)

        res_les = masked_mean(res_stack, lesion_2d)
        res_bon = masked_mean(res_stack, bone_2d)
        var_les = masked_mean(var_stack, lesion_2d)
        var_bon = masked_mean(var_stack, bone_2d)

        records.append((epoch_now, res_les, res_bon, var_les, var_bon))
        print(f"[measure @ ep {epoch_now:4d}] "
              f"U_res L={res_les:.4e} B={res_bon:.4e} | U_var L={var_les:.4e} B={var_bon:.4e}")

        if m == 0 or m == n_measure:
            save_proj_overlay(res_stack, lesion_2d, bone_2d, epoch_now, OUT_DIR)

        if m < n_measure:
            trainer.net.train()
            if trainer.net_fine is not None:
                trainer.net_fine.train()
            trainer.epoch_start = epoch_now
            trainer.train_inner(epoch_now + MEASURE_EVERY, tag=f"[meas {epoch_now}]")

    save_csv(records, OUT_DIR)
    plot_dynamics(records, OUT_DIR)
    print(f"\n완료. 결과: {OUT_DIR}")


def save_proj_overlay(res_stack, lesion_2d, bone_2d, epoch, outdir):
    """첫 view의 residual map에 lesion(2D)/bone(2D) 영역을 표시."""
    v = 0
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(res_stack[v], cmap="hot"); ax[0].set_title(f"residual view{v} (ep{epoch})")
    ax[1].imshow(res_stack[v], cmap="hot")
    ax[1].contour(lesion_2d[v], colors="cyan", linewidths=0.5)
    ax[1].set_title("+ lesion 2D")
    ax[2].imshow(res_stack[v], cmap="hot")
    ax[2].contour(bone_2d[v], colors="lime", linewidths=0.5)
    ax[2].set_title("+ bone 2D")
    plt.savefig(osp.join(outdir, f"proj_overlay_ep{epoch:04d}.png"), dpi=80)
    plt.close()


def save_csv(records, outdir):
    import csv
    with open(osp.join(outdir, "dynamics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "res_lesion", "res_bone", "var_lesion", "var_bone"])
        w.writerows(records)


def plot_dynamics(records, outdir):
    rec = np.array(records); ep = rec[:, 0]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].plot(ep, rec[:, 1], "o-", label="lesion", color="crimson")
    ax[0].plot(ep, rec[:, 2], "s-", label="bone", color="steelblue")
    ax[0].set_title("U_res (residual) 2D dynamics"); ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("mean residual"); ax[0].legend()
    ax[1].plot(ep, rec[:, 3], "o-", label="lesion", color="crimson")
    ax[1].plot(ep, rec[:, 4], "s-", label="bone", color="steelblue")
    ax[1].set_title("U_var (variance) 2D dynamics"); ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("mean variance"); ax[1].legend()
    plt.savefig(osp.join(outdir, "dynamics.png"), dpi=90)
    plt.close()


if __name__ == "__main__":
    main()