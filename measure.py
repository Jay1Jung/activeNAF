"""
measure_dynamics.py
===================
진단 실험: 고정된 12-view set으로 NAF를 학습시키며, 일정 epoch마다
lesion/bone 영역의 residual(U_res)과 variance(U_var)를 3D에서 측정.

TIGRE Atb는 src.tigre_ops.safe_atb로 별도 프로세스에서 실행 (PyTorch CUDA
컨텍스트와의 충돌 회피). 이 메인 프로세스는 TIGRE를 import하지 않는다.

프로젝트 루트(/workspace/activeNAF)에서:  python measure.py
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
from src.tigre_ops import safe_atb, geo_params_from_pickle_data


# ===================== 설정 ===================== #
CONFIG_PATH   = "./config/headNeck.yaml"
PICKLE_PATH   = "/workspace/activeNAF/data/pickles/009.pickle"
OUT_DIR       = "/workspace/activeNAF/measure_009"

BOOTSTRAP_DEG = [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165]  # 고정 12뷰

TOTAL_EPOCHS  = 200
MEASURE_EVERY = 200

BONE_THRESH   = 0.5
DILATE_ITER   = 3

os.makedirs(OUT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===================== mask ===================== #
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
    """active view들의 residual map [n, H, W] (PyTorch render만)."""
    angles = np.asarray(dataset.active_angles)
    measured = dataset.projs.cpu().numpy()
    res_maps = []
    for k, ang in enumerate(angles):
        pred = render_full(float(ang), dataset, net, net_fine, render_conf, device)
        res_maps.append(np.abs(measured[k] - pred).astype(np.float32))
    return np.stack(res_maps, axis=0), angles


@torch.no_grad()
def render_var_maps(dataset, net, net_fine, render_conf, acq_conf, device):
    """active view들의 variance map [n, H, W] (PyTorch render만)."""
    angles = np.asarray(dataset.active_angles)
    var_maps = []
    for ang in angles:
        vm = acquisition.angle_perturbation_variance(
            float(ang), dataset, net, net_fine, render_conf, acq_conf, device
        )
        var_maps.append(vm.cpu().numpy())
    return np.stack(var_maps, axis=0).astype(np.float32), angles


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

    records = []
    n_measure = TOTAL_EPOCHS // MEASURE_EVERY

    for m in range(n_measure + 1):
        epoch_now = m * MEASURE_EVERY

        # --- 측정: PyTorch render (메인) ---
        trainer.net.eval()
        if trainer.net_fine is not None:
            trainer.net_fine.eval()
        with torch.no_grad():
            res_stack, res_angles = render_res_maps(
                trainer.train_dset, trainer.net, trainer.net_fine, cfg["render"], device)
            var_stack, var_angles = render_var_maps(
                trainer.train_dset, trainer.net, trainer.net_fine, cfg["render"], acq_conf, device)

        # --- Atb: 별도 프로세스 (TIGRE 격리) ---
        U_res = safe_atb(res_stack, geo_params, res_angles)
        U_var = safe_atb(var_stack, geo_params, var_angles)

        res_les = float(U_res[lesion_mask].mean()); res_bon = float(U_res[bone_mask].mean())
        var_les = float(U_var[lesion_mask].mean()); var_bon = float(U_var[bone_mask].mean())

        records.append((epoch_now, res_les, res_bon, var_les, var_bon))
        print(f"[measure @ ep {epoch_now:4d}] "
              f"U_res L={res_les:.4e} B={res_bon:.4e} | U_var L={var_les:.4e} B={var_bon:.4e}")

        save_overlay(image, U_res, lesion_mask, epoch_now, OUT_DIR)

        # --- 다음 구간 학습 ---
        if m < n_measure:
            trainer.net.train()
            if trainer.net_fine is not None:
                trainer.net_fine.train()
            trainer.epoch_start = epoch_now
            trainer.train_inner(epoch_now + MEASURE_EVERY, tag=f"[meas {epoch_now}]")

    save_csv(records, OUT_DIR)
    plot_dynamics(records, OUT_DIR)
    print(f"\n완료. 결과: {OUT_DIR}")


def save_overlay(image, U_res, lesion_mask, epoch, outdir):
    zs = np.where(lesion_mask.any(axis=(0, 1)))[0]
    if len(zs) == 0:
        return
    z = int(zs[len(zs)//2])
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(image[:, :, z], cmap="gray"); ax[0].set_title(f"CT z={z}")
    ax[1].imshow(U_res[:, :, z], cmap="hot");  ax[1].set_title(f"U_res z={z} (ep{epoch})")
    ax[2].imshow(image[:, :, z], cmap="gray")
    ax[2].contour(lesion_mask[:, :, z], colors="cyan", linewidths=0.5)
    ax[2].set_title("lesion contour")
    plt.savefig(osp.join(outdir, f"overlay_ep{epoch:04d}.png"), dpi=80)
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
    ax[0].set_title("U_res (residual) dynamics"); ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("mean U_res"); ax[0].legend()
    ax[1].plot(ep, rec[:, 3], "o-", label="lesion", color="crimson")
    ax[1].plot(ep, rec[:, 4], "s-", label="bone", color="steelblue")
    ax[1].set_title("U_var (variance) dynamics"); ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("mean U_var"); ax[1].legend()
    plt.savefig(osp.join(outdir, "dynamics.png"), dpi=90)
    plt.close()


if __name__ == "__main__":
    main()