# baseline_repeat.py  ← angle_probe.py와 같은 폴더, 프로젝트 루트에서 실행
import pickle, numpy as np, torch
from scipy.ndimage import binary_dilation
from src.config.configloading import load_config
from src.render import render
from src.loss import calc_mse_loss
from src.tigre_ops import safe_ax, geo_params_from_pickle_data

# angle_probe.py에서 그대로 가져옴
from angle_check import (CONFIG_PATH, PICKLE_PATH, BOOTSTRAP_DEG, PROBE_EPOCHS,
                         BONE_THRESH, DILATE_ITER, MASK_PROJ_THRESH,
                         make_masks, lesion_residual, train_from_scratch, ProbeTrainer)

N_REPEAT = 3
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(PICKLE_PATH, "rb") as f:
    d = pickle.load(f)
image = d["image"].astype(np.float32)
geo_params = geo_params_from_pickle_data(d)
lesion_mask, _ = make_masks(image, d["lesion_mask"], BONE_THRESH, DILATE_ITER)

# TIGRE 먼저 (clean GPU) — 우리가 고친 그 순서
pool_angles = np.asarray(d["train"]["angles"])
n_pool = len(pool_angles)
lesion_proj = safe_ax(lesion_mask.astype(np.float32), geo_params, pool_angles)
lesion_2d_dict = {i: (lesion_proj[i] > MASK_PROJ_THRESH) for i in range(n_pool)}

trainer = ProbeTrainer()

vals = []
for r in range(N_REPEAT):
    train_from_scratch(trainer, PROBE_EPOCHS)
    trainer.net.eval()
    if trainer.net_fine is not None:
        trainer.net_fine.eval()
    res = lesion_residual(trainer.train_dset, trainer.net, trainer.net_fine,
                          cfg["render"] if "cfg" in dir() else load_config(CONFIG_PATH)["render"],
                          lesion_2d_dict, device)
    vals.append(res)
    print(f"[baseline {r+1}/{N_REPEAT}] lesion_res = {res:.4e}")

vals = np.array(vals)
print(f"\nmean = {vals.mean():.4e}  std = {vals.std():.4e}  "
      f"min = {vals.min():.4e}  max = {vals.max():.4e}")