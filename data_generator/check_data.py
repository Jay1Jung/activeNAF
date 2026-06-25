import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless 모드 (창 안 띄움)
import matplotlib.pyplot as plt

with open("/workspace/activeNAF/data/pickles/009.pickle", "rb") as f:
    d = pickle.load(f)

print("keys:", d.keys())
print("image shape:", d["image"].shape)
print("projections shape:", d["train"]["projections"].shape)
print("lesion_mask shape:", d["lesion_mask"].shape)
print("lesion voxels:", int(d["lesion_mask"].sum()))

# 1) CT 슬라이스 (중간 단면)
img = d["image"]
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(img[img.shape[0]//2, :, :], cmap="gray"); axes[0].set_title("CT axis0 mid")
axes[1].imshow(img[:, img.shape[1]//2, :], cmap="gray"); axes[1].set_title("CT axis1 mid")
axes[2].imshow(img[:, :, img.shape[2]//2], cmap="gray"); axes[2].set_title("CT axis2 mid")
plt.savefig("/workspace/activeNAF/data/pickles/check_ct.png", dpi=80)
plt.close()

# 2) sinogram (projection 몇 개)
projs = d["train"]["projections"]
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for i, idx in enumerate([0, len(projs)//2, len(projs)-1]):
    axes[i].imshow(projs[idx], cmap="gray"); axes[i].set_title(f"proj {idx}")
plt.savefig("/workspace/activeNAF/data/pickles/check_proj.png", dpi=80)
plt.close()

print("\n저장됨: check_ct.png, check_proj.png")