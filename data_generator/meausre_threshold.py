import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless
import matplotlib.pyplot as plt
from scipy.ndimage import binary_dilation

PICKLE = "/workspace/activeNAF/data/pickles/009.pickle"
OUTDIR = "/workspace/activeNAF/data/pickles"

with open(PICKLE, "rb") as f:
    d = pickle.load(f)

image       = d["image"]                      # 정규화된 μ volume
lesion_mask = (d["lesion_mask"] > 0.5)        # 종양 {0,1} -> bool

print("image shape :", image.shape)
print("image range : [%.4f, %.4f]" % (image.min(), image.max()))
print("lesion voxels:", int(lesion_mask.sum()))

# ---------- (1) μ 히스토그램 ----------
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# 전체 분포 (log scale로 봐야 뼈 봉우리가 보임)
ax[0].hist(image.flatten(), bins=200, log=True)
ax[0].set_title("mu histogram (log y)")
ax[0].set_xlabel("normalized mu")
ax[0].set_ylabel("voxel count (log)")

# 상위 영역 확대 (뼈가 있을 고밀도 구간)
high = image[image > 0.3]
ax[1].hist(high.flatten(), bins=100, log=True)
ax[1].set_title("high-mu region (>0.3)")
ax[1].set_xlabel("normalized mu")
plt.savefig(f"{OUTDIR}/mu_hist_009.png", dpi=80)
plt.close()
print("\n저장됨: mu_hist_009.png")

# ---------- (2) 여러 threshold로 bone voxel 수 미리보기 ----------
print("\n=== threshold별 bone voxel 수 (lesion 제외 전) ===")
for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    n = int((image > t).sum())
    print(f"  thresh {t:.1f}: {n:>10,} voxels  ({100*n/image.size:.2f}%)")

# ---------- (3) lesion 분포도 확인 (lesion이 어느 mu 대역인지) ----------
lesion_mu = image[lesion_mask]
print("\n=== lesion 영역의 mu 분포 ===")
print("  range : [%.4f, %.4f]" % (lesion_mu.min(), lesion_mu.max()))
print("  mean  : %.4f, median: %.4f" % (lesion_mu.mean(), np.median(lesion_mu)))
print("  -> lesion이 bone threshold에 걸리는지 확인용")