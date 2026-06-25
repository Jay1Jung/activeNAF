import pickle
import numpy as np
import tigre
from tigre.utilities.geometry import Geometry

PICKLE = "/workspace/activeNAF/data/pickles/009.pickle"

with open(PICKLE, "rb") as f:
    d = pickle.load(f)

# --- generateData의 ConeGeometry_special 그대로 (Geometry 상속) ---
class ConeGeometry_special(Geometry):
    def __init__(self, data):
        Geometry.__init__(self)
        self.DSD = data["DSD"] / 1000
        self.DSO = data["DSO"] / 1000
        self.nDetector = np.array(data["nDetector"])
        self.dDetector = np.array(data["dDetector"]) / 1000
        self.sDetector = self.nDetector * self.dDetector
        self.nVoxel = np.array(data["nVoxel"][::-1])
        self.dVoxel = np.array(data["dVoxel"][::-1]) / 1000
        self.sVoxel = self.nVoxel * self.dVoxel
        self.offOrigin = np.array(data["offOrigin"][::-1]) / 1000
        self.offDetector = np.array([data["offDetector"][1], data["offDetector"][0], 0]) / 1000
        self.accuracy = data["accuracy"]
        self.mode = data["mode"]
        self.filter = data["filter"]

geo = ConeGeometry_special(d)
image = d["image"].astype(np.float32)
angles = d["train"]["angles"]

print("image shape (x,y,z):", image.shape)
print("geo.nVoxel (z,y,x) :", geo.nVoxel)
print("n angles           :", len(angles))

# --- Ax: 3D -> 2D ---
img_tigre = np.transpose(image, (2, 1, 0)).copy()
projs = tigre.Ax(img_tigre, geo, angles)[:, ::-1, :]
print("\nAx projections shape:", projs.shape)

# --- Atb: 2D -> 3D ---
projs_for_atb = projs[:, ::-1, :].copy()
backproj = tigre.Atb(projs_for_atb, geo, angles)
backproj = np.transpose(backproj, (2, 1, 0))
print("Atb backproj shape  :", backproj.shape)

print("\n=== shape 일치? ===")
print("image   :", image.shape)
print("backproj:", backproj.shape)
print("일치:", image.shape == backproj.shape)

corr = np.corrcoef(image.flatten(), backproj.flatten())[0, 1]
print("\nimage vs backproj 상관계수:", round(corr, 4))
print("(양수면 OK)")

# --- 시각 확인 ---
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

z = image.shape[2] // 2
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].imshow(image[:, :, z], cmap="gray");    ax[0].set_title("GT image (mid z)")
ax[1].imshow(backproj[:, :, z], cmap="gray"); ax[1].set_title("Ax->Atb backproj (mid z)")
plt.savefig("/workspace/activeNAF/data/pickles/atb_test_009.png", dpi=80)
plt.close()
print("\n저장됨: atb_test_009.png")