import nibabel as nib
import numpy as np

ct_path  = "/workspace/activeNAF/data/CTs/CHUP-009_0000.nii.gz"     # ← 실제 경로로 바꿔
lab_path  = "/workspace/activeNAF/data/labels/CHUP-009.nii.gz"  # ← 실제 경로로 바꿔

ct_img  = nib.load(ct_path)
lab_img = nib.load(lab_path)

ct  = ct_img.get_fdata()
lab = lab_img.get_fdata()

print("=== CT ===")
print("shape :", ct.shape)
print("dtype :", ct.dtype)
print("range : [%.2f, %.2f]" % (ct.min(), ct.max()))
print("mean  : %.2f" % ct.mean())

print("\n=== label ===")
print("shape :", lab.shape)
print("unique:", np.unique(lab))
print("tumor voxel count per label:")
for v in np.unique(lab):
    print(f"  label {v}: {(lab==v).sum()} voxels")

print("\n=== alignment ===")
print("같은 shape?", ct.shape == lab.shape)

print("\n=== voxel spacing (mm) ===")
print("CT  zooms:", ct_img.header.get_zooms())
print("affine:\n", ct_img.affine)