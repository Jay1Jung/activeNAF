# src/_tigre_worker.py
"""
TIGRE 연산 worker — 별도 프로세스로 실행 (PyTorch 미import, CUDA 컨텍스트 격리).

호출:
  Atb:  python _tigre_worker.py atb <in_maps.npy> <in_angles.npy> <geo.json> <out.npy>
  Ax :  python _tigre_worker.py ax  <in_vol.npy>  <in_angles.npy> <geo.json> <out.npy>
"""
import sys
import json
import numpy as np
import tigre
from tigre.utilities.geometry import Geometry


class ConeGeometry_special(Geometry):
    def __init__(self, p):
        Geometry.__init__(self)
        self.DSD = p["DSD"] / 1000
        self.DSO = p["DSO"] / 1000
        self.nDetector = np.array(p["nDetector"])
        self.dDetector = np.array(p["dDetector"]) / 1000
        self.sDetector = self.nDetector * self.dDetector
        self.nVoxel = np.array(p["nVoxel"][::-1])
        self.dVoxel = np.array(p["dVoxel"][::-1]) / 1000
        self.sVoxel = self.nVoxel * self.dVoxel
        self.offOrigin = np.array(p["offOrigin"][::-1]) / 1000
        self.offDetector = np.array([p["offDetector"][1], p["offDetector"][0], 0]) / 1000
        self.accuracy = p["accuracy"]
        self.mode = p["mode"]
        self.filter = p["filter"]


def main():
    op = sys.argv[1]
    in_data, in_angles, geo_json, out_path = sys.argv[2:6]

    arr = np.load(in_data)
    angles = np.load(in_angles)
    with open(geo_json, "r") as f:
        geo = ConeGeometry_special(json.load(f))

    if op == "atb":
        # 2D maps [n,H,W] -> 3D volume [z,y,x]
        U = tigre.Atb(arr.astype(np.float32), geo, angles, backprojection_type="matched")
        np.save(out_path, U)
    elif op == "ax":
        # 3D volume [z,y,x] (이미 transpose된 상태로 들어옴) -> 2D proj [n,H,W]
        P = tigre.Ax(arr.astype(np.float32), geo, angles)
        np.save(out_path, P)
    else:
        raise ValueError(f"unknown op: {op}")


if __name__ == "__main__":
    main()