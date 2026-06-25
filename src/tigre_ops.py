# src/tigre_ops.py
import os
import os.path as osp
import sys
import json
import tempfile
import subprocess
import numpy as np


_WORKER = osp.join(osp.dirname(osp.abspath(__file__)), "_tigre_worker.py")


def geo_params_from_pickle_data(data):
    return {
        "DSD": float(data["DSD"]),
        "DSO": float(data["DSO"]),
        "nDetector": list(np.asarray(data["nDetector"]).tolist()),
        "dDetector": list(np.asarray(data["dDetector"]).tolist()),
        "nVoxel": list(np.asarray(data["nVoxel"]).tolist()),
        "dVoxel": list(np.asarray(data["dVoxel"]).tolist()),
        "offOrigin": list(np.asarray(data["offOrigin"]).tolist()),
        "offDetector": list(np.asarray(data["offDetector"]).tolist()),
        "accuracy": float(data["accuracy"]),
        "mode": data["mode"],
        "filter": data["filter"],
    }


def _run_worker(op, in_arr, angles, geo_params):
    """worker를 별도 프로세스로 실행. in_arr 저장 -> 실행 -> 결과 로드."""
    in_arr = np.ascontiguousarray(in_arr.astype(np.float32))
    angles = np.ascontiguousarray(np.asarray(angles, dtype=np.float64))

    tmp = tempfile.mkdtemp(prefix=f"tigre_{op}_")
    in_data   = osp.join(tmp, "in.npy")
    in_angles = osp.join(tmp, "angles.npy")
    geo_json  = osp.join(tmp, "geo.json")
    out_path  = osp.join(tmp, "out.npy")

    np.save(in_data, in_arr)
    np.save(in_angles, angles)
    with open(geo_json, "w") as f:
        json.dump(geo_params, f)

    result = subprocess.run(
        [sys.executable, _WORKER, op, in_data, in_angles, geo_json, out_path],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"tigre worker ({op}) failed (code {result.returncode}).\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )

    out = np.load(out_path)
    for p in (in_data, in_angles, geo_json, out_path):
        try: os.remove(p)
        except OSError: pass
    try: os.rmdir(tmp)
    except OSError: pass
    return out


def safe_atb(maps_2d, geo_params, angles, flip_v=True):
    """2D maps [n,H,W] -> 3D volume [x,y,z]."""
    if flip_v:
        maps_2d = np.ascontiguousarray(maps_2d[:, ::-1, :])
    U_zyx = _run_worker("atb", maps_2d, angles, geo_params)
    return np.transpose(U_zyx, (2, 1, 0))


def safe_ax(volume_xyz, geo_params, angles, flip_v=True):
    """
    3D volume [x,y,z] -> 2D projections [n,H,W].
    generateData 규약(transpose (2,1,0) + [:, ::-1, :])을 맞춰서
    measure의 residual map과 같은 좌표계로 만든다.
    """
    vol_zyx = np.transpose(volume_xyz, (2, 1, 0)).copy()   # [x,y,z]->[z,y,x]
    P = _run_worker("ax", vol_zyx, angles, geo_params)      # [n,H,W]
    if flip_v:
        P = np.ascontiguousarray(P[:, ::-1, :])            # generateData와 동일
    return P