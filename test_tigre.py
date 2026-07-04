# test_tigre.py  ← 프로젝트 루트(/workspace/activeNAF)에서 실행
import pickle, numpy as np
from src.tigre_ops import safe_ax, geo_params_from_pickle_data

with open("/workspace/activeNAF/data/pickles/001.pickle", "rb") as f:
    d = pickle.load(f)

geo = geo_params_from_pickle_data(d)
vol = d["image"].astype(np.float32)

# (1) 각도 1개 — TIGRE/worker가 살아있나 최소 확인
P = safe_ax(vol, geo, np.array([0.0], dtype=np.float32))
print("1 angle OK:", P.shape)

# (2) pool 전체 각도(50개) — angle_check가 던지는 만큼
angles = np.asarray(d["train"]["angles"], dtype=np.float32)
P = safe_ax(vol, geo, angles)
print("all angles OK:", P.shape, "n_angles =", len(angles))