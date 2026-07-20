"""
fisher_gen.py  (model-aware uncertainty #2: last-layer diagonal Laplace / Fisher)
=================================================================================
Principled epistemic uncertainty: instead of "how much does the output wobble"
(MC), we ask "how well did the 12 measured views constrain the parameters", and
propagate that to each voxel's density.

Last-layer approximation (tractable): treat only the final Linear layer
theta = [W (hidden_dim), b (1)] as uncertain (hidden_dim+1 params).

  density(x) = sigmoid(z(x)),  z(x) = W . h(x) + b
  d density / d theta = sigmoid'(z) * [h(x), 1] = d(1-d) * [h(x), 1]

Fisher diagonal from the measured projections (Gauss-Newton for MSE):
  proj_r = sum_k dist_k * density(x_k)          (line integral along ray r)
  g_r = d proj_r / d theta = sum_k dist_k * d_k(1-d_k) * [h(x_k), 1]
  F_j = sum_r g_r[j]^2                          (diagonal Fisher)
  posterior var of theta_j ~ 1 / (F_j + lambda)

Voxel uncertainty (propagate posterior to the density output):
  u(v) = sum_j ( d density(v)/d theta_j )^2 / (F_j + lambda)

Voxels that depend on parameter directions the 12 views did NOT constrain
(small F_j) get large u -- data under-determination, NOT output magnitude.

Run from project root:
    python fisher_gen.py --config ./config/headNeck.yaml \
        --ckpt logs/headneck_uniform12_005/eval/views_012_epoch_01500/ckpt.tar
"""
import os, os.path as osp, argparse
import numpy as np
import torch

from src.config.configloading import load_config
from src.network import get_network
from src.encoder import get_encoder
from src.dataset import TIGREDataset as Dataset

def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="./config/headNeck.yaml")
    p.add_argument("--ckpt",   default="logs/headneck_uniform50_005/eval/views_050_epoch_01500/ckpt.tar")
    p.add_argument("--out",    default="fisher_005_50/fisher_uncertainty.npy")
    p.add_argument("--out_sens", default="fisher_005_50/sens_uncertainty.npy",
                   help="control map: sum((d density/d theta)^2) WITHOUT /F. "
                        "if this scores ~ fisher, the win is the density factor, not 1/F.")
    p.add_argument("--maxrays", type=int,   default=40000)   # subsample training rays for F
    p.add_argument("--reg",     type=float, default=1e-2)    # lambda = reg * mean(F)  (prior precision)
    p.add_argument("--chunk",   type=int,   default=200000)  # points per network call
    return p.parse_args()

def build_net(cfg, device):
    net_type = cfg["network"].pop("net_type")
    net = get_network(net_type)(get_encoder(**cfg["encoder"]), **cfg["network"]).to(device)
    return net

# ---- capture the input to the last Linear layer (= hidden feature h) ----
_feat = {}
def _hook(module, inp):
    _feat["h"] = inp[0].detach()

def density_and_h(net, pts_flat, last_linear):
    """forward net on flat points; return density d [N] and hidden feat h [N,H]."""
    d = net(pts_flat).squeeze(-1)          # post-sigmoid density
    h = _feat["h"]                         # [N, hidden_dim]
    return d, h

def main():
    a = parse()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(a.config)
    n_samples = cfg["render"]["n_samples"]

    dset = Dataset(cfg["exp"]["datadir"], cfg["train"]["n_rays"], "val", device)
    voxels = dset.voxels                    # [X,Y,Z,3]
    vol_shape = voxels.shape[:3]

    net = build_net(cfg, device)
    ckpt = torch.load(a.ckpt, map_location=device)
    net.load_state_dict(ckpt["network"]); net.eval()
    last_linear = net.layers[-1]
    last_linear.register_forward_pre_hook(_hook)
    Hdim = last_linear.in_features
    print(f"[load] ckpt epoch {ckpt.get('epoch')}  last-layer in={Hdim} params={Hdim+1}", flush=True)

    # ---------- training rays for the Fisher ----------
    train = Dataset(cfg["exp"]["datadir"], cfg["train"]["n_rays"], "train", device)
    rays = getattr(train, "rays", None)
    if rays is None:
        raise RuntimeError("train_dset has no .rays attribute; inspect dataset API")
    rays = rays.reshape(-1, 8)
    if rays.shape[0] > a.maxrays:
        idx = torch.randperm(rays.shape[0], device=rays.device)[:a.maxrays]
        rays = rays[idx]
    print(f"[fisher] using {rays.shape[0]} training rays, n_samples={n_samples}", flush=True)

    P = Hdim + 1
    F = torch.zeros(P, dtype=torch.float64, device=device)
    t_vals = torch.linspace(0., 1., n_samples, device=device)
    RCHUNK = max(1, a.chunk // n_samples)
    with torch.no_grad():
        for i in range(0, rays.shape[0], RCHUNK):
            rb = rays[i:i+RCHUNK]
            ro, rd, near, far = rb[:, :3], rb[:, 3:6], rb[:, 6:7], rb[:, 7:8]
            z = near * (1 - t_vals) + far * t_vals            # [R, S]
            dists = z[:, 1:] - z[:, :-1]
            dists = torch.cat([dists, 1e-10 * torch.ones_like(dists[:, :1])], -1)
            dists = dists * torch.norm(rd[:, None, :], dim=-1)   # [R,S]
            pts = ro[:, None, :] + rd[:, None, :] * z[:, :, None]
            bound = net.bound - 1e-6
            pts = pts.clamp(-bound, bound).reshape(-1, 3)
            d, h = density_and_h(net, pts, last_linear)         # [R*S], [R*S,H]
            R = rb.shape[0]
            d = d.reshape(R, n_samples); h = h.reshape(R, n_samples, Hdim)
            sp = (d * (1 - d)).unsqueeze(-1)                    # sigmoid' [R,S,1]
            # d proj / d theta  per ray:  sum_k dist_k * sigmoid'_k * [h_k, 1]
            gw = (dists[..., None] * sp * h).sum(1)             # [R,H]  (weights)
            gb = (dists * sp.squeeze(-1)).sum(1, keepdim=True)  # [R,1]  (bias)
            g = torch.cat([gw, gb], -1).double()               # [R,P]
            F += (g * g).sum(0)
    lam = a.reg * F.mean()
    inv = 1.0 / (F + lam)
    print(f"[fisher] F mean={F.mean():.3e} min={F.min():.3e} max={F.max():.3e}  lambda={lam:.3e}", flush=True)

    # ---------- propagate to voxels ----------
    vox = voxels.reshape(-1, 3)
    u    = torch.empty(vox.shape[0], dtype=torch.float64, device=device)  # fisher (/F)
    us   = torch.empty(vox.shape[0], dtype=torch.float64, device=device)  # sens-only (no /F)
    with torch.no_grad():
        for i in range(0, vox.shape[0], a.chunk):
            xb = vox[i:i+a.chunk]
            d, h = density_and_h(net, xb, last_linear)          # [M], [M,H]
            sp = (d * (1 - d))                                  # [M]
            gw = sp[:, None] * h                                # [M,H]
            gb = sp[:, None]                                    # [M,1]
            g2 = torch.cat([gw * gw, gb * gb], -1).double()     # [M,P]
            u[i:i+a.chunk]  = (g2 * inv).sum(-1)                # posterior var (data-weighted)
            us[i:i+a.chunk] = g2.sum(-1)                        # sensitivity only (density factor)
    fisher_unc = u.reshape(vol_shape).cpu().numpy().astype(np.float32)
    sens_unc   = us.reshape(vol_shape).cpu().numpy().astype(np.float32)

    os.makedirs(osp.dirname(a.out), exist_ok=True)
    np.save(a.out, fisher_unc)
    os.makedirs(osp.dirname(a.out_sens), exist_ok=True)
    np.save(a.out_sens, sens_unc)
    print(f"\n[saved] {a.out}       mean={fisher_unc.mean():.4e} max={fisher_unc.max():.4e}", flush=True)
    print(f"[saved] {a.out_sens}  mean={sens_unc.mean():.4e} max={sens_unc.max():.4e}", flush=True)

if __name__ == "__main__":
    main()