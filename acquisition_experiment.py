"""
acquisition_experiment.py
=========================
Adaptive acquisition experiment: from the bootstrap views, add one angle at a
time and track lesion CRC/CNR vs #views, for 4 selection strategies:

    lesion  : project the LESION+shell-masked fisher U -> argmax angle
    full    : project the FULL fisher U -> argmax angle          (global-IG-like)
    uniform : fill the largest angular gap
    random  : random candidate

Ceiling = the 50-view lesion CRC/CNR (train that separately for the reference line).

Reuses AcquisitionTrainer (training / dataset / eval). Each round:
    (re)train on current active set -> eval CRC -> compute U -> pick next angle -> add.

Run from project root, e.g.:
    python acquisition_experiment.py --mode lesion --add 12 --seed 0
    python acquisition_experiment.py --config ./config/headNeck_uniform.yaml --mode full --add 12
"""
import os, os.path as osp, argparse, csv
import numpy as np
import torch

from run_acquisition import AcquisitionTrainer
from src.config.configloading import load_config
from src.render import run_network
from src.tigre_ops import safe_ax, geo_params_from_pickle_data
from src.evaluation import make_lesion_background, lesion_metrics
import pickle


# ---------------- fisher U (last-layer Laplace), compact ----------------
_feat = {}
def _hook(m, inp): _feat["h"] = inp[0].detach()

@torch.no_grad()
def compute_fisher_U(net, rays, voxels, n_samples, netchunk, reg, device, maxrays=30000):
    last = net.layers[-1]
    handle = last.register_forward_pre_hook(_hook)
    Hd = last.in_features
    rays = rays.reshape(-1, 8)
    if rays.shape[0] > maxrays:
        rays = rays[torch.randperm(rays.shape[0], device=rays.device)[:maxrays]]
    t = torch.linspace(0., 1., n_samples, device=device)
    P = Hd + 1
    F = torch.zeros(P, dtype=torch.float64, device=device)
    RCH = max(1, netchunk // n_samples)
    for i in range(0, rays.shape[0], RCH):
        rb = rays[i:i+RCH]
        ro, rd, near, far = rb[:, :3], rb[:, 3:6], rb[:, 6:7], rb[:, 7:8]
        z = near*(1-t) + far*t
        dists = z[:, 1:] - z[:, :-1]
        dists = torch.cat([dists, 1e-10*torch.ones_like(dists[:, :1])], -1)
        dists = dists * torch.norm(rd[:, None, :], dim=-1)
        pts = (ro[:, None, :] + rd[:, None, :]*z[:, :, None]).clamp(-(net.bound-1e-6), net.bound-1e-6).reshape(-1, 3)
        d = net(pts).squeeze(-1); h = _feat["h"]
        R = rb.shape[0]
        d = d.reshape(R, n_samples); h = h.reshape(R, n_samples, Hd)
        sp = (d*(1-d)).unsqueeze(-1)
        gw = (dists[..., None]*sp*h).sum(1); gb = (dists*sp.squeeze(-1)).sum(1, keepdim=True)
        g = torch.cat([gw, gb], -1).double()
        F += (g*g).sum(0)
    lam = reg * F.mean(); inv = 1.0/(F+lam)
    vox = voxels.reshape(-1, 3)
    u = torch.empty(vox.shape[0], dtype=torch.float64, device=device)
    for i in range(0, vox.shape[0], netchunk):
        xb = vox[i:i+netchunk]
        d = net(xb).squeeze(-1); h = _feat["h"]
        sp = d*(1-d)
        g2 = torch.cat([(sp[:, None]*h)**2, (sp[:, None])**2], -1).double()
        u[i:i+netchunk] = (g2*inv).sum(-1)
    handle.remove()
    return u.reshape(voxels.shape[:3]).cpu().numpy().astype(np.float32)


def project_argmax(U, geo, dataset):
    """score candidate angles by projected U, return best pool index."""
    cand = dataset.candidate_inds
    cand_ang = np.asarray([float(dataset.pool_angles[i]) for i in cand])
    proj = np.asarray(safe_ax(U, geo, cand_ang)).reshape(len(cand), -1).sum(1)
    best_local = int(np.argmax(proj))
    return cand[best_local], cand_ang[best_local], proj

def pick_uniform(dataset):
    cand = dataset.candidate_inds
    active = np.asarray(dataset.active_angles)
    best, bestgap = cand[0], -1
    for i in cand:
        a = float(dataset.pool_angles[i])
        gap = np.min(np.abs(active - a))
        if gap > bestgap: bestgap, best = gap, i
    return best

def pick_random(dataset, rng):
    cand = dataset.candidate_inds
    return cand[int(rng.integers(len(cand)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="./config/headNeck_uniform.yaml")
    ap.add_argument("--mode", choices=["lesion", "full", "uniform", "random"], required=True)
    ap.add_argument("--add", type=int, default=12, help="how many views to add")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reg", type=float, default=1e-2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.config)
    epochs = cfg["train"]["epoch"]; netchunk = cfg["render"]["netchunk"]; n_samples = cfg["render"]["n_samples"]

    trainer = AcquisitionTrainer(cfg, device)
    geo = geo_params_from_pickle_data(pickle.load(open(cfg["exp"]["datadir"], "rb")))
    gt = trainer.eval_dset.image.cpu().numpy()
    lmask = np.asarray(trainer.eval_dset.lesion_mask)
    lesion, background = make_lesion_background(lmask, 3, 1)
    roi = ((np.asarray(lesion) > 0.5) | (np.asarray(background) > 0.5)).astype(np.float32)
    rng = np.random.default_rng(args.seed)

    out = args.out or f"acq_curve_{args.mode}_seed{args.seed}.csv"
    rows = []
    for r in range(args.add + 1):
        n_views = trainer.train_dset.n_samples
        # (re)train from scratch each round (fair, avoids warm-start collapse)
        if r > 0:
            trainer.reset_model()
        trainer.refresh_dataloader()
        trainer.train_inner(epochs, tag=f"[{args.mode}|{n_views}v]")

        # eval lesion metrics on current recon
        with torch.no_grad():
            pred = run_network(trainer.voxels, trainer.net, netchunk).squeeze().cpu().numpy()
        met = lesion_metrics(pred, gt, lmask)
        met = {k: float(v) for k, v in met.items()}
        print(f"[{args.mode}] views={n_views}  " + "  ".join(f"{k}={v:.4f}" for k, v in met.items()), flush=True)
        rows.append({"n_views": n_views, **met})
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

        if r == args.add:
            break
        # ---- pick next angle ----
        if args.mode in ("lesion", "full"):
            U = compute_fisher_U(trainer.net, trainer.train_dset.rays, trainer.voxels,
                                 n_samples, netchunk, args.reg, device)
            if args.mode == "lesion":
                U = U * roi
            best_idx, best_ang, _ = project_argmax(U, geo, trainer.train_dset)
        elif args.mode == "uniform":
            best_idx = pick_uniform(trainer.train_dset)
        else:
            best_idx = pick_random(trainer.train_dset, rng)
        added = trainer.train_dset.add_view(best_idx)
        print(f"[{args.mode}] added angle {np.rad2deg(float(added)):.1f} deg -> {trainer.train_dset.n_samples} views", flush=True)

    print(f"\n[done] curve saved to {out}", flush=True)

if __name__ == "__main__":
    main()