"""
mc_gen.py  (model-aware uncertainty #1: MC weight perturbation)
===============================================================
Loads the trained NAF checkpoint, perturbs the network WEIGHTS with small
Gaussian noise K times, re-renders the density volume each time via the SAME
run_network(voxels) path the trainer uses, and takes the voxel-wise standard
deviation across the K renders.

Because the perturbation goes THROUGH the nonlinear network f_theta (not a
linear projector), pred no longer cancels -- this map depends on what the model
learned. Expectation: a naive "how much does the output wobble" signal, so it
will likely track high-contrast structure (bone) more than the low-contrast
lesion. That is exactly the baseline we want to compare against Fisher.

Run from project root:
    python mc_gen.py --config ./config/headNeck.yaml \
        --ckpt logs/headneck_uniform12_005/eval/views_012_epoch_01500/ckpt.tar
"""
import os, os.path as osp, argparse, copy
import numpy as np
import torch

from src.config.configloading import load_config
from src.render import run_network
from src.network import get_network
from src.encoder import get_encoder
from src.dataset import TIGREDataset as Dataset

def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="./config/headNeck.yaml")
    p.add_argument("--ckpt",   default="logs/headneck_uniform12_005/eval/views_012_epoch_01500/ckpt.tar")
    p.add_argument("--out",    default="mc_005/mc_uncertainty.npy")
    p.add_argument("--K",      type=int,   default=40)      # perturbation samples
    p.add_argument("--noise",  type=float, default=0.02)    # per-tensor noise fraction (of param std)
    p.add_argument("--seed",   type=int,   default=0)
    p.add_argument("--include_encoder", action="store_true",
                   help="also perturb the hashgrid encoder (default: MLP-only, "
                        "because flatly perturbing the hash table injects incoherent "
                        "high-freq noise -> near-random map)")
    return p.parse_args()

def build_net(cfg, device):
    net_type = cfg["network"].pop("net_type")
    network  = get_network(net_type)
    encoder  = get_encoder(**cfg["encoder"])
    net = network(encoder, **cfg["network"]).to(device)
    return net

@torch.no_grad()
def render_volume(net, voxels, netchunk):
    return run_network(voxels, net, netchunk).squeeze()

def main():
    a = parse()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(a.config)
    netchunk = cfg["render"]["netchunk"]

    # dataset (for the voxel grid) + net
    dset = Dataset(cfg["exp"]["datadir"], cfg["train"]["n_rays"], "val", device)
    voxels = dset.voxels
    net = build_net(cfg, device)

    ckpt = torch.load(a.ckpt, map_location=device)
    net.load_state_dict(ckpt["network"])
    net.eval()
    print(f"[load] ckpt {a.ckpt} (epoch {ckpt.get('epoch')})", flush=True)

    orig = copy.deepcopy(net.state_dict())

    # sanity: baseline render should match saved image_pred.npy
    base = render_volume(net, voxels, netchunk).cpu().numpy()
    print(f"[base] volume shape={base.shape}  mean={base.mean():.4e}", flush=True)
    pred_path = osp.join(osp.dirname(a.ckpt), "image_pred.npy")
    if osp.exists(pred_path):
        saved = np.load(pred_path)
        if saved.shape == base.shape:
            print(f"[check] corr(base, saved image_pred) = "
                  f"{np.corrcoef(base.ravel(), saved.ravel())[0,1]:+.5f}  (want ~1.0)", flush=True)

    # MC over weight perturbations
    torch.manual_seed(a.seed)
    # precompute per-tensor sigma = noise_frac * std(param)
    # default: MLP-only (skip encoder/hashgrid) for a coherent, fair MC signal
    def perturbable(name):
        if a.include_encoder:
            return True
        return not name.startswith("encoder")
    sigmas = {k: a.noise * v.detach().std() for k, v in orig.items()
              if torch.is_floating_point(v) and v.numel() > 1 and perturbable(k)}
    print(f"[perturb] {len(sigmas)} tensors "
          f"({'MLP+encoder' if a.include_encoder else 'MLP-only'}): "
          f"{list(sigmas.keys())}", flush=True)

    mean = np.zeros(base.shape, dtype=np.float64)
    m2   = np.zeros(base.shape, dtype=np.float64)   # sum of squares for online std
    for k in range(a.K):
        net.load_state_dict(orig)                    # reset to trained weights
        with torch.no_grad():
            for name, p in net.named_parameters():
                if name in sigmas and sigmas[name] > 0:
                    p.add_(torch.randn_like(p) * sigmas[name])
        vol = render_volume(net, voxels, netchunk).cpu().numpy().astype(np.float64)
        mean += vol; m2 += vol * vol
        if (k + 1) % 5 == 0:
            print(f"  [mc {k+1:2d}/{a.K}] running mean={mean.mean()/(k+1):.4e}", flush=True)

    mean /= a.K
    var = np.clip(m2 / a.K - mean * mean, 0, None)
    mc_unc = np.sqrt(var).astype(np.float32)         # voxel-wise std = uncertainty

    net.load_state_dict(orig)                        # restore
    os.makedirs(osp.dirname(a.out), exist_ok=True)
    np.save(a.out, mc_unc)
    print(f"\n[saved] {a.out}  shape={mc_unc.shape}  "
          f"mean={mc_unc.mean():.4e} max={mc_unc.max():.4e}", flush=True)

if __name__ == "__main__":
    main()