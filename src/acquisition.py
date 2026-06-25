"""
acquisition.py
==============
Lesion-aware adaptive view selection via *angle-perturbation ensembles*.

Given a NAF model trained on the current active view set, this module scores
every candidate angle by rendering a small ensemble of angle-perturbed views
{theta + delta_k} and measuring the pixel-wise variance across that ensemble.
High variance ==> the model is inconsistent around that angle ==> acquiring it
is expected to help.

This is the core of the method and is deliberately kept SEPARATE from the
dataset/trainer/render code:
  - perturbation comes from the *angle* (get_rays is re-called), NOT from a
    model perturbation (deep ensemble / MC dropout) and NOT from ray jitter.
  - render()'s internal `perturb` (ray-sample stratification) is turned OFF so
    that the only source of variance is the angular offset.

Open design points (intentionally left as hooks, not hard-coded):
  - tau_mode == "stratified": attenuation-stratified noise floor (TODO).
  - candidate selection: currently top-variance argmax. The recursive
    outlier-following search plugs in at `select_next_view`.
"""

import numpy as np
import torch

from .render import render


# ------------------------------------------------------------------ #
#  Rendering helpers
# ------------------------------------------------------------------ #
@torch.no_grad()
def render_view(angle, dataset, net, net_fine, render_conf, device, chunk=None):
    """
    Render a full projection [H, W] for a single angle (radians) using the
    current NAF model. No GT is required -- this is pure forward rendering.
    """
    H = int(dataset.geo.nDetector[1])
    W = int(dataset.geo.nDetector[0])

    rays = dataset._rays_for_angle(angle).reshape(-1, 8).to(device)  # [H*W, 8]

    if chunk is None:
        # reuse netchunk-ish batching; fall back to a safe default
        chunk = render_conf.get("netchunk", 1024 * 64)

    accs = []
    for i in range(0, rays.shape[0], chunk):
        accs.append(render(rays[i:i + chunk], net, net_fine, **render_conf)["acc"])
    acc = torch.cat(accs, 0).reshape(H, W)
    return acc


@torch.no_grad()
def angle_perturbation_variance(angle, dataset, net, net_fine,
                                render_conf, acq_conf, device):
    """
    Render an angle-perturbation ensemble around `angle` and return the
    pixel-wise variance map [H, W].

    acq_conf keys used:
      n_perturb   : int   K, ensemble size
      perturb_deg : float maximum angular offset (degrees)
      perturb_mode: "linspace" (symmetric, deterministic) or "uniform" (random)
    """
    K = int(acq_conf["n_perturb"])
    delta = np.deg2rad(float(acq_conf["perturb_deg"]))
    mode = acq_conf.get("perturb_mode", "linspace")

    if mode == "linspace":
        offsets = np.linspace(-delta, delta, K)
    elif mode == "uniform":
        offsets = np.random.uniform(-delta, delta, K)
    else:
        raise ValueError(f"unknown perturb_mode: {mode}")

    # variance must come from the ANGLE only -> disable ray-sample jitter.
    rc = dict(render_conf)
    rc["perturb"] = False

    renders = []
    for off in offsets:
        acc = render_view(angle + float(off), dataset, net, net_fine, rc, device)
        renders.append(acc)

    stack = torch.stack(renders, dim=0)        # [K, H, W]
    var_map = stack.var(dim=0, unbiased=True)  # [H, W]
    return var_map


# ------------------------------------------------------------------ #
#  Tau (noise-floor) calibration
# ------------------------------------------------------------------ #
@torch.no_grad()
def calibrate_tau(var_maps, dataset, net, net_fine, render_conf, acq_conf, device):
    """
    Compute the noise-floor tau used to suppress noise-only variance before
    scoring. NAF's nonlinear training breaks any direct analytic map from
    projection-domain sigma to output-domain variance, so tau is calibrated
    empirically from measured variance rather than from sigma directly.

    Modes:
      "fixed"         : tau = acq_conf["tau"] (debugging / sanity baseline)
      "random_angles" : sample `tau_n_angles` random angles, render the
                        angle-perturbation ensemble at each, pool all pixel
                        variances, and take the `tau_percentile`-th percentile.
                        A low percentile (25) targets the noise-only floor while
                        rejecting angles that happen to hit lesions/edges.
      "global"        : like random_angles but pooled over the *candidate*
                        variance maps already computed (no extra rendering).
      "stratified"    : attenuation-stratified floor (sigma^2(p) ~ exp(p)/I0).
                        NOT IMPLEMENTED -- next design decision.
    """
    mode = acq_conf.get("tau_mode", "random_angles")

    if mode == "fixed":
        return float(acq_conf["tau"])

    if mode == "random_angles":
        n_null = int(acq_conf.get("tau_n_angles", 30))
        q = float(acq_conf.get("tau_percentile", 25.0))
        seed = acq_conf.get("tau_seed", None)
        rng = np.random.default_rng(seed)

        # sample angles across the acquisition arc (pool range)
        lo = float(np.min(dataset.pool_angles))
        hi = float(np.max(dataset.pool_angles))
        null_angles = rng.uniform(lo, hi, size=n_null)

        pooled = []
        for ang in null_angles:
            vm = angle_perturbation_variance(
                float(ang), dataset, net, net_fine, render_conf, acq_conf, device
            )
            pooled.append(vm.flatten())
        pooled = torch.cat(pooled, dim=0)
        tau = torch.quantile(pooled, q / 100.0).item()
        return tau

    if mode == "global":
        q = float(acq_conf.get("tau_percentile", 25.0))
        pooled = torch.stack([vm.flatten() for vm in var_maps], dim=0).flatten()
        tau = torch.quantile(pooled, q / 100.0).item()
        return tau

    if mode == "stratified":
        raise NotImplementedError(
            "attenuation-stratified tau floor is not implemented yet "
            "(next design step: sigma^2(p) ~ exp(p)/I0 from Poisson physics)."
        )

    raise ValueError(f"unknown tau_mode: {mode}")


def variance_to_score(var_map, tau, reduction="sum"):
    """
    Reduce a pixel-wise variance map to a single candidate score after
    subtracting the noise floor tau.

    NOTE: `sum` lets large unobserved regions dominate (confound #1/#3). This is
    the simple conference baseline; ROI-weighting / scale-filtering would plug
    in here if we later decide the global signal is too edge-dominated.
    """
    excess = (var_map - tau).clamp(min=0.0)
    if reduction == "sum":
        return excess.sum()
    elif reduction == "mean":
        return excess.mean()
    else:
        raise ValueError(f"unknown reduction: {reduction}")


# ------------------------------------------------------------------ #
#  Candidate selection (the oracle)
# ------------------------------------------------------------------ #
@torch.no_grad()
def select_next_view(net, net_fine, dataset, render_conf, acq_conf, device):
    """
    Score every candidate angle and return the pool index of the next view to
    acquire, plus a diagnostics dict.

    Workflow:
      1. For each candidate, render the angle-perturbation ensemble -> var map.
      2. Calibrate tau from the pooled variance.
      3. Score each candidate = aggregate(excess variance over tau).
      4. Pick the outlier (argmax). [recursive outlier-following hooks here]
    """
    was_training = net.training
    net.eval()
    if net_fine is not None:
        net_fine.eval()

    cand_inds = dataset.candidate_inds
    if len(cand_inds) == 0:
        raise RuntimeError("no candidate views left to acquire")

    # 1. variance maps for all candidates
    var_maps = []
    for idx in cand_inds:
        angle = float(dataset.pool_angles[idx])
        vm = angle_perturbation_variance(
            angle, dataset, net, net_fine, render_conf, acq_conf, device
        )
        var_maps.append(vm)

    # 2. tau (random_angles mode renders its own null samples; global reuses var_maps)
    tau = calibrate_tau(
        var_maps, dataset, net, net_fine, render_conf, acq_conf, device
    )

    # 3. scores
    reduction = acq_conf.get("score_reduction", "sum")
    scores = np.array(
        [variance_to_score(vm, tau, reduction).item() for vm in var_maps]
    )

    # 4. pick outlier (simple argmax for now)
    #    TODO: recursive outlier-following -- e.g. restrict to candidates whose
    #    score lies in the upper tail of the score distribution, then refine.
    best_local = int(np.argmin(scores))
    best_idx = cand_inds[best_local]

    if was_training:
        net.train()
        if net_fine is not None:
            net_fine.train()

    info = {
        "best_score": float(scores[best_local]),
        "best_angle_deg": float(np.rad2deg(dataset.pool_angles[best_idx])),
        "tau": float(tau),
        "scores": scores,
        "cand_inds": cand_inds,
    }
    return best_idx, info