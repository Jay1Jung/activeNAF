import numpy as np
from scipy.ndimage import binary_dilation


def make_lesion_background(lesion_mask, shell_iters=3, exclude_iters=1):
    """
    Build lesion ROI and a surrounding background shell.

    lesion_mask   : 3D bool/0-1 array, the lesion.
    shell_iters   : dilation iterations defining the OUTER edge of the shell.
    exclude_iters : dilation iterations defining the INNER edge (a guard band so
                    the shell does not touch lesion-edge partial-volume voxels).

    Returns (lesion_bool, background_bool), both 3D bool.
    background = dilate(lesion, shell_iters) AND NOT dilate(lesion, exclude_iters)
    """
    lesion = lesion_mask > 0.5
    inner = binary_dilation(lesion, iterations=exclude_iters)   # lesion + guard band
    outer = binary_dilation(lesion, iterations=shell_iters)     # lesion + shell
    background = outer & (~inner)
    return lesion, background


def roi_psnr(pred, gt, roi, data_range=None):
    """
    PSNR computed only over voxels in `roi`.
    pred, gt : 3D float arrays (same shape).
    roi      : 3D bool mask.
    data_range : peak value for PSNR. Defaults to gt.max()-gt.min() over the
                 whole volume (consistent across methods being compared).
    """
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    roi = np.asarray(roi, dtype=bool)

    if roi.sum() == 0:
        return float("nan")
    if data_range is None:
        data_range = float(gt.max() - gt.min())
    if data_range <= 0:
        return float("nan")

    mse = np.mean((pred[roi] - gt[roi]) ** 2)
    if mse <= 0:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / mse))


def cnr(volume, lesion, background):
    """
    Contrast-to-noise ratio on a single volume.
    CNR = (mean_lesion - mean_background) / std_background

    Higher = lesion stands out more clearly above background noise = more detectable.
    """
    volume = np.asarray(volume, dtype=np.float64)
    if lesion.sum() == 0 or background.sum() == 0:
        return float("nan")
    mean_les = volume[lesion].mean()
    mean_bg = volume[background].mean()
    std_bg = volume[background].std()
    if std_bg <= 0:
        return float("nan")
    return float((mean_les - mean_bg) / std_bg)


def crc(pred, gt, lesion, background):
    """
    Contrast recovery coefficient (NEMA-style, mu-domain).
    CRC = (mean_les_pred/mean_bg_pred - 1) / (mean_les_gt/mean_bg_gt - 1)

    1.0 = contrast fully recovered; 0.0 = lesion contrast lost in reconstruction.
    Uses mu-ratio as the "activity" analogue. Assumes positive mu means
    (true for normalized attenuation volumes).
    """
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if lesion.sum() == 0 or background.sum() == 0:
        return float("nan")

    def contrast(vol):
        mbg = vol[background].mean()
        if mbg == 0:
            return float("nan")
        return vol[lesion].mean() / mbg - 1.0

    c_pred = contrast(pred)
    c_gt = contrast(gt)
    if not np.isfinite(c_pred) or not np.isfinite(c_gt) or c_gt == 0:
        return float("nan")
    return float(c_pred / c_gt)


def lesion_metrics(image_pred, image_gt, lesion_mask,
                   shell_iters=3, exclude_iters=1, data_range=None):
    """
    Compute all lesion-specific metrics in one call.

    image_pred, image_gt : 3D mu-domain volumes (same shape).
    lesion_mask          : 3D lesion mask (bool or 0/1).

    Returns dict: roi_psnr, cnr_pred, cnr_gt, cnr_ratio, crc,
                  n_lesion, n_background.

    cnr_gt is the ceiling (CNR on the ground truth); cnr_ratio = cnr_pred/cnr_gt
    tells you what fraction of the achievable detectability is recovered.
    """
    image_pred = np.asarray(image_pred, dtype=np.float64)
    image_gt = np.asarray(image_gt, dtype=np.float64)
    lesion, background = make_lesion_background(lesion_mask, shell_iters, exclude_iters)

    cnr_pred = cnr(image_pred, lesion, background)
    cnr_gt = cnr(image_gt, lesion, background)
    cnr_ratio = (cnr_pred / cnr_gt) if (np.isfinite(cnr_gt) and cnr_gt != 0) else float("nan")

    return {
        "roi_psnr": roi_psnr(image_pred, image_gt, lesion, data_range),
        "cnr_pred": cnr_pred,
        "cnr_gt": cnr_gt,
        "cnr_ratio": cnr_ratio,
        "crc": crc(image_pred, image_gt, lesion, background),
        "n_lesion": int(lesion.sum()),
        "n_background": int(background.sum()),
    }


if __name__ == "__main__":
    # quick self-test on a synthetic volume
    rng = np.random.default_rng(0)
    vol_gt = rng.normal(0.2, 0.01, size=(60, 60, 60))
    lesion = np.zeros((60, 60, 60), dtype=bool)
    lesion[28:32, 28:32, 28:32] = True
    vol_gt[lesion] += 0.05                       # lesion is brighter in GT

    # "good" reconstruction: keeps contrast; "bad": washes lesion out
    vol_good = vol_gt + rng.normal(0, 0.005, vol_gt.shape)
    vol_bad = vol_gt.copy()
    vol_bad[lesion] -= 0.05                       # lesion contrast removed

    print("GOOD:", lesion_metrics(vol_good, vol_gt, lesion))
    print("BAD :", lesion_metrics(vol_bad, vol_gt, lesion))