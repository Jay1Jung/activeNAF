import os
import os.path as osp
import tigre
from tigre.utilities.geometry import Geometry
from tigre.utilities import gpu
import numpy as np
import yaml
import nibabel as nib

import pickle
import scipy.ndimage
from tigre.utilities import CTnoise

import argparse


os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def config_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ctPath", required=True, type=str,
                        help="Path to CT .nii/.nii.gz file")
    parser.add_argument("--labelPath", default=None, type=str,
                        help="Path to label (tumor mask) .nii/.nii.gz file")
    parser.add_argument("--configPath", required=True, type=str,
                        help="Path to geometry config yaml")
    parser.add_argument("--outputName", default="abdomen_tumor_50", type=str,
                        help="Name of output data")
    parser.add_argument("--outputFolder", default="./data", type=str,
                        help="folder of output data")
    return parser


def main():
    parser = config_parser()
    args = parser.parse_args()
    outputPath = osp.join(args.outputFolder, f"{args.outputName}.pickle")
    generator(args.ctPath, args.labelPath, args.configPath, outputPath, show=False)


# %% Geometry
class ConeGeometry_special(Geometry):
    """
    Cone beam CT geometry.
    """

    def __init__(self, data):
        Geometry.__init__(self)

        self.DSD = data["DSD"] / 1000  # Distance Source Detector      (m)
        self.DSO = data["DSO"] / 1000  # Distance Source Origin        (m)
        # Detector parameters
        self.nDetector = np.array(data["nDetector"])
        self.dDetector = np.array(data["dDetector"]) / 1000
        self.sDetector = self.nDetector * self.dDetector
        # Image parameters
        self.nVoxel = np.array(data["nVoxel"][::-1])
        self.dVoxel = np.array(data["dVoxel"][::-1]) / 1000
        self.sVoxel = self.nVoxel * self.dVoxel
        # Offsets
        self.offOrigin = np.array(data["offOrigin"][::-1]) / 1000
        self.offDetector = np.array(
            [data["offDetector"][1], data["offDetector"][0], 0]) / 1000
        # Auxiliary
        self.accuracy = data["accuracy"]
        # Mode
        self.mode = data["mode"]
        self.filter = data["filter"]


def convert_to_attenuation(data: np.array, rescale_slope: float, rescale_intercept: float):
    """
    HU -> attenuation (mu).
        HU = slope * data + intercept
        mu = mu_water + (mu_water - mu_air)/1000 * HU
    """
    HU = data * rescale_slope + rescale_intercept
    mu_water = 0.206
    mu_air = 0.0004
    mu = mu_water + (mu_water - mu_air) / 1000 * HU
    return mu


def loadImage(dirname, nVoxels, convert, rescale_slope, rescale_intercept, normalize=True):
    """
    Load CT image (.nii/.nii.gz).
    Returns the processed CT volume AND the (min, max) used for normalization,
    so the same geometry/resize can be applied to the label consistently.
    """
    if nVoxels is None:
        nVoxels = np.array((256, 256, 256))

    image_ori = nib.load(dirname).get_fdata().astype(np.float32)
    if convert:
        print("Convert from HU to attenuation")
        image = convert_to_attenuation(image_ori, rescale_slope, rescale_intercept)
    else:
        image = image_ori

    imageDim = image.shape
    zoom_factors = (nVoxels[0] / imageDim[0],
                    nVoxels[1] / imageDim[1],
                    nVoxels[2] / imageDim[2])

    if any(z != 1.0 for z in zoom_factors):
        print(f"Resize ct image from {imageDim} to {tuple(nVoxels)}")
        image = scipy.ndimage.zoom(image, zoom_factors, order=3, prefilter=False)

    image_max = float(np.max(image))
    image_min = float(np.min(image))
    print("Range of CT image is [%f, %f], mean: %f" % (image_min, image_max, np.mean(image)))

    if normalize and image_min != 0 and image_max != 1:
        print("Normalize range to [0, 1]")
        image = (image - image_min) / (image_max - image_min)

    return image, zoom_factors


def loadLabel(dirname, zoom_factors):
    """
    Load tumor mask (.nii/.nii.gz).
    NO HU conversion, NO normalization. Resize with nearest-neighbor (order=0)
    so the mask stays binary {0, 1}, using the SAME zoom factors as the CT.
    """
    label = nib.load(dirname).get_fdata().astype(np.float32)
    if any(z != 1.0 for z in zoom_factors):
        print(f"Resize label from {label.shape} with nearest-neighbor")
        label = scipy.ndimage.zoom(label, zoom_factors, order=0, prefilter=False)
    label = (label > 0.5).astype(np.float32)  # re-binarize to be safe
    print(f"Label tumor voxels after resize: {int(label.sum())}")
    return label


def generator(ctPath, labelPath, configPath, outputPath, show=False):
    """
    Generate projections given CT image and configuration.
    Optionally store a tumor mask aligned to the CT volume.
    """
    # Load configuration
    with open(configPath, "r") as handle:
        data = yaml.safe_load(handle)

    # Load CT image
    geo = ConeGeometry_special(data)
    img, zoom_factors = loadImage(ctPath, data["nVoxel"], data["convert"],
                                  data["rescale_slope"], data["rescale_intercept"],
                                  data["normalize"])
    data["image"] = img.copy()

    # Load label (tumor mask) — aligned to CT, NOT projected
    if labelPath is not None:
        data["lesion_mask"] = loadLabel(labelPath, zoom_factors)
    else:
        data["lesion_mask"] = None

    # Generate training images
    if data["randomAngle"] is False:
        data["train"] = {"angles": np.linspace(0, data["totalAngle"] / 180 * np.pi, data["numTrain"] + 1)[:-1] + data["startAngle"] / 180 * np.pi}
    else:
        data["train"] = {"angles": np.sort(np.random.rand(data["numTrain"]) * data["totalAngle"] / 180 * np.pi) + data["startAngle"] / 180 * np.pi}
    projections = tigre.Ax(np.transpose(img, (2, 1, 0)).copy(), geo, data["train"]["angles"])[:, ::-1, :]
    if data["noise"] and data["normalize"]:
        print("Add noise to projections")
        noise_projections = CTnoise.add(projections, Poisson=1e5, Gaussian=np.array([0, 10]))
        noise_projections[noise_projections < 0.0] = 0.0
        data["train"]["projections"] = noise_projections
    else:
        data["train"]["projections"] = projections

    # Generate validation images
    data["val"] = {"angles": np.sort(np.random.rand(data["numVal"]) * 180 / 180 * np.pi) + data["startAngle"] / 180 * np.pi}
    projections = tigre.Ax(np.transpose(img, (2, 1, 0)).copy(), geo, data["val"]["angles"])[:, ::-1, :]
    if data["noise"] != 0 and data["normalize"]:
        print("Add noise to projections")
        noise_projections = CTnoise.add(projections, Poisson=1e5, Gaussian=np.array([0, data["noise"]]))
        data["val"]["projections"] = noise_projections
    else:
        data["val"]["projections"] = projections

    if show:
        print("Display ct image")
        tigre.plotimg(img.transpose((2, 0, 1)), dim="z")
        print("Display training images")
        tigre.plotproj(data["train"]["projections"][:, ::-1, :])

    # Save data
    os.makedirs(osp.dirname(outputPath), exist_ok=True)
    with open(outputPath, "wb") as handle:
        pickle.dump(data, handle, pickle.HIGHEST_PROTOCOL)

    print(f"Save files in {outputPath}")


if __name__ == "__main__":
    main()