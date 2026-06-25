import torch
import pickle
import os
import sys
import numpy as np

from torch.utils.data import DataLoader, Dataset


class ConeGeometry(object):
    """
    Cone beam CT geometry. Note that we convert to meter from millimeter.
    """

    def __init__(self, data):

        # VARIABLE                                          DESCRIPTION                    UNITS
        # -------------------------------------------------------------------------------------
        self.DSD = data["DSD"] / 1000  # Distance Source Detector      (m)
        self.DSO = data["DSO"] / 1000  # Distance Source Origin        (m)
        # Detector parameters
        self.nDetector = np.array(
            data["nDetector"]
        )  # number of pixels              (px)
        self.dDetector = (
            np.array(data["dDetector"]) / 1000
        )  # size of each pixel            (m)
        self.sDetector = (
            self.nDetector * self.dDetector
        )  # total size of the detector    (m)
        # Image parameters
        self.nVoxel = np.array(data["nVoxel"])  # number of voxels              (vx)
        self.dVoxel = (
            np.array(data["dVoxel"]) / 1000
        )  # size of each voxel            (m)
        self.sVoxel = self.nVoxel * self.dVoxel  # total size of the image       (m)

        # Offsets
        self.offOrigin = (
            np.array(data["offOrigin"]) / 1000
        )  # Offset of image from origin   (m)
        self.offDetector = (
            np.array(data["offDetector"]) / 1000
        )  # Offset of Detector            (m)

        # Auxiliary
        self.accuracy = data[
            "accuracy"
        ]  # Accuracy of FWD proj          (vx/sample)  # noqa: E501
        # Mode
        self.mode = data["mode"]  # parallel, cone                ...
        self.filter = data["filter"]


class TIGREDataset(Dataset):
    """
    TIGRE dataset with *dynamic* (adaptive-acquisition) train set.

    Change vs. original NAF:
      - For type=="train", ALL projections in the pickle are kept as a candidate
        POOL. Only the bootstrap views are placed in the ACTIVE set at init.
      - `add_view(pool_idx)` moves one candidate from the pool into the active set,
        which is what the outer adaptive loop / acquisition oracle calls.
      - `__len__`, `__getitem__`, self.projs, self.rays all reflect the ACTIVE set
        only, so the existing trainer/DataLoader keeps working unchanged.

    val behaves exactly as in the original.
    """

    def __init__(
        self,
        path,
        n_rays=1024,
        type="train",
        device="cuda",
        bootstrap_angles=None,   # list of angles IN DEGREES, e.g. [0, 90] or [0, 90, 180, 270]
    ):
        super().__init__()

        with open(path, "rb") as handle:
            data = pickle.load(handle)

        self.geo = ConeGeometry(data)
        self.type = type
        self.n_rays = n_rays
        self.device = device
        self.near, self.far = self.get_near_far(self.geo)

        if type == "train":
            if bootstrap_angles is None:
                bootstrap_angles = [0, 90]

            # ---- POOL: every projection/angle from the pickle is a candidate ----
            self.pool_projs = torch.tensor(
                data["train"]["projections"], dtype=torch.float32, device=device
            )                                      # [N_pool, H, W]
            self.pool_angles = np.asarray(data["train"]["angles"])  # [N_pool] (radians)
            self.n_pool = self.pool_angles.shape[0]

            # Detector pixel coordinate grid (used for random-ray sampling in training)
            coords = torch.stack(
                torch.meshgrid(
                    torch.linspace(
                        0, self.geo.nDetector[1] - 1, self.geo.nDetector[1], device=device
                    ),
                    torch.linspace(
                        0, self.geo.nDetector[0] - 1, self.geo.nDetector[0], device=device
                    ),
                    indexing="ij",
                ),
                -1,
            )
            self.coords = torch.reshape(coords, [-1, 2])
            self.image = torch.tensor(data["image"], dtype=torch.float32, device=device)
            self.voxels = torch.tensor(
                self.get_voxels(self.geo), dtype=torch.float32, device=device
            )

            # ---- ACTIVE set: start empty, then add bootstrap views ----
            self.active_inds = []                  # pool indices currently acquired
            self.projs = torch.empty(
                (0, *self.pool_projs.shape[1:]), dtype=torch.float32, device=device
            )
            self.rays = torch.empty(
                (0, self.geo.nDetector[1], self.geo.nDetector[0], 8),
                dtype=torch.float32, device=device,
            )
            self.n_samples = 0

            # Resolve each requested bootstrap angle to the nearest pool index, add it.
            for ang_deg in bootstrap_angles:
                pool_idx = self._nearest_pool_index(ang_deg)
                self.add_view(pool_idx)

            print(
                f"[Dataset] bootstrap with {self.n_samples} views "
                f"(pool size = {self.n_pool}); "
                f"active angles (deg) = {np.round(np.rad2deg(self.active_angles), 2).tolist()}"
            )

        elif type == "val":
            self.projs = torch.tensor(
                data["val"]["projections"], dtype=torch.float32, device=device
            )
            angles = data["val"]["angles"]
            rays = self.get_rays(angles, self.geo, device)
            self.rays = torch.cat(
                [
                    rays,
                    torch.ones_like(rays[..., :1]) * self.near,
                    torch.ones_like(rays[..., :1]) * self.far,
                ],
                dim=-1,
            )
            self.n_samples = data["numVal"]
            self.image = torch.tensor(data["image"], dtype=torch.float32, device=device)
            self.voxels = torch.tensor(
                self.get_voxels(self.geo), dtype=torch.float32, device=device
            )
            # lesion mask for lesion-specific metrics (kept on CPU as numpy)
            self.lesion_mask = (
                np.asarray(data["lesion_mask"])
                if data.get("lesion_mask") is not None else None
            )

    # ------------------------------------------------------------------ #
    #  Dynamic-acquisition API
    # ------------------------------------------------------------------ #
    def _rays_for_angle(self, angle):
        """Build the [H, W, 8] ray tensor (o, d, near, far) for a single angle."""
        rays = self.get_rays([angle], self.geo, self.device)  # [1, H, W, 6]
        rays = torch.cat(
            [
                rays,
                torch.ones_like(rays[..., :1]) * self.near,
                torch.ones_like(rays[..., :1]) * self.far,
            ],
            dim=-1,
        )
        return rays  # [1, H, W, 8]

    def _nearest_pool_index(self, angle_deg):
        """Find the candidate-pool index whose angle is closest to angle_deg."""
        target = np.deg2rad(angle_deg)
        # wrap-aware angular distance
        diff = np.abs(np.angle(np.exp(1j * (self.pool_angles - target))))
        return int(np.argmin(diff))

    def add_view(self, pool_idx):
        """
        Move candidate `pool_idx` from the pool into the active training set.
        Returns the (radian) angle that was added.
        """
        if pool_idx in self.active_inds:
            raise ValueError(f"pool index {pool_idx} is already active")

        angle = float(self.pool_angles[pool_idx])
        new_rays = self._rays_for_angle(angle)                 # [1, H, W, 8]
        new_projs = self.pool_projs[pool_idx:pool_idx + 1]     # [1, H, W]

        self.rays = torch.cat([self.rays, new_rays], dim=0)
        self.projs = torch.cat([self.projs, new_projs], dim=0)
        self.active_inds.append(pool_idx)
        self.n_samples = len(self.active_inds)
        return angle

    @property
    def active_angles(self):
        """Radian angles currently in the active set (in acquisition order)."""
        return self.pool_angles[self.active_inds]

    @property
    def candidate_inds(self):
        """Pool indices NOT yet acquired -- the search space for the oracle."""
        return [i for i in range(self.n_pool) if i not in self.active_inds]

    @property
    def candidate_angles(self):
        """Radian angles still available to acquire."""
        return self.pool_angles[self.candidate_inds]

    # ------------------------------------------------------------------ #
    #  Standard Dataset interface (unchanged behaviour, active set only)
    # ------------------------------------------------------------------ #
    def __len__(self):
        return self.n_samples

    def __getitem__(self, index):
        if self.type == "train":
            projs_valid = (self.projs[index] > 0).flatten()
            coords_valid = self.coords[projs_valid]
            select_inds = np.random.choice(
                coords_valid.shape[0], size=[self.n_rays], replace=False
            )
            select_coords = coords_valid[select_inds].long()
            rays = self.rays[index, select_coords[:, 0], select_coords[:, 1]]
            projs = self.projs[index, select_coords[:, 0], select_coords[:, 1]]
            out = {
                "projs": projs,
                "rays": rays,
            }
        elif self.type == "val":
            rays = self.rays[index]
            projs = self.projs[index]
            out = {
                "projs": projs,
                "rays": rays,
            }
        return out

    def get_voxels(self, geo: ConeGeometry):
        """
        Get the voxels.
        """
        n1, n2, n3 = geo.nVoxel
        s1, s2, s3 = geo.sVoxel / 2 - geo.dVoxel / 2

        offOrigin = geo.offOrigin

        xyz = np.meshgrid(
            np.linspace(-s1, s1, n1),
            np.linspace(-s2, s2, n2),
            np.linspace(-s3, s3, n3),
            indexing="ij",
        )
        voxel = np.asarray(xyz).transpose([1, 2, 3, 0])
        voxel = voxel + offOrigin[None, None, None, :]
        return voxel

    def get_rays(self, angles, geo: ConeGeometry, device):
        """
        Get rays given one angle and x-ray machine geometry.
        """

        W, H = geo.nDetector
        DSD = geo.DSD
        rays = []

        for angle in angles:
            pose = torch.Tensor(self.angle2pose(geo.DSO, angle)).to(device)
            rays_o, rays_d = None, None
            if geo.mode == "cone":
                i, j = torch.meshgrid(
                    torch.linspace(0, W - 1, W, device=device),
                    torch.linspace(0, H - 1, H, device=device),
                    indexing="ij",
                )  # pytorch"s meshgrid has indexing="ij"
                uu = (i.t() + 0.5 - W / 2) * geo.dDetector[0] + geo.offDetector[0]
                vv = (j.t() + 0.5 - H / 2) * geo.dDetector[1] + geo.offDetector[1]
                dirs = torch.stack([uu / DSD, vv / DSD, torch.ones_like(uu)], -1)
                rays_d = torch.sum(
                    torch.matmul(pose[:3, :3], dirs[..., None]).to(device), -1
                )  # pose[:3, :3] *
                rays_o = pose[:3, -1].expand(rays_d.shape)
            elif geo.mode == "parallel":
                i, j = torch.meshgrid(
                    torch.linspace(0, W - 1, W, device=device),
                    torch.linspace(0, H - 1, H, device=device),
                    indexing="ij",
                )  # pytorch"s meshgrid has indexing="ij"
                uu = (i.t() + 0.5 - W / 2) * geo.dDetector[0] + geo.offDetector[0]
                vv = (j.t() + 0.5 - H / 2) * geo.dDetector[1] + geo.offDetector[1]
                dirs = torch.stack(
                    [torch.zeros_like(uu), torch.zeros_like(uu), torch.ones_like(uu)],
                    -1,
                )
                rays_d = torch.sum(
                    torch.matmul(pose[:3, :3], dirs[..., None]).to(device), -1
                )  # pose[:3, :3] *
                rays_o = torch.sum(
                    torch.matmul(
                        pose[:3, :3],
                        torch.stack([uu, vv, torch.zeros_like(uu)], -1)[..., None],
                    ).to(device),
                    -1,
                ) + pose[:3, -1].expand(rays_d.shape)
            else:
                raise NotImplementedError("Unknown CT scanner type!")
            rays.append(torch.concat([rays_o, rays_d], dim=-1))

        return torch.stack(rays, dim=0)

    def angle2pose(self, DSO, angle):
        phi1 = -np.pi / 2
        R1 = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, np.cos(phi1), -np.sin(phi1)],
                [0.0, np.sin(phi1), np.cos(phi1)],
            ]
        )
        phi2 = np.pi / 2
        R2 = np.array(
            [
                [np.cos(phi2), -np.sin(phi2), 0.0],
                [np.sin(phi2), np.cos(phi2), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        R3 = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        rot = np.dot(np.dot(R3, R2), R1)
        trans = np.array([DSO * np.cos(angle), DSO * np.sin(angle), 0])
        T = np.eye(4)
        T[:-1, :-1] = rot
        T[:-1, -1] = trans
        return T

    def get_near_far(self, geo: ConeGeometry, tolerance=0.005):
        """
        Compute the near and far threshold.
        """
        dist1 = np.linalg.norm(
            [geo.offOrigin[0] - geo.sVoxel[0] / 2, geo.offOrigin[1] - geo.sVoxel[1] / 2]
        )
        dist2 = np.linalg.norm(
            [geo.offOrigin[0] - geo.sVoxel[0] / 2, geo.offOrigin[1] + geo.sVoxel[1] / 2]
        )
        dist3 = np.linalg.norm(
            [geo.offOrigin[0] + geo.sVoxel[0] / 2, geo.offOrigin[1] - geo.sVoxel[1] / 2]
        )
        dist4 = np.linalg.norm(
            [geo.offOrigin[0] + geo.sVoxel[0] / 2, geo.offOrigin[1] + geo.sVoxel[1] / 2]
        )
        dist_max = np.max([dist1, dist2, dist3, dist4])
        near = np.max([0, geo.DSO - dist_max - tolerance])
        far = np.min([geo.DSO * 2, geo.DSO + dist_max + tolerance])
        return near, far