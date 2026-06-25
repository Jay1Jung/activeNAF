import os
import os.path as osp
import json
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm, trange
from shutil import copyfile
import numpy as np

from .dataset import TIGREDataset as Dataset
from .network import get_network
from .encoder import get_encoder
from . import acquisition


class Trainer:
    def __init__(self, cfg, device="cuda"):

        # Args
        self.global_step = 0
        self.conf = cfg
        self.device = device
        self.n_fine = cfg["render"]["n_fine"]
        self.epochs = cfg["train"]["epoch"]
        self.i_eval = cfg["log"]["i_eval"]
        self.i_save = cfg["log"]["i_save"]
        self.netchunk = cfg["render"]["netchunk"]
        self.n_rays = cfg["train"]["n_rays"]

        # net_type is popped during model build; cache it so we can rebuild
        # the model from scratch between acquisition rounds.
        self.net_type = cfg["network"].get("net_type")

        # Log directory
        self.expdir = osp.join(cfg["exp"]["expdir"], cfg["exp"]["expname"])
        self.ckptdir = osp.join(self.expdir, "ckpt.tar")
        self.ckptdir_backup = osp.join(self.expdir, "ckpt_backup.tar")
        self.evaldir = osp.join(self.expdir, "eval")
        os.makedirs(self.evaldir, exist_ok=True)

        # ----- Dataset (dynamic train set) -----
        bootstrap_angles = cfg.get("acquisition", {}).get("bootstrap_angles", [0, 90])
        self.train_dset = Dataset(
            cfg["exp"]["datadir"], cfg["train"]["n_rays"], "train", device,
            bootstrap_angles=bootstrap_angles,
        )
        self.eval_dset = (
            Dataset(cfg["exp"]["datadir"], cfg["train"]["n_rays"], "val", device)
            if self.i_eval > 0 else None
        )
        self.voxels = self.eval_dset.voxels if self.i_eval > 0 else None
        self.refresh_dataloader()

        # ----- Model / optimizer -----
        self._build_model()

        # Load checkpoints (single-run / resume path; not used in acquisition mode)
        self.epoch_start = 0
        if cfg["train"]["resume"] and osp.exists(self.ckptdir):
            print(f"Load checkpoints from {self.ckptdir}.")
            ckpt = torch.load(self.ckptdir)
            self.epoch_start = ckpt["epoch"] + 1
            self.optimizer.load_state_dict(ckpt["optimizer"])
            self.global_step = self.epoch_start * len(self.train_dloader)
            self.net.load_state_dict(ckpt["network"])
            if self.n_fine > 0:
                self.net_fine.load_state_dict(ckpt["network_fine"])

        # Summary writer
        self.writer = SummaryWriter(self.expdir)
        self.writer.add_text("parameters", self.args2string(cfg), global_step=0)

    # ------------------------------------------------------------------ #
    #  Model / data (re)build -- needed for from-scratch retrain per round
    # ------------------------------------------------------------------ #
    def _build_model(self):
        """Build (or rebuild) network, fine network, optimizer, scheduler."""
        cfg = self.conf
        net_kwargs = {k: v for k, v in cfg["network"].items() if k != "net_type"}

        network = get_network(self.net_type)
        encoder = get_encoder(**cfg["encoder"])      # shared by net and net_fine (matches original NAF)
        self.net = network(encoder, **net_kwargs).to(self.device)
        grad_vars = list(self.net.parameters())

        self.net_fine = None
        if self.n_fine > 0:
            self.net_fine = network(encoder, **net_kwargs).to(self.device)
            grad_vars += list(self.net_fine.parameters())

        self.optimizer = torch.optim.Adam(
            params=grad_vars, lr=cfg["train"]["lrate"], betas=(0.9, 0.999)
        )
        self.lr_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer=self.optimizer,
            step_size=cfg["train"]["lrate_step"],
            gamma=cfg["train"]["lrate_gamma"],
        )
        self.global_step = 0
        self.epoch_start = 0

    def reset_model(self):
        """Reinitialize model+optimizer from scratch (between acquisition rounds)."""
        self._build_model()

    def soft_reset(self):
        """
        Warm-start reset: KEEP the network weights (self.net / self.net_fine are
        NOT rebuilt), but make a fresh optimizer (Adam momentum cleared) and a
        fresh lr scheduler so the learning rate restarts at `lrate` every round
        instead of decaying toward zero across rounds.

        This is the "accumulate the model, reset the lr" behaviour: the learned
        representation carries over, while the optimizer starts clean on the new
        (enlarged) view set.
        """
        cfg = self.conf
        grad_vars = list(self.net.parameters())
        if self.net_fine is not None:
            grad_vars += list(self.net_fine.parameters())

        self.optimizer = torch.optim.Adam(
            params=grad_vars, lr=cfg["train"]["lrate"], betas=(0.9, 0.999)
        )
        self.lr_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer=self.optimizer,
            step_size=cfg["train"]["lrate_step"],
            gamma=cfg["train"]["lrate_gamma"],
        )
        self.global_step = 0
        self.epoch_start = 0

    def refresh_dataloader(self):
        """Rebuild the train DataLoader to reflect the current active view set."""
        self.train_dloader = torch.utils.data.DataLoader(
            self.train_dset, batch_size=self.conf["train"]["n_batch"]
        )

    # ------------------------------------------------------------------ #
    #  Inner training loop (one NAF fit on the current active set)
    # ------------------------------------------------------------------ #
    def train_inner(self, epochs, tag=""):
        """
        Train the current model on the current active view set for `epochs`
        epochs. Returns the last eval-loss dict (or None).
        """
        def fmt_loss_str(losses):
            return "".join(", " + k + ": " + f"{losses[k].item():.3g}" for k in losses)

        iter_per_epoch = len(self.train_dloader)
        pbar = tqdm(total=iter_per_epoch * epochs, leave=True)
        last_eval = None

        for idx_epoch in range(self.epoch_start, epochs + 1):
            # Evaluate
            if (idx_epoch % self.i_eval == 0 or idx_epoch == epochs) and self.i_eval > 0:
                self.net.eval()
                with torch.no_grad():
                    last_eval = self.eval_step(self.global_step, idx_epoch)
                self.net.train()
                tqdm.write(
                    f"[EVAL{tag}] epoch: {idx_epoch}/{epochs}"
                    f"{fmt_loss_str(last_eval)}"
                )

            # Train
            for data in self.train_dloader:
                self.global_step += 1
                self.net.train()
                loss_train = self.train_step(data, self.global_step, idx_epoch)
                pbar.set_description(
                    f"{tag} epoch={idx_epoch}/{epochs}, loss={loss_train:.3g}, "
                    f"lr={self.optimizer.param_groups[0]['lr']:.3g}"
                )
                pbar.update(1)

            self.writer.add_scalar(
                "train/lr", self.optimizer.param_groups[0]["lr"], self.global_step
            )
            self.lr_scheduler.step()

        pbar.close()
        return last_eval

    def start(self):
        """Single-run training (original NAF behaviour) -- kept for baselines."""
        self.train_inner(self.epochs)
        tqdm.write(f"Training complete! See logs in {self.expdir}")

    # ------------------------------------------------------------------ #
    #  Outer adaptive-acquisition loop
    # ------------------------------------------------------------------ #
    def run_acquisition(self):
        """
        Adaptive acquisition:
          repeat n_rounds times:
            (re)train NAF on current active set -> score candidates -> add 1 view
          then do a final fit on the full active set.

        Eval metrics (SSIM/PSNR) are logged each round so we can plot
        performance vs. number-of-views against random/uniform baselines.
        """
        acq = self.conf["acquisition"]
        n_rounds = int(acq["n_rounds"])
        reset_each = bool(acq.get("reset_each_round", True))

        history = []  # (n_views, eval_loss, added_angle_deg)

        for r in range(n_rounds):
            # 1. fit on current active set
            #    r == 0 : use the fresh model built in __init__ as-is
            #    r >= 1 : from-scratch -> rebuild weights;
            #             warm-start   -> keep weights, reset optimizer + lr
            if r > 0:
                if reset_each:
                    self.reset_model()
                else:
                    self.soft_reset()
            self.refresh_dataloader()
            eval_loss = self.train_inner(self.epochs, tag=f"[R{r}|{self.train_dset.n_samples}v]")

            # 2. score candidates and pick the next view
            best_idx, info = acquisition.select_next_view(
                self.net, self.net_fine, self.train_dset,
                self.conf["render"], acq, self.device,
            )

            n_before = self.train_dset.n_samples
            added_angle = self.train_dset.add_view(best_idx)

            # --- diagnostic: candidate angle vs. score, sorted by angle ---
            if acq.get("verbose_scores", False):
                cand_inds = info["cand_inds"]
                cand_angles = np.rad2deg(self.train_dset.pool_angles[cand_inds])
                scores = info["scores"]
                order = np.argsort(cand_angles)
                tqdm.write(f"  [diag] round {r}: tau={info['tau']:.4e}  "
                           f"score range [{scores.min():.4e}, {scores.max():.4e}]")
                tqdm.write("  [diag] angle(deg) :   score")
                for i in order:
                    mark = "  <== PICKED" if cand_inds[i] == best_idx else ""
                    tqdm.write(f"  [diag] {cand_angles[i]:8.2f} : {scores[i]:.4e}{mark}")

            tqdm.write(
                f"[ACQ round {r}] n_views {n_before} -> {self.train_dset.n_samples}, "
                f"added {np.rad2deg(added_angle):.2f} deg, "
                f"score={info['best_score']:.4e}, tau={info['tau']:.4e}"
            )
            self.writer.add_scalar("acq/added_angle_deg", info["best_angle_deg"], r)
            self.writer.add_scalar("acq/best_score", info["best_score"], r)
            self.writer.add_scalar("acq/tau", info["tau"], r)
            if eval_loss is not None:
                for k, v in eval_loss.items():
                    self.writer.add_scalar(f"acq_curve/{k}", v.item(), n_before)

            history.append((n_before, eval_loss, info["best_angle_deg"]))

        # 3. final fit on the full active set
        if reset_each:
            self.reset_model()
        else:
            self.soft_reset()
        self.refresh_dataloader()
        final_eval = self.train_inner(self.epochs, tag=f"[FINAL|{self.train_dset.n_samples}v]")
        if final_eval is not None:
            for k, v in final_eval.items():
                self.writer.add_scalar(f"acq_curve/{k}", v.item(), self.train_dset.n_samples)

        tqdm.write(
            f"Acquisition complete. Final active angles (deg): "
            f"{np.round(np.rad2deg(self.train_dset.active_angles), 2).tolist()}"
        )
        return history

    # ------------------------------------------------------------------ #
    def args2string(self, hp):
        json_hp = json.dumps(hp, indent=2)
        return "".join("\t" + line for line in json_hp.splitlines(True))

    def train_step(self, data, global_step, idx_epoch):
        self.optimizer.zero_grad()
        loss = self.compute_loss(data, global_step, idx_epoch)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def compute_loss(self, data, global_step, idx_epoch):
        raise NotImplementedError()

    def eval_step(self, global_step, idx_epoch):
        raise NotImplementedError()