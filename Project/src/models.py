"""PyTorch neural network building blocks for TD3PG and cardinality/state refinement."""

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPNetwork(nn.Module):
    """2-hidden-layer MLP with LayerNorm, SiLU activations, and orthogonal initialization."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Tuple[int, ...],
        out_dim: int,
        out_scale: float = 1.0,
    ):
        super().__init__()
        layers: List[nn.Module] = []
        d_prev = in_dim
        for h in hidden_dims:
            lin = nn.Linear(d_prev, h)
            nn.init.orthogonal_(lin.weight, gain=np.sqrt(2.0))
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            layers.append(nn.LayerNorm(h))
            layers.append(nn.SiLU())
            d_prev = h

        out_lin = nn.Linear(d_prev, out_dim)
        nn.init.orthogonal_(out_lin.weight, gain=out_scale)
        nn.init.zeros_(out_lin.bias)
        layers.append(out_lin)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @torch.no_grad()
    def soft_update_from(self, source: "MLPNetwork", tau: float) -> None:
        for tp, sp in zip(self.parameters(), source.parameters()):
            tp.data.mul_(1.0 - tau).add_(tau * sp.data)


class SetObjectEncoder(nn.Module):
    """
    Permutation-invariant DeepSets encoder over N_max track slots:
      - Shared per-slot MLP: (B, N_max, slot_dim) -> (B, N_max, emb_dim)
      - Masked mean + masked max pooling -> (B, 2 * emb_dim)
    Provides count-aware, slot-order-invariant scene context.
    """

    def __init__(self, slot_dim: int, emb_dim: int, n_slots: int):
        super().__init__()
        self.slot_dim = slot_dim
        self.emb_dim = emb_dim
        self.n_slots = n_slots
        self.net = nn.Sequential(
            nn.Linear(slot_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
        )

    def forward(self, slots: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bsz, n_slots, dim = slots.shape
        h = self.net(slots.reshape(bsz * n_slots, dim)).reshape(bsz, n_slots, self.emb_dim)
        h_masked = h * mask
        denom = mask.sum(dim=1).clamp(min=1.0)
        mean_pool = h_masked.sum(dim=1) / denom

        has_any = (mask.sum(dim=1) > 0.5).float()
        h_for_max = h.masked_fill(mask < 0.5, -1e4)
        max_pool = h_for_max.max(dim=1).values * has_any
        return torch.cat([mean_pool, max_pool], dim=-1)

    @torch.no_grad()
    def soft_update_from(self, source: "SetObjectEncoder", tau: float) -> None:
        for tp, sp in zip(self.parameters(), source.parameters()):
            tp.data.mul_(1.0 - tau).add_(tau * sp.data)


class TrackerRefinerNet(nn.Module):
    """
    Neural Cardinality & State-Refinement Head:
      - Predicts per-slot existence probability p_exist_k in (0, 1)
      - Predicts residual 3D position & velocity correction (dp_k, dv_k) to compensate
        for curved Bezier acceleration lag in the constant-velocity Kalman Filter.
    """

    def __init__(self, in_dim: int, hidden: int, device: torch.device):
        super().__init__()
        self.device = device
        self.net = MLPNetwork(in_dim, (hidden, hidden), 7, out_scale=0.10).to(device)
        self.opt = torch.optim.Adam(self.parameters(), lr=8.0e-4)
        self.tau_exist = 0.50
        self._calib_probs: List[np.ndarray] = []
        self._calib_targs: List[np.ndarray] = []

    def estimate_count(self, p_exist: np.ndarray, slot_mask: np.ndarray) -> int:
        return int(np.sum((slot_mask > 0.5) & (p_exist >= self.tau_exist)))

    def _calibrate_threshold(self) -> None:
        if len(self._calib_probs) < 20:
            return
        probs = np.stack(self._calib_probs[-120:], axis=0)
        targs = np.stack(self._calib_targs[-120:], axis=0)
        true_counts = targs.sum(axis=1)
        best_tau, best_mae = self.tau_exist, 1e9
        for tau in np.linspace(0.28, 0.55, 15):
            pred_counts = (probs >= tau).sum(axis=1)
            mae = float(np.mean(np.abs(pred_counts - true_counts)))
            if mae < best_mae:
                best_mae = mae
                best_tau = float(tau)
        self.tau_exist = 0.7 * self.tau_exist + 0.3 * best_tau

    def forward(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.net(feat)
        logit_exist = raw[:, 0]
        p_exist = torch.sigmoid(logit_exist)
        dp_corr = 2.5 * torch.tanh(raw[:, 1:4])
        dv_corr = 2.0 * torch.tanh(raw[:, 4:7])
        return logit_exist, p_exist, dp_corr, dv_corr

    @torch.no_grad()
    def predict_slots(self, feat_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        f_t = torch.as_tensor(feat_np, dtype=torch.float32, device=self.device)
        _, p_exist, dp_corr, dv_corr = self.forward(f_t)
        return (
            p_exist.cpu().numpy().astype(np.float64),
            dp_corr.cpu().numpy().astype(np.float64),
            dv_corr.cpu().numpy().astype(np.float64),
        )

    def train_batch(
        self,
        feat_np: np.ndarray,
        active_mask_np: np.ndarray,
        targ_exist_np: np.ndarray,
        targ_dp_np: np.ndarray,
        targ_dv_np: np.ndarray,
    ) -> float:
        idx = np.where(active_mask_np > 0.5)[0]
        if len(idx) < 4:
            return 0.0
        f_t = torch.as_tensor(feat_np[idx], dtype=torch.float32, device=self.device)
        te = torch.as_tensor(targ_exist_np[idx], dtype=torch.float32, device=self.device)
        tdp = torch.as_tensor(targ_dp_np[idx], dtype=torch.float32, device=self.device)
        tdv = torch.as_tensor(targ_dv_np[idx], dtype=torch.float32, device=self.device)

        logit_exist, _, dp_corr, dv_corr = self.forward(f_t)
        bce = F.binary_cross_entropy_with_logits(logit_exist, te)
        mask_e = te.unsqueeze(-1)
        loss_p = F.smooth_l1_loss(dp_corr * mask_e, tdp * mask_e, beta=1.0)
        loss_v = F.smooth_l1_loss(dv_corr * mask_e, tdv * mask_e, beta=1.0)
        loss = bce + loss_p + loss_v

        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.opt.step()

        with torch.no_grad():
            f_all = torch.as_tensor(feat_np, dtype=torch.float32, device=self.device)
            _, p_all_t, _, _ = self.forward(f_all)
            p_all = p_all_t.cpu().numpy().astype(np.float64) * active_mask_np
        self._calib_probs.append(p_all)
        self._calib_targs.append(targ_exist_np)
        if len(self._calib_probs) > 200:
            self._calib_probs.pop(0)
            self._calib_targs.pop(0)
        self._calibrate_threshold()
        return float(loss.item())
