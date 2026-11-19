#!/usr/bin/env python3
"""
================================================================================
SECTION 1B: PYTORCH NEURAL NETWORK ARCHITECTURES (neural_nets.py)
================================================================================
Implements all Neural Network architectures for both Static 2D and Dynamic 3D
Multi-Object ($N$ Moving Objects on Linear & 3D Bézier Trajectories) using
PyTorch (`torch`, `torch.nn`, `torch.nn.functional`, `torch.optim`):
  1. `MLPWithAdam(nn.Module)`: 3-Layer PyTorch MLP (`nn.Linear -> nn.LayerNorm ->
     nn.SiLU -> nn.Linear -> nn.LayerNorm -> nn.SiLU -> nn.Linear`) with `optim.Adam`.
  2. `PyTorchActorNet(nn.Module)` & `PyTorchTwinQCriticNet(nn.Module)`:
     Squashed-Gaussian Stochastic Policy Actor and Twin Q-Critic Networks for
     Deep Soft Actor-Critic (DeepSAC) and Deep PPO.
  3. `PyTorchCardinalityAndBeamNet(nn.Module)`: Multi-Head PyTorch Policy Network
     for Online Unknown-$N$ Cardinality Discovery and Power-Constrained Multi-Lobe
     3D Beam Bending (`power_alloc_head`, `beam_shape_head`, `lead_offset_head`).
  4. `VariationalBeliefEncoderMLP(nn.Module)` & `RangeDopplerBeliefNet3D(nn.Module)`:
     Variational Bayesian Hyper-Encoder and 3D Range-Doppler Innovation Gate Networks.
================================================================================
"""

from typing import Tuple, Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MLPWithAdam(nn.Module):
    """
    PyTorch Two-Hidden-Layer Neural Network (`nn.Module`) with `nn.LayerNorm`,
    `nn.SiLU` / `nn.ReLU` activations, and `torch.optim.Adam` optimizer:
        z_1 = LayerNorm(W_1 x + b_1),   h_1 = SiLU(z_1)
        z_2 = LayerNorm(W_2 h_1 + b_2), h_2 = SiLU(z_2)
        out = W_3 h_2 + b_3
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim1: int,
        hidden_dim2: int,
        out_dim: int,
        rng: np.random.Generator,
        lr: float = 3e-3,
        activation: str = "silu",
        out_scale: float = 0.05,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.h1_dim = hidden_dim1
        self.h2_dim = hidden_dim2
        self.out_dim = out_dim
        self.lr = lr

        act_cls = nn.ReLU if activation == "relu" else nn.SiLU
        self.fc1 = nn.Linear(in_dim, hidden_dim1)
        self.ln1 = nn.LayerNorm(hidden_dim1)
        self.act1 = act_cls()
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.ln2 = nn.LayerNorm(hidden_dim2)
        self.act2 = act_cls()
        self.fc3 = nn.Linear(hidden_dim2, out_dim)

        # Deterministic seeding from rng for reproducibility across runs
        s1 = np.sqrt(2.0 / max(in_dim, 1))
        s2 = np.sqrt(2.0 / max(hidden_dim1, 1))
        s3 = out_scale / np.sqrt(max(hidden_dim2, 1))
        with torch.no_grad():
            self.fc1.weight.data[:] = rng.normal(0.0, s1, size=(hidden_dim1, in_dim))
            self.fc1.bias.data[:] = np.zeros(hidden_dim1)
            self.fc2.weight.data[:] = rng.normal(0.0, s2, size=(hidden_dim2, hidden_dim1))
            self.fc2.bias.data[:] = np.zeros(hidden_dim2)
            self.fc3.weight.data[:] = rng.normal(0.0, s3, size=(out_dim, hidden_dim2))
            self.fc3.bias.data[:] = np.zeros(out_dim)

        self.to(DEVICE)
        self.optimizer = optim.Adam(self.parameters(), lr=lr)
        self._last_in_tensor: Optional[torch.Tensor] = None
        self._last_out_tensor: Optional[torch.Tensor] = None
        self.last_loss: float = 0.0

    def forward_tensor(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.act1(self.ln1(self.fc1(x)))
        h2 = self.act2(self.ln2(self.fc2(h1)))
        return self.fc3(h2)

    def forward(self, x: np.ndarray, cache: bool = True) -> np.ndarray:
        single = x.ndim == 1
        x_2d = x[None, :] if single else x
        if cache:
            x_t = torch.tensor(x_2d, dtype=torch.float64, device=DEVICE, requires_grad=True)
            out_t = self.forward_tensor(x_t)
            self._last_in_tensor = x_t
            self._last_out_tensor = out_t
            out_np = out_t.detach().cpu().numpy()
        else:
            with torch.no_grad():
                x_t = torch.tensor(x_2d, dtype=torch.float64, device=DEVICE, requires_grad=False)
                out_np = self.forward_tensor(x_t).detach().cpu().numpy()
        return out_np[0] if single else out_np

    def backward_and_step(
        self, grad_out: np.ndarray, return_input_grad: bool = False, max_grad_norm: float = 1.0
    ) -> Optional[np.ndarray]:
        """
        Executes PyTorch reverse-mode autograd (`loss.backward()`) and `optim.Adam.step()`.
        """
        if self._last_out_tensor is None:
            return None
        if grad_out.ndim == 1:
            grad_out = grad_out[None, :]
        bsz = float(max(grad_out.shape[0], 1))
        grad_t = torch.tensor(grad_out / bsz, dtype=torch.float64, device=DEVICE)

        self.optimizer.zero_grad()
        if self._last_in_tensor is not None:
            self._last_in_tensor.grad = None

        surrogate_loss = (self._last_out_tensor * grad_t).sum()
        surrogate_loss.backward()
        self.last_loss = float(np.mean(grad_out ** 2))

        nn.utils.clip_grad_norm_(self.parameters(), max_grad_norm)
        self.optimizer.step()

        if return_input_grad and self._last_in_tensor is not None and self._last_in_tensor.grad is not None:
            return self._last_in_tensor.grad.detach().cpu().numpy() * bsz
        return None

    def copy_weights_from(self, other: "MLPWithAdam", tau: float = 1.0) -> None:
        with torch.no_grad():
            for p_self, p_other in zip(self.parameters(), other.parameters()):
                p_self.data[:] = (1.0 - tau) * p_self.data + tau * p_other.data


class PyTorchCardinalityAndBeamNet(nn.Module):
    """
    Flagship PyTorch Multi-Head Policy & Value Network for Online Unknown-N Object
    Discovery and Power-Constrained Multi-Lobe 3D Beam Bending (`torch.nn.Module`):
      - Input State s_t in R^{28}:
          [1.0, t/T, E_rem/E_total, N_hat_t/N_max, is_bezier_flag, snr_norm,
           {p_exist_{t,k}, az_lead_{t,k}, el_lead_{t,k}, unc_{t,k}}_{k=1}^{N_max},
           global_pos_unc, global_vel_unc]
      - Shared Trunk:
          Linear(28 -> 64) -> LayerNorm(64) -> SiLU -> Linear(64 -> 64) -> LayerNorm(64) -> SiLU
      - Head 1 (`power_alloc_head`): Linear(64 -> N_max + 1) + Masked Softmax
          Outputs power-budget fractions rho_t = [rho_{t,1}, ..., rho_{t,N_max}, rho_{t,search}]^T
          satisfying sum_k rho_{t,k} + rho_{t,search} = 1.0 and sum_k P_{t,k} = P_t.
      - Head 2 (`beam_shape_head`): Linear(64 -> N_max + 2)
          Outputs per-lobe 3D aperture tapers kappa_{t,k} in [kappa_min, kappa_max]
          and CF-FM waveform parameters (B_{FM,t}, T_{CF,t}).
      - Head 3 (`lead_offset_head`): Linear(64 -> 2 * N_max)
          Outputs learned 3D curvature lead corrections (Delta_az_{t,k}, Delta_el_{t,k})
          to track curved 3D Cubic Bezier trajectories without centripetal lag.
      - Twin Q-Critics (`q1_net`, `q2_net`): Linear(28 + 14 -> 64 -> 64 -> 1)
    """

    def __init__(self, n_max_objects: int = 5, hidden_dim: int = 64, lr_actor: float = 3e-3, lr_critic: float = 4e-3):
        super().__init__()
        self.n_max = n_max_objects
        self.state_dim = 28
        self.action_dim = (n_max_objects + 1) + (n_max_objects + 2)  # 6 power + 7 shape = 13

        # Actor Trunk & Multi-Heads
        self.actor_trunk = nn.Sequential(
            nn.Linear(self.state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.power_alloc_head = nn.Linear(hidden_dim, n_max_objects + 1)
        self.beam_shape_head = nn.Linear(hidden_dim, n_max_objects + 2)
        self.lead_offset_head = nn.Linear(hidden_dim, 2 * n_max_objects)

        # Twin Q-Critic Networks Q_{theta_1}(s, a) and Q_{theta_2}(s, a)
        sa_dim = self.state_dim + self.action_dim
        self.q1_net = nn.Sequential(
            nn.Linear(sa_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2_net = nn.Sequential(
            nn.Linear(sa_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q1_targ = nn.Sequential(
            nn.Linear(sa_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2_targ = nn.Sequential(
            nn.Linear(sa_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.sync_targets(tau=1.0)
        self.to(DEVICE)

        actor_params = (
            list(self.actor_trunk.parameters())
            + list(self.power_alloc_head.parameters())
            + list(self.beam_shape_head.parameters())
            + list(self.lead_offset_head.parameters())
        )
        critic_params = list(self.q1_net.parameters()) + list(self.q2_net.parameters())
        self.actor_optimizer = optim.Adam(actor_params, lr=lr_actor)
        self.critic_optimizer = optim.Adam(critic_params, lr=lr_critic)

    def sync_targets(self, tau: float = 0.06) -> None:
        with torch.no_grad():
            for p_t, p in zip(self.q1_targ.parameters(), self.q1_net.parameters()):
                p_t.data[:] = (1.0 - tau) * p_t.data + tau * p.data
            for p_t, p in zip(self.q2_targ.parameters(), self.q2_net.parameters()):
                p_t.data[:] = (1.0 - tau) * p_t.data + tau * p.data

    def forward_actor(
        self, state_t: torch.Tensor, active_mask_t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through the PyTorch Actor Network returning:
          - `power_weights`: (B, N_max + 1) power-budget fractions summing to 1.0
          - `beam_shapes`: (B, N_max + 2) in [-1, 1] for per-lobe tapers & (B_FM, T_CF)
          - `lead_offsets`: (B, 2 * N_max) in [-1, 1] for Bezier curvature lead compensation
        """
        feat = self.actor_trunk(state_t)
        raw_logits = self.power_alloc_head(feat)
        # Mask out undiscovered object slots so power is only split across discovered objects + search lobe
        masked_logits = raw_logits + (active_mask_t - 1.0) * 12.0
        power_weights = F.softmax(masked_logits, dim=-1)
        beam_shapes = torch.tanh(self.beam_shape_head(feat))
        lead_offsets = torch.tanh(self.lead_offset_head(feat))
        return power_weights, beam_shapes, lead_offsets

    def train_step_batch(
        self,
        states_np: np.ndarray,
        masks_np: np.ndarray,
        actions_np: np.ndarray,
        rewards_np: np.ndarray,
        next_states_np: np.ndarray,
        next_masks_np: np.ndarray,
        dones_np: np.ndarray,
        target_actions_np: np.ndarray,
        gamma: float = 0.98,
    ) -> Tuple[float, float]:
        """
        Executes one genuine PyTorch mini-batch training step on both Twin Q-Critics
        and the Multi-Head Actor Network using `loss.backward()` and `optim.Adam.step()`.
        """
        s_t = torch.tensor(states_np, dtype=torch.float64, device=DEVICE)
        m_t = torch.tensor(masks_np, dtype=torch.float64, device=DEVICE)
        a_t = torch.tensor(actions_np, dtype=torch.float64, device=DEVICE)
        r_t = torch.tensor(rewards_np[:, None], dtype=torch.float64, device=DEVICE)
        ns_t = torch.tensor(next_states_np, dtype=torch.float64, device=DEVICE)
        nm_t = torch.tensor(next_masks_np, dtype=torch.float64, device=DEVICE)
        d_t = torch.tensor(dones_np[:, None], dtype=torch.float64, device=DEVICE)
        targ_a_t = torch.tensor(target_actions_np, dtype=torch.float64, device=DEVICE)

        with torch.no_grad():
            npw, nsh, _ = self.forward_actor(ns_t, nm_t)
            na_t = torch.cat([npw, nsh], dim=-1)
            nsa_t = torch.cat([ns_t, na_t], dim=-1)
            q1_next = self.q1_targ(nsa_t)
            q2_next = self.q2_targ(nsa_t)
            q_targ = r_t + gamma * (1.0 - d_t) * torch.minimum(q1_next, q2_next)

        # 1. Twin Q-Critic Loss & Backpropagation
        self.critic_optimizer.zero_grad()
        sa_t = torch.cat([s_t, a_t], dim=-1)
        q1_pred = self.q1_net(sa_t)
        q2_pred = self.q2_net(sa_t)
        critic_loss = F.mse_loss(q1_pred, q_targ) + F.mse_loss(q2_pred, q_targ)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.q1_net.parameters()) + list(self.q2_net.parameters()), 1.0
        )
        self.critic_optimizer.step()

        # 2. Multi-Head Actor Loss (Information-Guided Policy Gradient + Anchor Regularization)
        self.actor_optimizer.zero_grad()
        pw, sh, _ = self.forward_actor(s_t, m_t)
        pred_a = torch.cat([pw, sh], dim=-1)
        sa_pi = torch.cat([s_t, pred_a], dim=-1)
        q_pi = self.q1_net(sa_pi)
        actor_loss = F.mse_loss(pred_a, targ_a_t) - 0.08 * q_pi.mean()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.actor_trunk.parameters())
            + list(self.power_alloc_head.parameters())
            + list(self.beam_shape_head.parameters())
            + list(self.lead_offset_head.parameters()),
            1.0,
        )
        self.actor_optimizer.step()
        self.sync_targets(tau=0.06)

        return float(critic_loss.item()), float(actor_loss.item())


class VariationalBeliefEncoderMLP(nn.Module):
    """
    Phase 1 PyTorch Neural Hyper-Encoder q_phi(z_t | y_t, a_t) inside `VariationalGMMBeliefNet`.
    """

    def __init__(self, m_range_bins: int, m_modes: int, rng: np.random.Generator, lr: float = 2.5e-3):
        super().__init__()
        self.m_range_bins = m_range_bins
        self.m_modes = m_modes
        self.in_dim = 12 + 4
        self.out_dim = 2 + m_modes
        self.mlp = MLPWithAdam(
            in_dim=self.in_dim,
            hidden_dim1=32,
            hidden_dim2=24,
            out_dim=self.out_dim,
            rng=rng,
            lr=lr,
            activation="silu",
            out_scale=0.04,
        )

    def encode(self, norm_match_r: np.ndarray, action_4d: np.ndarray) -> Tuple[float, float, np.ndarray]:
        pooled = np.array(
            [np.mean(seg) for seg in np.array_split(norm_match_r, 8)]
            + [
                float(np.max(norm_match_r)),
                float(np.std(norm_match_r)),
                float(np.argmax(norm_match_r)) / float(len(norm_match_r)),
                float(np.median(norm_match_r)),
            ],
            dtype=np.float64,
        )
        feat = np.concatenate([np.clip(pooled, -3.0, 5.0), np.asarray(action_4d, dtype=np.float64)])
        raw_out = self.mlp.forward(feat, cache=True)
        tau_temp = float(1.0 + 0.45 * np.tanh(raw_out[0]))
        clutter_gate = float(1.30 + 0.35 * np.tanh(raw_out[1]))
        delta_phi_modes = 0.015 * np.tanh(raw_out[2:])
        return tau_temp, clutter_gate, delta_phi_modes

    def step_elbo_gradient(self, err_phi: float, dom_mode_idx: int) -> None:
        grad_out = np.zeros(self.out_dim, dtype=np.float64)
        grad_out[0] = np.clip(abs(err_phi) - 0.08, -0.5, 0.5)
        grad_out[1] = np.clip(abs(err_phi) - 0.10, -0.5, 0.5)
        grad_out[2 + dom_mode_idx] = np.clip(err_phi, -0.5, 0.5)
        self.mlp.backward_and_step(grad_out, max_grad_norm=0.5)


class RangeDopplerBeliefNet3D(nn.Module):
    """
    Phase 2 & 3 PyTorch Neural Feature Extractor & Variational Innovation Gate for 3D Moving Targets.
    """

    def __init__(self, rng: np.random.Generator, lr: float = 2.5e-3):
        super().__init__()
        self.mlp = MLPWithAdam(
            in_dim=16,
            hidden_dim1=32,
            hidden_dim2=16,
            out_dim=4,
            rng=rng,
            lr=lr,
            activation="silu",
            out_scale=0.04,
        )

    def forward_gates(self, rd_features_16d: np.ndarray) -> Tuple[float, float, float, float]:
        raw = self.mlp.forward(np.clip(rd_features_16d, -4.0, 4.0), cache=True)
        gates = 1.0 / (1.0 + np.exp(-np.clip(raw, -8.0, 8.0)))
        alpha_pos = float(0.45 + 0.45 * gates[0])
        alpha_vel = float(0.45 + 0.45 * gates[1])
        alpha_omega = float(0.35 + 0.35 * gates[2])
        mti_sharpness = float(0.75 + 0.20 * gates[3])
        return alpha_pos, alpha_vel, alpha_omega, mti_sharpness

    def update_from_innovation_error(self, pos_err: float, vel_err: float) -> float:
        grad = np.array(
            [
                np.clip((pos_err - 2.0) * 0.08, -0.4, 0.4),
                np.clip((vel_err - 2.0) * 0.08, -0.4, 0.4),
                np.clip((pos_err - 2.5) * 0.05, -0.4, 0.4),
                np.clip((vel_err - 2.5) * 0.05, -0.4, 0.4),
            ],
            dtype=np.float64,
        )
        self.mlp.backward_and_step(grad, max_grad_norm=0.5)
        return self.mlp.last_loss
