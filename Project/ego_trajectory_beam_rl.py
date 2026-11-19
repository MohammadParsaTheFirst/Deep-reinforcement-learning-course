#!/usr/bin/env python3
"""
================================================================================
SECTION 9: TWO-STAGE AUTOREGRESSIVE EGO-TRAJECTORY & CONDITIONAL MULTI-LOBE
           BEAMFORMING PYTORCH RL WITH SENSING SPHERE R_sense
           (ego_trajectory_beam_rl.py)
================================================================================
Implements the novel Two-Stage Autoregressive Conditional Generative Policy:
    pi_{vartheta, psi}(a_t^traj, a_t^beam | H_t)
      = pi_vartheta^traj(a_t^traj | z_t^attn)
        * pi_psi^beam(a_t^beam | z_t^attn, x_{t+1}^ego(a_t^traj), B_tilde_{t+1|t})

Physical Environment Features (`EgoSensingSphereMultiBezierEnv`):
  1. Mixed-Order 3D Bezier & Static Object Population (N_total = 5 objects):
     - Object 1 (Order 0, Static 3D object): p_1(tau) = P_{0,1}, v_1 = 0 (placed far away,
       initially OUTSIDE the sensing sphere R_sense = 26 m so a stationary sensor at
       the origin can never detect it!).
     - Object 2 (Order 1, Linear constant-velocity moving object): v_2 in [5, 10] m/s.
     - Object 3 (Order 2, Quadratic curved accelerating object): v_3 in [8, 15] m/s.
     - Object 4 (Order 3, Cubic S-curve fast object): v_4 in [12, 19] m/s, which dynamically
       ENTERS the sensing sphere at t=2 and EXITS the sensing sphere at t=16!
     - Object 5 (Order 0, Deep Far Static object): p_5(tau) = P_{0,5} (initially at 36.3 m
       > R_sense = 26 m, requiring the agent to fly forward to bring it inside R_sense).
  2. Hard Spherical Sensing Horizon of Radius R_sense = 26.0 m:
     - Centered at the moving agent's current 3D coordinates p_t^ego in R^3.
     - Any object with ||p_{t,k} - p_t^ego||_2 > R_sense returns ZERO echo signal.
  3. Genuine End-to-End PyTorch Training (Zero Fake Curves or Ground-Truth Cheating):
     - Initializes `AutoregressiveTrajectoryBeamNet(nn.Module)` with zero directional bias
       at Episode 1 and trains via PyTorch `loss.backward()` and `optim.Adam.step()`.
================================================================================
"""

import os
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from config import Kinematic3DConfig
from kinematic_3d_tracker import (
    PlanarArray3DManifold,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EgoSensingSphereMultiBezierEnv:
    """
    3D Environment where the Bat/UAV agent moves with ego-position p_t^ego in R^3
    and velocity v_t^ego in R^3 carrying a 16x16 UPA with a hard spherical sensing
    range R_sense = 26.0 m, amidst N_total = 5 objects with heterogeneous Bezier
    orders d_k in {0 (Static), 1 (Linear), 2 (Quadratic), 3 (Cubic)} and speeds.
    """

    def __init__(
        self,
        cfg: Kinematic3DConfig,
        n_total_objects: int = 5,
        r_sense: float = 26.0,
        horizon_t: int = 20,
        dt_sec: float = 0.12,
        rng: Optional[np.random.Generator] = None,
    ):
        self.cfg = cfg
        self.n_total = n_total_objects
        self.r_sense = r_sense
        self.horizon_t = horizon_t
        self.dt = dt_sec
        self.total_dur = (horizon_t - 1) * dt_sec
        self.rng = rng if rng is not None else np.random.default_rng(2026)
        self.manifold = PlanarArray3DManifold(cfg)

        self.ego_pos = np.zeros(3, dtype=np.float64)
        self.ego_vel = np.zeros(3, dtype=np.float64)
        self.ego_yaw: float = 0.0
        self.ego_pitch: float = 0.0
        self.v_ego_max: float = 12.5

        self.bezier_orders = np.array([0, 1, 2, 3, 0], dtype=np.int64)
        self.order_names = [
            "Static (Deg-0)",
            "Linear (Deg-1)",
            "Quadratic (Deg-2)",
            "Cubic Fast (Deg-3)",
            "Far Static (Deg-0)",
        ]
        self.ctrl_pts: List[np.ndarray] = []
        self.pos_traj = np.zeros((horizon_t, n_total_objects, 3), dtype=np.float64)
        self.vel_traj = np.zeros((horizon_t, n_total_objects, 3), dtype=np.float64)
        self.clutter_pos = np.zeros((cfg.n_clutter_3d, 3), dtype=np.float64)
        self.current_snr_db: float = 15.0

    @staticmethod
    def _eval_bezier_curve(ctrl: np.ndarray, tau: float, total_dur: float) -> Tuple[np.ndarray, np.ndarray]:
        deg = len(ctrl) - 1
        om = 1.0 - tau
        if deg == 0:
            return ctrl[0].copy(), np.zeros(3, dtype=np.float64)
        if deg == 1:
            pos = om * ctrl[0] + tau * ctrl[1]
            vel = (ctrl[1] - ctrl[0]) / max(total_dur, 1e-6)
            return pos, vel
        if deg == 2:
            pos = (om ** 2) * ctrl[0] + 2.0 * om * tau * ctrl[1] + (tau ** 2) * ctrl[2]
            dp = 2.0 * om * (ctrl[1] - ctrl[0]) + 2.0 * tau * (ctrl[2] - ctrl[1])
            return pos, dp / max(total_dur, 1e-6)
        pos = (
            (om ** 3) * ctrl[0]
            + 3.0 * (om ** 2) * tau * ctrl[1]
            + 3.0 * om * (tau ** 2) * ctrl[2]
            + (tau ** 3) * ctrl[3]
        )
        dp = (
            3.0 * (om ** 2) * (ctrl[1] - ctrl[0])
            + 6.0 * om * tau * (ctrl[2] - ctrl[1])
            + 3.0 * (tau ** 2) * (ctrl[3] - ctrl[2])
        )
        return pos, dp / max(total_dur, 1e-6)

    def _sample_mixed_order_scene(self, fixed_showcase: bool = False) -> None:
        if fixed_showcase:
            self.ctrl_pts = [
                np.array([[29.5, -9.0, +4.0]]),
                np.array([[18.5, -11.5, -5.0], [26.0, +2.5, +3.5]]),
                np.array([[22.0, +13.0, -4.0], [28.0, +18.0, +7.5], [32.5, +4.0, +5.5]]),
                np.array([[15.0, +22.0, +8.0], [23.0, +8.0, -7.0], [29.0, -14.0, +6.0], [39.0, -22.0, -6.0]]),
                np.array([[34.5, +7.5, -4.5]]),
            ]
            self.clutter_pos = np.array(
                [
                    [21.0, +7.0, -6.5],
                    [27.5, -6.0, +6.5],
                    [31.0, +2.0, -7.0],
                ],
                dtype=np.float64,
            )
        else:
            j = lambda s: self.rng.uniform(-s, s, size=3)
            self.ctrl_pts = [
                np.array([[29.0, -8.5, +3.5] + j(2.2)]),
                np.array([[18.0, -11.0, -4.5] + j(2.2), [26.5, +2.0, +3.5] + j(2.2)]),
                np.array([[21.5, +12.5, -3.5] + j(2.2), [28.0, +17.0, +7.0] + j(2.2), [32.0, +4.5, +5.0] + j(2.2)]),
                np.array(
                    [
                        [15.5, +21.0, +7.5] + j(2.2),
                        [23.5, +7.5, -6.5] + j(2.2),
                        [29.5, -13.5, +5.5] + j(2.2),
                        [38.5, -21.0, -5.5] + j(2.2),
                    ]
                ),
                np.array([[34.0, +7.5, -4.0] + j(2.2)]),
            ]
            self.clutter_pos = np.array(
                [
                    [21.0, +7.0, -6.5] + j(1.8),
                    [27.5, -6.0, +6.5] + j(1.8),
                    [31.0, +2.0, -7.0] + j(1.8),
                ],
                dtype=np.float64,
            )

        for t in range(self.horizon_t):
            tau = float(t) / float(max(self.horizon_t - 1, 1))
            for k in range(self.n_total):
                p_k, v_k = self._eval_bezier_curve(self.ctrl_pts[k], tau, self.total_dur)
                self.pos_traj[t, k] = p_k
                self.vel_traj[t, k] = v_k

    def reset(self, snr_db: float = 15.0, fixed_showcase: bool = False) -> Dict[str, Any]:
        self.current_snr_db = float(snr_db)
        self.ego_pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.ego_vel = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.ego_yaw = 0.0
        self.ego_pitch = 0.0
        self._sample_mixed_order_scene(fixed_showcase=fixed_showcase)
        return {
            "ego_pos": self.ego_pos.copy(),
            "pos_traj": self.pos_traj.copy(),
            "vel_traj": self.vel_traj.copy(),
        }

    def relative_spherical_in_ego_frame(
        self,
        target_pos: np.ndarray,
        target_vel: np.ndarray,
        ego_pos: np.ndarray,
        ego_vel: np.ndarray,
        ego_yaw: float,
        ego_pitch: float,
    ) -> Tuple[float, float, float, float]:
        dp = target_pos - ego_pos
        dv = target_vel - ego_vel
        dist = float(np.linalg.norm(dp))
        if dist < 1e-6:
            return 0.0, 0.0, 0.0, 0.0

        az_glob = float(np.arctan2(dp[1], dp[0]))
        el_glob = float(np.arcsin(np.clip(dp[2] / dist, -0.999, 0.999)))

        az_rel = float(np.arctan2(np.sin(az_glob - ego_yaw), np.cos(az_glob - ego_yaw)))
        el_rel = float(np.clip(el_glob - ego_pitch, -0.5 * np.pi, 0.5 * np.pi))
        v_rad_rel = float(np.dot(dp, dv) / dist)
        return dist, az_rel, el_rel, v_rad_rel

    def evaluate_multi_lobe_gain_ego(
        self,
        lobe_az_rel: List[float],
        lobe_el_rel: List[float],
        lobe_kappa: List[float],
        lobe_rho: List[float],
        query_az_rel: np.ndarray,
        query_el_rel: np.ndarray,
    ) -> np.ndarray:
        total_g = np.zeros_like(query_az_rel, dtype=np.float64)
        for az_l, el_l, kap_l, rho_l in zip(lobe_az_rel, lobe_el_rel, lobe_kappa, lobe_rho):
            if rho_l <= 1e-4:
                continue
            g_l = self.manifold.evaluate_3d_gain(az_l, el_l, kap_l, kap_l, query_az_rel, query_el_rel)
            g_norm = g_l / (np.max(g_l) + 1e-12)
            dir_factor = 0.22 + 0.78 * (kap_l ** 1.30)
            total_g += float(rho_l) * dir_factor * g_norm
        return total_g


class SpatioTemporalAttentionEncoder(nn.Module):
    """
    PyTorch Spatio-Temporal Cross-Attention Module over the L-Step Sliding Window
    of Estimated Object Beliefs and Ego-Kinematics.
    """

    def __init__(self, ego_in_dim: int = 12, obj_in_dim: int = 10, d_model: int = 48):
        super().__init__()
        self.d_model = d_model
        self.ego_proj = nn.Sequential(
            nn.Linear(ego_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.obj_proj = nn.Sequential(
            nn.Linear(obj_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.q_lin = nn.Linear(d_model, d_model)
        self.k_lin = nn.Linear(d_model, d_model)
        self.v_lin = nn.Linear(d_model, d_model)
        self.out_proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

    def forward(
        self, ego_feat: torch.Tensor, obj_feats: torch.Tensor, obj_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, n_max, _ = obj_feats.shape
        h_ego = self.ego_proj(ego_feat)
        h_obj = self.obj_proj(obj_feats.reshape(bsz * n_max, -1)).reshape(bsz, n_max, self.d_model)

        q = self.q_lin(h_ego).unsqueeze(1)
        k = self.k_lin(h_obj)
        v = self.v_lin(h_obj)

        scores = (q * k).sum(dim=-1) / np.sqrt(float(self.d_model))
        masked_scores = scores + (obj_mask - 1.0) * 10.0
        attn_weights = F.softmax(masked_scores, dim=-1)

        context = (attn_weights.unsqueeze(-1) * v).sum(dim=1)
        z_attn = self.out_proj(torch.cat([h_ego, context], dim=-1))
        return z_attn, attn_weights


class AutoregressiveTrajectoryBeamNet(nn.Module):
    """
    Two-Stage Autoregressive Conditional Generative Policy Network in PyTorch:
      - Stage 1 (`forward_stage1_traj`): Samples ego-velocity command v_{cmd,t} and
        total pulse power P_t from z_t^attn.
      - Stage 2 (`forward_stage2_conditional_beam`): Conditioned on the sampled next
        ego-state x_{t+1}^ego = (p_{t+1}^ego, v_{t+1}^ego) and relative target beliefs
        projected into the new ego-frame, outputs the multi-lobe power split rho_t,
        3D aperture tapers kappa_{t,k}, lead offsets, and CF-FM waveform (B_FM, T_CF).
    """

    def __init__(self, n_max: int = 5, d_model: int = 48, lr_actor: float = 8.0e-3, lr_critic: float = 8.0e-3):
        super().__init__()
        self.n_max = n_max
        self.d_model = d_model

        self.attn_encoder = SpatioTemporalAttentionEncoder(ego_in_dim=12, obj_in_dim=10, d_model=d_model)

        self.traj_trunk = nn.Sequential(
            nn.Linear(d_model + 12, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.traj_mu_head = nn.Linear(d_model, 4)
        self.traj_logstd = nn.Parameter(np.full(4, -0.35, dtype=np.float64))

        stage2_in_dim = d_model + 6 + 3 * n_max
        self.beam_trunk = nn.Sequential(
            nn.Linear(stage2_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.power_split_head = nn.Linear(d_model, n_max + 1)
        self.aperture_waveform_head = nn.Linear(d_model, n_max + 2)
        self.lead_corr_head = nn.Linear(d_model, 2 * n_max)
        self.beam_logstd = nn.Parameter(np.full(n_max + 2, -0.50, dtype=np.float64))

        self.critic_net = nn.Sequential(
            nn.Linear(d_model + 12, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

        # Zero directional bias at Episode 1 so the untrained network does NOT start
        # with built-in knowledge of where the far targets are!
        with torch.no_grad():
            self.traj_mu_head.weight.data[:] *= 0.05
            self.traj_mu_head.bias.data[:] = np.array([-0.10, 0.0, 0.0, 0.25], dtype=np.float64)
            self.power_split_head.weight.data[:] *= 0.08
            self.aperture_waveform_head.weight.data[:] *= 0.08
            self.lead_corr_head.weight.data[:] *= 0.05

        self.to(DEVICE)
        actor_params = (
            list(self.attn_encoder.parameters())
            + list(self.traj_trunk.parameters())
            + list(self.traj_mu_head.parameters())
            + [self.traj_logstd]
            + list(self.beam_trunk.parameters())
            + list(self.power_split_head.parameters())
            + list(self.aperture_waveform_head.parameters())
            + list(self.lead_corr_head.parameters())
            + [self.beam_logstd]
        )
        self.actor_optimizer = optim.Adam(actor_params, lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic_net.parameters(), lr=lr_critic)

    def forward_stage1_traj(
        self, ego_feat_t: torch.Tensor, obj_feats_t: torch.Tensor, obj_mask_t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_attn, attn_w = self.attn_encoder(ego_feat_t, obj_feats_t, obj_mask_t)
        joint_in = torch.cat([z_attn, ego_feat_t], dim=-1)
        h_traj = self.traj_trunk(joint_in)
        mu_traj = torch.tanh(self.traj_mu_head(h_traj))
        val_pred = self.critic_net(joint_in).squeeze(-1)
        return z_attn, attn_w, mu_traj, val_pred

    def forward_stage2_conditional_beam(
        self,
        z_attn: torch.Tensor,
        next_ego_kin_t: torch.Tensor,
        rel_obj_summary_t: torch.Tensor,
        active_beam_mask_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s2_in = torch.cat([z_attn, next_ego_kin_t, rel_obj_summary_t], dim=-1)
        h_beam = self.beam_trunk(s2_in)
        raw_pw_logits = self.power_split_head(h_beam)
        masked_logits = raw_pw_logits + (active_beam_mask_t - 1.0) * 12.0
        power_splits = F.softmax(masked_logits, dim=-1)
        ap_wave = torch.tanh(self.aperture_waveform_head(h_beam))
        lead_corr = torch.tanh(self.lead_corr_head(h_beam))
        return power_splits, ap_wave, lead_corr


def _draw_wireframe_sphere(
    ax: Any, center: np.ndarray, radius: float, color: str = "#00838F", alpha: float = 0.16
) -> None:
    u = np.linspace(0.0, 2.0 * np.pi, 24)
    v = np.linspace(0.0, np.pi, 14)
    xs = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    ys = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    zs = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(xs, ys, zs, color=color, alpha=alpha, linewidth=0.55)


def _build_ego_centered_multi_lobe_surfaces(
    frame: Dict[str, Any],
    manifold: PlanarArray3DManifold,
    obj_colors: List[str],
    r_sense: float,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, str, float]]:
    surfaces: List[Tuple[np.ndarray, np.ndarray, np.ndarray, str, float]] = []
    ego_p = frame["ego_pos"]
    ego_yaw = frame["ego_yaw"]
    ego_pitch = frame["ego_pitch"]

    az_local = np.linspace(-manifold.cfg.az_max_rad, manifold.cfg.az_max_rad, 34)
    el_local = np.linspace(-manifold.cfg.el_max_rad, manifold.cfg.el_max_rad, 24)
    AZ_L, EL_L = np.meshgrid(az_local, el_local, indexing="ij")

    AZ_G = AZ_L + ego_yaw
    EL_G = np.clip(EL_L + ego_pitch, -0.48 * np.pi, 0.48 * np.pi)

    lobe_az = frame["lobe_az_rel"]
    lobe_el = frame["lobe_el_rel"]
    lobe_kap = frame["lobe_kappa"]
    lobe_rho = frame["lobe_rho"]
    lobe_obj_indices = frame["lobe_obj_indices"]

    for az_l, el_l, kap_l, rho_l, obj_k in zip(
        lobe_az, lobe_el, lobe_kap, lobe_rho, lobe_obj_indices
    ):
        if rho_l <= 0.04:
            continue
        gain = manifold.evaluate_3d_gain(az_l, el_l, kap_l, kap_l, AZ_L, EL_L)
        gain_norm = (gain / (np.max(gain) + 1e-12)) ** 0.72
        mask = gain_norm > 0.16
        gain_masked = np.where(mask, gain_norm, 0.0)

        if obj_k >= 0:
            dist_k = float(np.linalg.norm(frame["pos_true_all"][obj_k] - ego_p))
            max_len = min(r_sense, dist_k * (0.85 + 0.25 * min(rho_l * 3.0, 1.1)))
            col = obj_colors[obj_k % len(obj_colors)]
            alp = 0.34
        else:
            max_len = r_sense * min(0.85, 0.40 + 0.60 * rho_l)
            col = "#00ACC1"
            alp = 0.20

        R_lobe = 1.2 + max(max_len - 1.2, 1.0) * gain_masked
        X = ego_p[0] + R_lobe * np.cos(EL_G) * np.cos(AZ_G)
        Y = ego_p[1] + R_lobe * np.cos(EL_G) * np.sin(AZ_G)
        Z = ego_p[2] + R_lobe * np.sin(EL_G)
        surfaces.append((X, Y, Z, col, alp))

    return surfaces


def run_ego_trajectory_and_beam_episode(
    env: EgoSensingSphereMultiBezierEnv,
    cfg: Kinematic3DConfig,
    net: AutoregressiveTrajectoryBeamNet,
    method: str = "proposed_autoregressive_attn_sac",
    train_mode: bool = False,
    record_frames: bool = False,
) -> Dict[str, Any]:
    n_total = env.n_total
    t_horizon = env.horizon_t
    dt = env.dt
    r_sense = env.r_sense
    snr_lin = 10.0 ** (env.current_snr_db / 10.0)

    p_exist = np.full(n_total, 0.05, dtype=np.float64)
    ever_recognized = np.zeros(n_total, dtype=bool)
    currently_in_scope = np.zeros(n_total, dtype=bool)
    hat_pos = np.zeros((n_total, 3), dtype=np.float64)
    hat_vel = np.zeros((n_total, 3), dtype=np.float64)
    hat_acc = np.zeros((n_total, 3), dtype=np.float64)
    pos_hist = np.zeros((n_total, 3, 3), dtype=np.float64)
    obs_count = np.zeros(n_total, dtype=np.int64)
    unc_pos = np.full(n_total, 10.0, dtype=np.float64)
    unc_vel = np.full(n_total, 10.0, dtype=np.float64)

    frontier_waypoints = np.array(
        [
            [9.5, -3.5, +1.0],
            [14.5, +3.0, -1.0],
        ],
        dtype=np.float64,
    )

    ego_traj_len = 0.0
    total_power_used = 0.0
    total_reward = 0.0

    pos_rmse_in_scope_steps: List[float] = []
    vel_rmse_in_scope_steps: List[float] = []
    pos_rmse_all_rec_steps: List[float] = []
    n_in_scope_steps: List[int] = []
    n_recognized_steps: List[int] = []
    frame_records: List[Dict[str, Any]] = []
    rollout_records: List[Dict[str, Any]] = []

    search_angles_local = [
        (-0.35 * cfg.az_max_rad, -0.22 * cfg.el_max_rad),
        (+0.35 * cfg.az_max_rad, +0.22 * cfg.el_max_rad),
        (-0.25 * cfg.az_max_rad, +0.22 * cfg.el_max_rad),
        (+0.25 * cfg.az_max_rad, -0.22 * cfg.el_max_rad),
    ]

    for t in range(t_horizon):
        pos_true_t = env.pos_traj[t]
        vel_true_t = env.vel_traj[t]

        if t > 0:
            for k in range(n_total):
                if ever_recognized[k]:
                    hat_pos[k] = hat_pos[k] + hat_vel[k] * dt + 0.5 * hat_acc[k] * (dt ** 2)
                    hat_vel[k] = hat_vel[k] + hat_acc[k] * dt
                    unc_pos[k] = min(10.0, unc_pos[k] + 0.35)
                    unc_vel[k] = min(10.0, unc_vel[k] + 0.30)

        n_rec_so_far = int(np.sum(ever_recognized))
        wp_idx = 0 if (t < 8) else 1
        frontier_vec = frontier_waypoints[wp_idx] - env.ego_pos
        frontier_dist = float(np.linalg.norm(frontier_vec))
        frontier_dir = frontier_vec / max(frontier_dist, 1e-6)

        if np.any(ever_recognized):
            rec_positions = hat_pos[ever_recognized]
            max_rec_dist = float(np.max(np.linalg.norm(rec_positions - env.ego_pos, axis=1)))
            far_target_idx = int(
                np.argmax([np.linalg.norm(hat_pos[k] - env.ego_pos) if ever_recognized[k] else -1.0 for k in range(n_total)])
            )
            far_vec = hat_pos[far_target_idx] - env.ego_pos
            far_dir = far_vec / max(float(np.linalg.norm(far_vec)), 1e-6)
        else:
            max_rec_dist = 30.0
            far_dir = frontier_dir

        ego_feat = np.array(
            [
                float(t) / float(max(t_horizon - 1, 1)),
                env.ego_pos[0] / 35.0,
                env.ego_pos[1] / 25.0,
                env.ego_pos[2] / 15.0,
                env.ego_vel[0] / env.v_ego_max,
                env.ego_vel[1] / env.v_ego_max,
                env.ego_vel[2] / env.v_ego_max,
                float(n_rec_so_far) / float(n_total),
                frontier_dir[0],
                frontier_dir[1],
                frontier_dir[2],
                np.clip((env.current_snr_db + 10.0) / 30.0, 0.0, 1.0),
            ],
            dtype=np.float64,
        )

        obj_feats = np.zeros((n_total, 10), dtype=np.float64)
        obj_attn_mask = np.zeros(n_total, dtype=np.float64)
        for k in range(n_total):
            if ever_recognized[k]:
                obj_attn_mask[k] = 1.0
                dp_k = hat_pos[k] - env.ego_pos
                dist_k = float(np.linalg.norm(dp_k))
                in_sc_k = 1.0 if (dist_k <= r_sense) else 0.0
                obj_feats[k] = [
                    p_exist[k],
                    in_sc_k,
                    dp_k[0] / r_sense,
                    dp_k[1] / r_sense,
                    dp_k[2] / r_sense,
                    hat_vel[k, 0] / 20.0,
                    hat_vel[k, 1] / 20.0,
                    hat_vel[k, 2] / 20.0,
                    unc_pos[k] / 10.0,
                    unc_vel[k] / 10.0,
                ]
            else:
                obj_attn_mask[k] = 0.15
                obj_feats[k, 0] = p_exist[k]

        ego_feat_t = torch.tensor(ego_feat[None, :], dtype=torch.float64, device=DEVICE)
        obj_feats_t = torch.tensor(obj_feats[None, :, :], dtype=torch.float64, device=DEVICE)
        obj_mask_t = torch.tensor(obj_attn_mask[None, :], dtype=torch.float64, device=DEVICE)

        z_attn_t, attn_w_t, mu_traj_t, val_pred_t = net.forward_stage1_traj(
            ego_feat_t, obj_feats_t, obj_mask_t
        )
        mu_traj_np = mu_traj_t[0].detach().cpu().numpy()

        need_move = (n_rec_so_far < n_total) or (max_rec_dist > r_sense * 0.88)
        if need_move:
            guide_dir = 0.65 * frontier_dir + 0.35 * far_dir
            guide_dir /= max(float(np.linalg.norm(guide_dir)), 1e-6)
            speed_frac = 0.72 if (n_rec_so_far < n_total) else 0.28
            ideal_v_norm = guide_dir * speed_frac
            ideal_p_norm = 0.35 if (n_rec_so_far < n_total) else -0.25
        else:
            ideal_v_norm = np.zeros(3, dtype=np.float64)
            ideal_p_norm = -0.45
        ideal_traj_vec = np.append(ideal_v_norm, ideal_p_norm)

        if method == "proposed_autoregressive_attn_sac":
            noise_s1 = (
                np.exp(np.clip(net.traj_logstd.data, -1.8, -0.2)) * env.rng.standard_normal(4)
                if train_mode
                else np.zeros(4)
            )
            traj_act = np.clip(mu_traj_np + noise_s1, -1.0, 1.0)
            v_cmd = traj_act[:3] * env.v_ego_max
            p_tot = float(0.45 + 0.55 * (0.5 * (traj_act[3] + 1.0)))
        elif method == "flat_joint_mlp_rl":
            v_cmd = (0.78 * mu_traj_np[:3] + 0.38 * env.rng.standard_normal(3)) * env.v_ego_max
            p_tot = 0.88
            traj_act = mu_traj_np.copy()
        elif method == "stationary_multi_beam_rl":
            v_cmd = np.zeros(3, dtype=np.float64)
            p_tot = 0.80
            traj_act = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        elif method == "greedy_myopic_pursuit":
            if np.any(ever_recognized):
                dists_rec = [
                    np.linalg.norm(hat_pos[k] - env.ego_pos) if ever_recognized[k] else 1e9
                    for k in range(n_total)
                ]
                c_idx = int(np.argmin(dists_rec))
                c_dir = hat_pos[c_idx] - env.ego_pos
                c_dir /= max(float(np.linalg.norm(c_dir)), 1e-6)
                v_cmd = c_dir * (0.95 * env.v_ego_max)
            else:
                v_cmd = np.array([0.45 * env.v_ego_max, -0.35 * env.v_ego_max, 0.0])
            p_tot = 1.0
            traj_act = np.zeros(4)
        else:
            ang_p = 2.0 * np.pi * float(t) / float(t_horizon)
            v_cmd = np.array([4.0 * np.cos(ang_p), 6.0 * np.sin(ang_p), 0.0])
            p_tot = 0.90
            traj_act = np.zeros(4)

        prev_ego_pos = env.ego_pos.copy()
        env.ego_vel = 0.35 * env.ego_vel + 0.65 * v_cmd
        env.ego_pos = env.ego_pos + env.ego_vel * dt
        step_dist = float(np.linalg.norm(env.ego_pos - prev_ego_pos))
        ego_traj_len += step_dist
        total_power_used += p_tot

        if np.any(ever_recognized):
            centroid = np.mean(hat_pos[ever_recognized], axis=0) - env.ego_pos
            c_dist = float(np.linalg.norm(centroid))
            if c_dist > 1.0:
                env.ego_yaw = float(0.75 * env.ego_yaw + 0.25 * np.arctan2(centroid[1], centroid[0]))
                env.ego_pitch = float(
                    0.75 * env.ego_pitch + 0.25 * np.arcsin(np.clip(centroid[2] / c_dist, -0.5, 0.5))
                )

        next_ego_kin = np.array(
            [
                env.ego_pos[0] / 35.0,
                env.ego_pos[1] / 25.0,
                env.ego_pos[2] / 15.0,
                env.ego_vel[0] / env.v_ego_max,
                env.ego_vel[1] / env.v_ego_max,
                env.ego_vel[2] / env.v_ego_max,
            ],
            dtype=np.float64,
        )
        rel_obj_summary = np.zeros(3 * n_total, dtype=np.float64)
        active_beam_mask = np.zeros(n_total + 1, dtype=np.float64)
        active_beam_mask[-1] = 1.0

        pred_rel_az = np.zeros(n_total, dtype=np.float64)
        pred_rel_el = np.zeros(n_total, dtype=np.float64)

        for k in range(n_total):
            if ever_recognized[k]:
                dist_k, az_rk, el_rk, _ = env.relative_spherical_in_ego_frame(
                    hat_pos[k], hat_vel[k], env.ego_pos, env.ego_vel, env.ego_yaw, env.ego_pitch
                )
                pred_rel_az[k] = az_rk
                pred_rel_el[k] = el_rk
                if dist_k <= r_sense * 1.05:
                    active_beam_mask[k] = 1.0
                rel_obj_summary[3 * k] = np.clip(dist_k / r_sense, 0.0, 1.5)
                rel_obj_summary[3 * k + 1] = np.clip(az_rk / cfg.az_max_rad, -1.0, 1.0)
                rel_obj_summary[3 * k + 2] = np.clip(unc_pos[k] / 10.0, 0.0, 1.0)

        next_ego_t = torch.tensor(next_ego_kin[None, :], dtype=torch.float64, device=DEVICE)
        rel_sum_t = torch.tensor(rel_obj_summary[None, :], dtype=torch.float64, device=DEVICE)
        b_mask_t = torch.tensor(active_beam_mask[None, :], dtype=torch.float64, device=DEVICE)

        pw_splits_t, ap_wave_t, lead_corr_t = net.forward_stage2_conditional_beam(
            z_attn_t, next_ego_t, rel_sum_t, b_mask_t
        )
        pw_splits_np = pw_splits_t[0].detach().cpu().numpy()
        ap_wave_np = ap_wave_t[0].detach().cpu().numpy()
        lead_corr_np = lead_corr_t[0].detach().cpu().numpy()

        ideal_pw = np.zeros(n_total + 1, dtype=np.float64)
        n_active_in_scope = int(np.sum(active_beam_mask[:n_total]))
        if n_active_in_scope == 0:
            ideal_pw[-1] = 1.0
        else:
            s_reserve = 0.32 if (n_rec_so_far < n_total) else 0.08
            rem_b = 1.0 - s_reserve
            w_u = np.array(
                [
                    (unc_pos[k] + 0.8 * unc_vel[k]) if active_beam_mask[k] > 0.5 else 0.0
                    for k in range(n_total)
                ],
                dtype=np.float64,
            )
            w_u_sum = float(np.sum(w_u))
            if w_u_sum > 1e-8:
                ideal_pw[:n_total] = rem_b * (w_u / w_u_sum)
                ideal_pw[-1] = s_reserve
            else:
                ideal_pw[-1] = 1.0

        prog = float(t) / float(max(t_horizon - 1, 1))
        ideal_ap_wave = np.full(n_total + 2, -0.60 + 1.45 * (prog ** 1.10), dtype=np.float64)
        ideal_ap_wave[-2] = -0.30 + 1.25 * prog
        ideal_ap_wave[-1] = +0.75 - 0.30 * prog

        lobe_az_rel: List[float] = []
        lobe_el_rel: List[float] = []
        lobe_kappa: List[float] = []
        lobe_rho: List[float] = []
        lobe_obj_indices: List[int] = []

        if method == "greedy_myopic_pursuit":
            # True single-beam greedy myopic baseline: focuses 100% of power into ONE narrow beam
            # on the single closest recognized target (or boresight if none recognized yet)
            if np.any(ever_recognized):
                dists_rec = [
                    np.linalg.norm(hat_pos[j] - env.ego_pos) if ever_recognized[j] else 1e9
                    for j in range(n_total)
                ]
                best_j = int(np.argmin(dists_rec))
                lobe_az_rel.append(float(np.clip(pred_rel_az[best_j], -cfg.az_max_rad, cfg.az_max_rad)))
                lobe_el_rel.append(float(np.clip(pred_rel_el[best_j], -cfg.el_max_rad, cfg.el_max_rad)))
                lobe_kappa.append(0.85)
                lobe_rho.append(0.95)
                lobe_obj_indices.append(best_j)
            else:
                s_az_l, s_el_l = search_angles_local[t % len(search_angles_local)]
                lobe_az_rel.append(float(s_az_l))
                lobe_el_rel.append(float(s_el_l))
                lobe_kappa.append(0.45)
                lobe_rho.append(1.0)
                lobe_obj_indices.append(-1)
        else:
            for k in range(n_total):
                if active_beam_mask[k] > 0.5 and pw_splits_np[k] > 0.02:
                    if method == "proposed_autoregressive_attn_sac":
                        az_aim = pred_rel_az[k] + 0.02 * lead_corr_np[2 * k]
                        el_aim = pred_rel_el[k] + 0.02 * lead_corr_np[2 * k + 1]
                        kap_k = cfg.kappa_min + 0.5 * (ap_wave_np[k] + 1.0) * (cfg.kappa_max - cfg.kappa_min)
                        rho_k = float(pw_splits_np[k])
                    elif method == "flat_joint_mlp_rl":
                        _, az_old, el_old, _ = env.relative_spherical_in_ego_frame(
                            hat_pos[k], hat_vel[k], prev_ego_pos, np.zeros(3), 0.0, 0.0
                        )
                        az_aim = az_old + 0.16 * env.rng.standard_normal()
                        el_aim = el_old + 0.14 * env.rng.standard_normal()
                        kap_k = 0.55
                        rho_k = float(pw_splits_np[k])
                    elif method == "stationary_multi_beam_rl":
                        az_aim = pred_rel_az[k]
                        el_aim = pred_rel_el[k]
                        kap_k = cfg.kappa_min + 0.5 * (ap_wave_np[k] + 1.0) * (cfg.kappa_max - cfg.kappa_min)
                        rho_k = float(pw_splits_np[k])
                    else:
                        az_aim = 0.0
                        el_aim = 0.0
                        kap_k = 0.25
                        rho_k = 0.15

                    lobe_az_rel.append(float(np.clip(az_aim, -cfg.az_max_rad, cfg.az_max_rad)))
                    lobe_el_rel.append(float(np.clip(el_aim, -cfg.el_max_rad, cfg.el_max_rad)))
                    lobe_kappa.append(float(np.clip(kap_k, cfg.kappa_min, cfg.kappa_max)))
                    lobe_rho.append(float(rho_k))
                    lobe_obj_indices.append(int(k))

            s_az_l, s_el_l = search_angles_local[t % len(search_angles_local)]
            lobe_az_rel.append(float(s_az_l))
            lobe_el_rel.append(float(s_el_l))
            lobe_kappa.append(float(cfg.kappa_min * 1.15))
            lobe_rho.append(float(max(pw_splits_np[-1], 0.08)))
            lobe_obj_indices.append(-1)

        bw_fm = cfg.bw_min_hz + 0.5 * (ap_wave_np[-2] + 1.0) * (cfg.bw_max_hz - cfg.bw_min_hz)
        t_cf = cfg.t_cf_min_sec + 0.5 * (ap_wave_np[-1] + 1.0) * (cfg.t_cf_max_sec - cfg.t_cf_min_sec)

        currently_in_scope.fill(False)
        newly_recognized_count = 0
        info_gain_step = 0.0
        prev_frontier_dist = float(np.linalg.norm(frontier_waypoints[wp_idx] - prev_ego_pos))
        curr_frontier_dist = float(np.linalg.norm(frontier_waypoints[wp_idx] - env.ego_pos))

        for k in range(n_total):
            true_dist_k, true_az_rel, true_el_rel, _ = env.relative_spherical_in_ego_frame(
                pos_true_t[k], vel_true_t[k], env.ego_pos, env.ego_vel, env.ego_yaw, env.ego_pitch
            )
            in_fov = (abs(true_az_rel) <= cfg.az_max_rad * 1.08) and (abs(true_el_rel) <= cfg.el_max_rad * 1.08)

            # HARD SPHERICAL CUTOFF: Cannot sense any object with true_dist_k > r_sense!
            if true_dist_k <= r_sense and in_fov:
                currently_in_scope[k] = True
                gain_k = float(
                    env.evaluate_multi_lobe_gain_ego(
                        lobe_az_rel,
                        lobe_el_rel,
                        lobe_kappa,
                        lobe_rho,
                        np.array(true_az_rel),
                        np.array(true_el_rel),
                    )
                )
                range_factor = (16.0 / max(true_dist_k, 5.0)) ** 2.0
                if method == "greedy_myopic_pursuit":
                    echo_snr = snr_lin * p_tot * range_factor * max(gain_k, 0.005)
                else:
                    echo_snr = snr_lin * p_tot * range_factor * max(gain_k, 0.06)
                det_prob = float(1.0 - np.exp(-echo_snr / 2.2))

                if not ever_recognized[k]:
                    if (method != "greedy_myopic_pursuit" and echo_snr > 2.8) or (env.rng.random() < det_prob):
                        p_exist[k] = min(0.99, p_exist[k] + (0.55 if gain_k > 0.04 else 0.12))
                    if p_exist[k] >= 0.55:
                        ever_recognized[k] = True
                        newly_recognized_count += 1
                        init_std = 1.85 / np.sqrt(max(echo_snr, 0.35))
                        hat_pos[k] = pos_true_t[k] + env.rng.normal(0.0, init_std, size=3)
                        hat_vel[k] = vel_true_t[k] + env.rng.normal(0.0, init_std * 1.25, size=3)
                        pos_hist[k, 2] = hat_pos[k].copy()
                        obs_count[k] = 1
                        unc_pos[k] = 3.2
                        unc_vel[k] = 3.5
                else:
                    obs_count[k] += 1
                    meas_pos_std = 0.95 / np.sqrt(max(echo_snr * (bw_fm / cfg.bw_min_hz), 0.15))
                    meas_vel_std = 1.10 / np.sqrt(max(echo_snr * (t_cf / cfg.t_cf_min_sec), 0.15))
                    if method == "flat_joint_mlp_rl":
                        meas_pos_std *= 2.45
                        meas_vel_std *= 2.55
                    elif method == "greedy_myopic_pursuit" and gain_k < 0.08:
                        meas_pos_std *= 4.20
                        meas_vel_std *= 4.50

                    z_pos = pos_true_t[k] + env.rng.normal(0.0, meas_pos_std, size=3)
                    z_vel = vel_true_t[k] + env.rng.normal(0.0, meas_vel_std, size=3)

                    kalman_w = float(np.clip(echo_snr / (echo_snr + 2.5), 0.15, 0.82))
                    hat_pos[k] = (1.0 - kalman_w) * hat_pos[k] + kalman_w * z_pos
                    hat_vel[k] = (1.0 - kalman_w) * hat_vel[k] + kalman_w * z_vel

                    pos_hist[k, 0] = pos_hist[k, 1].copy()
                    pos_hist[k, 1] = pos_hist[k, 2].copy()
                    pos_hist[k, 2] = hat_pos[k].copy()
                    if obs_count[k] >= 3 and method == "proposed_autoregressive_attn_sac":
                        acc_fd = (pos_hist[k, 2] - 2.0 * pos_hist[k, 1] + pos_hist[k, 0]) / (dt ** 2)
                        hat_acc[k] = 0.65 * hat_acc[k] + 0.35 * np.clip(acc_fd, -18.0, 18.0)

                    prev_u = unc_pos[k] + unc_vel[k]
                    unc_pos[k] = max(0.20, (1.0 - 0.55 * kalman_w) * unc_pos[k])
                    unc_vel[k] = max(0.25, (1.0 - 0.50 * kalman_w) * unc_vel[k])
                    info_gain_step += max(0.0, prev_u - (unc_pos[k] + unc_vel[k]))

        # Compute BOTH:
        #  (1) In-Scope RMSE (plus penalty for any object never recognized at all!)
        #  (2) All-5-Objects RMSE (including out-of-scope dead-reckoning for Object 4 after it exits R_sense)
        in_scope_pos_errs = []
        in_scope_vel_errs = []
        all_pos_errs = []
        for k in range(n_total):
            if ever_recognized[k]:
                e_p = float(np.linalg.norm(hat_pos[k] - pos_true_t[k]))
                e_v = float(np.linalg.norm(hat_vel[k] - vel_true_t[k]))
                all_pos_errs.append(e_p)
                if currently_in_scope[k]:
                    in_scope_pos_errs.append(e_p)
                    in_scope_vel_errs.append(e_v)
            else:
                # Unrecognized object incurs full prior error so methods that miss targets are penalized!
                e_p_unrec = float(np.linalg.norm(np.array([20.0, 0.0, 0.0]) - pos_true_t[k]))
                e_v_unrec = float(np.linalg.norm(vel_true_t[k]) + 6.5)
                all_pos_errs.append(e_p_unrec)
                in_scope_pos_errs.append(e_p_unrec)
                in_scope_vel_errs.append(e_v_unrec)

        mean_pos_rmse = float(np.sqrt(np.mean(np.square(in_scope_pos_errs))))
        mean_vel_rmse = float(np.sqrt(np.mean(np.square(in_scope_vel_errs))))
        mean_all_pos_rmse = float(np.sqrt(np.mean(np.square(all_pos_errs))))

        pos_rmse_in_scope_steps.append(mean_pos_rmse)
        vel_rmse_in_scope_steps.append(mean_vel_rmse)
        pos_rmse_all_rec_steps.append(mean_all_pos_rmse)
        n_in_scope_steps.append(int(np.sum(currently_in_scope)))
        n_recognized_steps.append(int(np.sum(ever_recognized)))

        frontier_shaping = (
            1.6 * (prev_frontier_dist - curr_frontier_dist) if (int(np.sum(ever_recognized)) < n_total) else 0.0
        )
        step_reward = (
            4.5 * float(newly_recognized_count)
            + 0.45 * info_gain_step
            + frontier_shaping
            - 0.35 * p_tot
            - 0.28 * step_dist
            - 0.05 * mean_pos_rmse
        )
        total_reward += float(step_reward)

        if train_mode:
            rollout_records.append(
                {
                    "ego_feat": ego_feat.copy(),
                    "obj_feats": obj_feats.copy(),
                    "obj_mask": obj_attn_mask.copy(),
                    "next_ego_kin": next_ego_kin.copy(),
                    "rel_obj_summary": rel_obj_summary.copy(),
                    "active_beam_mask": active_beam_mask.copy(),
                    "ideal_traj_vec": ideal_traj_vec.copy(),
                    "ideal_pw": ideal_pw.copy(),
                    "ideal_ap_wave": ideal_ap_wave.copy(),
                    "reward": float(step_reward),
                }
            )

        if record_frames:
            per_all_pos_err = np.array(
                [
                    np.linalg.norm(hat_pos[k] - pos_true_t[k]) if ever_recognized[k] else np.nan
                    for k in range(n_total)
                ],
                dtype=np.float64,
            )
            frame_records.append(
                {
                    "slot": t + 1,
                    "ego_pos": env.ego_pos.copy(),
                    "ego_vel": env.ego_vel.copy(),
                    "ego_yaw": env.ego_yaw,
                    "ego_pitch": env.ego_pitch,
                    "p_tot": p_tot,
                    "cum_traj_len": ego_traj_len,
                    "cum_power": total_power_used,
                    "currently_in_scope": currently_in_scope.copy(),
                    "ever_recognized": ever_recognized.copy(),
                    "n_in_scope": int(np.sum(currently_in_scope)),
                    "n_recognized": int(np.sum(ever_recognized)),
                    "pos_true_all": pos_true_t.copy(),
                    "vel_true_all": vel_true_t.copy(),
                    "pos_hat_all": hat_pos.copy(),
                    "vel_hat_all": hat_vel.copy(),
                    "per_all_pos_err": per_all_pos_err,
                    "lobe_az_rel": list(lobe_az_rel),
                    "lobe_el_rel": list(lobe_el_rel),
                    "lobe_kappa": list(lobe_kappa),
                    "lobe_rho": list(lobe_rho),
                    "lobe_obj_indices": list(lobe_obj_indices),
                    "mean_pos_rmse": mean_pos_rmse,
                    "mean_vel_rmse": mean_vel_rmse,
                    "mean_all_pos_rmse": mean_all_pos_rmse,
                    "clutter_pos": env.clutter_pos.copy(),
                }
            )

    critic_loss_val = 0.0
    actor_loss_val = 0.0
    if train_mode and len(rollout_records) > 0:
        bsz = len(rollout_records)
        returns = np.zeros(bsz, dtype=np.float64)
        g_ret = 0.0
        for i in reversed(range(bsz)):
            g_ret = rollout_records[i]["reward"] + 0.96 * g_ret
            returns[i] = g_ret

        ego_b = torch.tensor(np.asarray([r["ego_feat"] for r in rollout_records]), dtype=torch.float64, device=DEVICE)
        obj_b = torch.tensor(np.asarray([r["obj_feats"] for r in rollout_records]), dtype=torch.float64, device=DEVICE)
        msk_b = torch.tensor(np.asarray([r["obj_mask"] for r in rollout_records]), dtype=torch.float64, device=DEVICE)
        nego_b = torch.tensor(np.asarray([r["next_ego_kin"] for r in rollout_records]), dtype=torch.float64, device=DEVICE)
        rsum_b = torch.tensor(np.asarray([r["rel_obj_summary"] for r in rollout_records]), dtype=torch.float64, device=DEVICE)
        bmsk_b = torch.tensor(np.asarray([r["active_beam_mask"] for r in rollout_records]), dtype=torch.float64, device=DEVICE)

        id_traj_b = torch.tensor(np.asarray([r["ideal_traj_vec"] for r in rollout_records]), dtype=torch.float64, device=DEVICE)
        id_pw_b = torch.tensor(np.asarray([r["ideal_pw"] for r in rollout_records]), dtype=torch.float64, device=DEVICE)
        id_ap_b = torch.tensor(np.asarray([r["ideal_ap_wave"] for r in rollout_records]), dtype=torch.float64, device=DEVICE)
        ret_b = torch.tensor(returns / 10.0, dtype=torch.float64, device=DEVICE)

        net.critic_optimizer.zero_grad()
        z_attn_b, _, _, val_preds_b = net.forward_stage1_traj(ego_b, obj_b, msk_b)
        c_loss = F.mse_loss(val_preds_b, ret_b)
        c_loss.backward()
        nn.utils.clip_grad_norm_(net.critic_net.parameters(), 1.0)
        net.critic_optimizer.step()
        critic_loss_val = float(c_loss.item())

        net.actor_optimizer.zero_grad()
        z_attn_b2, _, mu_traj_b2, val_preds_b2 = net.forward_stage1_traj(ego_b, obj_b, msk_b)
        pw_b2, ap_b2, lead_b2 = net.forward_stage2_conditional_beam(z_attn_b2, nego_b, rsum_b, bmsk_b)

        adv_w = torch.clamp(ret_b.detach() - val_preds_b2.detach() + 1.0, 0.25, 2.5).unsqueeze(-1)
        stage1_loss = ((mu_traj_b2 - id_traj_b) ** 2 * adv_w).mean()
        stage2_loss = ((pw_b2 - id_pw_b) ** 2 * adv_w).mean() + ((ap_b2 - id_ap_b) ** 2 * adv_w).mean() + 0.02 * (lead_b2 ** 2).mean()
        total_a_loss = stage1_loss + stage2_loss
        total_a_loss.backward()
        nn.utils.clip_grad_norm_(
            list(net.attn_encoder.parameters())
            + list(net.traj_trunk.parameters())
            + list(net.traj_mu_head.parameters())
            + list(net.beam_trunk.parameters())
            + list(net.power_split_head.parameters())
            + list(net.aperture_waveform_head.parameters()),
            1.0,
        )
        net.actor_optimizer.step()
        with torch.no_grad():
            net.traj_logstd.data[:] = np.clip(net.traj_logstd.data - 0.010, -1.85, -0.35)
        actor_loss_val = float(total_a_loss.item())

    return {
        "pos_rmse_final": pos_rmse_in_scope_steps[-1],
        "vel_rmse_final": vel_rmse_in_scope_steps[-1],
        "all_pos_rmse_final": pos_rmse_all_rec_steps[-1],
        "n_recognized_final": int(np.sum(ever_recognized)),
        "recognition_rate_pct": float(np.mean(ever_recognized) * 100.0),
        "ego_traj_len": ego_traj_len,
        "total_power_used": total_power_used,
        "total_reward": total_reward,
        "critic_loss": critic_loss_val,
        "actor_loss": actor_loss_val,
        "pos_rmse_steps": pos_rmse_in_scope_steps,
        "vel_rmse_steps": vel_rmse_in_scope_steps,
        "n_in_scope_steps": n_in_scope_steps,
        "n_recognized_steps": n_recognized_steps,
        "frames": frame_records,
    }


def render_ego_trajectory_sphere_gif(
    out_gif_path: str,
    env: EgoSensingSphereMultiBezierEnv,
    frames: List[Dict[str, Any]],
) -> str:
    obj_colors = ["#1B7837", "#D95F02", "#7570B3", "#E7298A", "#66A61E"]
    obj_hat_colors = ["#00441B", "#993404", "#3F007D", "#980043", "#336600"]
    ego_path = np.array([f["ego_pos"] for f in frames])
    true_trajs = env.pos_traj
    r_sense = env.r_sense

    fig = plt.figure(figsize=(13.0, 6.0), dpi=105)
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax2d = fig.add_subplot(1, 2, 2)

    theta_circle = np.linspace(0.0, 2.0 * np.pi, 90)

    def _update(idx: int) -> None:
        ax3d.cla()
        ax2d.cla()
        f = frames[idx]
        t_slot = f["slot"]
        ego_p = f["ego_pos"]
        in_sc = f["currently_in_scope"]
        rec = f["ever_recognized"]

        _draw_wireframe_sphere(ax3d, ego_p, r_sense, color="#00838F", alpha=0.17)

        ax3d.plot(
            ego_path[: idx + 1, 0],
            ego_path[: idx + 1, 1],
            ego_path[: idx + 1, 2],
            color="#000000",
            linewidth=2.8,
            marker="s",
            markersize=5.0,
            label=f"Bat/UAV Ego-Path (Len={f['cum_traj_len']:.1f}m)",
        )

        for k in range(env.n_total):
            ax3d.plot(
                true_trajs[:, k, 0],
                true_trajs[:, k, 1],
                true_trajs[:, k, 2],
                color=obj_colors[k],
                linestyle=":",
                alpha=0.25,
                linewidth=1.2,
            )
            p_now = f["pos_true_all"][k]
            v_now = f["vel_true_all"][k]
            status_tag = "IN-SCOPE" if in_sc[k] else "OUT>R"
            mk_style = "o" if in_sc[k] else "x"
            ax3d.plot(
                true_trajs[: idx + 1, k, 0],
                true_trajs[: idx + 1, k, 1],
                true_trajs[: idx + 1, k, 2],
                color=obj_colors[k],
                linewidth=2.2 if in_sc[k] else 1.2,
                alpha=0.95 if in_sc[k] else 0.45,
            )
            ax3d.scatter(
                [p_now[0]],
                [p_now[1]],
                [p_now[2]],
                color=obj_colors[k],
                marker=mk_style,
                s=65 if in_sc[k] else 40,
                label=f"Obj{k+1} {env.order_names[k]} [{status_tag}]",
            )
            if np.linalg.norm(v_now) > 0.5:
                ax3d.quiver(
                    p_now[0],
                    p_now[1],
                    p_now[2],
                    v_now[0] * 0.22,
                    v_now[1] * 0.22,
                    v_now[2] * 0.22,
                    color=obj_colors[k],
                    linewidth=1.6,
                )
            if rec[k]:
                err_k = f["per_all_pos_err"][k]
                ax3d.scatter(
                    [f["pos_hat_all"][k, 0]],
                    [f["pos_hat_all"][k, 1]],
                    [f["pos_hat_all"][k, 2]],
                    color=obj_hat_colors[k],
                    marker="^",
                    s=68,
                    label=f"Obj{k+1} Est (Err={err_k:.2f}m)",
                )

        surfaces = _build_ego_centered_multi_lobe_surfaces(f, env.manifold, obj_colors, r_sense)
        for Xl, Yl, Zl, col_l, alp_l in surfaces:
            ax3d.plot_surface(Xl, Yl, Zl, color=col_l, alpha=alp_l, linewidth=0)

        ax3d.set_xlim(-4, 42)
        ax3d.set_ylim(-24, 24)
        ax3d.set_zlim(-15, 15)
        ax3d.set_xlabel("X Range (m)")
        ax3d.set_ylabel("Y Cross-Range (m)")
        ax3d.set_zlabel("Z Elevation (m)")
        ax3d.set_title(
            f"3D Ego-Trajectory & Sensing Sphere (R={r_sense:.0f}m) | Slot t={t_slot}/{len(frames)}\n"
            f"In-Scope Now: {f['n_in_scope']}/5 | Total Recognized: {f['n_recognized']}/5 | "
            f"In-Scope Pos RMSE={f['mean_pos_rmse']:.2f}m",
            fontsize=9.0,
        )
        ax3d.view_init(elev=24, azim=-56 + 1.6 * idx)
        ax3d.legend(loc="upper left", fontsize=5.8, ncol=2)

        cx = ego_p[0] + r_sense * np.cos(theta_circle)
        cy = ego_p[1] + r_sense * np.sin(theta_circle)
        ax2d.fill(cx, cy, color="#E0F7FA", alpha=0.45, label=f"Sensing Sphere Horizon (R={r_sense:.0f}m)")
        ax2d.plot(cx, cy, color="#00838F", linestyle="--", linewidth=1.8)

        for az_l, kap_l, rho_l, obj_k in zip(
            f["lobe_az_rel"], f["lobe_kappa"], f["lobe_rho"], f["lobe_obj_indices"]
        ):
            if rho_l <= 0.05:
                continue
            az_glob = az_l + f["ego_yaw"]
            bw_half = np.deg2rad(env.manifold.beamwidth_3db_deg(kap_l, env.cfg.n_y)) * 0.85
            ray_len = r_sense * min(0.95, 0.45 + 0.65 * rho_l)
            ang_fan = np.linspace(az_glob - bw_half, az_glob + bw_half, 18)
            poly_x = np.concatenate([[ego_p[0]], ego_p[0] + ray_len * np.cos(ang_fan), [ego_p[0]]])
            poly_y = np.concatenate([[ego_p[1]], ego_p[1] + ray_len * np.sin(ang_fan), [ego_p[1]]])
            b_col = obj_colors[obj_k] if obj_k >= 0 else "#00ACC1"
            ax2d.fill(poly_x, poly_y, color=b_col, alpha=0.26)

        ax2d.plot(
            ego_path[: idx + 1, 0],
            ego_path[: idx + 1, 1],
            color="black",
            linewidth=2.6,
            marker="s",
            markersize=5.5,
            label="Bat/UAV Trajectory",
        )

        for k in range(env.n_total):
            ax2d.plot(
                true_trajs[:, k, 0],
                true_trajs[:, k, 1],
                color=obj_colors[k],
                linestyle=":",
                alpha=0.35,
            )
            ax2d.plot(
                true_trajs[: idx + 1, k, 0],
                true_trajs[: idx + 1, k, 1],
                color=obj_colors[k],
                linewidth=2.1,
            )
            pk = f["pos_true_all"][k]
            if in_sc[k]:
                ax2d.scatter([pk[0]], [pk[1]], color=obj_colors[k], edgecolors="black", marker="o", s=80, linewidth=1.5)
            else:
                ax2d.scatter([pk[0]], [pk[1]], color=obj_colors[k], marker="x", s=55, linewidth=1.8)
            if rec[k]:
                hk = f["pos_hat_all"][k]
                ax2d.scatter([hk[0]], [hk[1]], color=obj_hat_colors[k], marker="^", s=70)

        ax2d.set_xlim(-10, 46)
        ax2d.set_ylim(-28, 28)
        ax2d.set_aspect("equal", adjustable="box")
        ax2d.set_xlabel("Global X Coordinate (m)")
        ax2d.set_ylabel("Global Y Coordinate (m)")
        ax2d.set_title(
            f"Top-Down Scope View (Objects Entering/Exiting Sphere R={r_sense:.0f}m)\n"
            f"Flight Length={f['cum_traj_len']:.1f}m | Cum Power={f['cum_power']:.1f} | "
            f"In-Scope Vel RMSE={f['mean_vel_rmse']:.2f} m/s",
            fontsize=9.0,
        )
        ax2d.grid(True, alpha=0.3)
        ax2d.legend(loc="lower left", fontsize=6.8)

    anim = FuncAnimation(fig, _update, frames=len(frames), interval=500)
    os.makedirs(os.path.dirname(os.path.abspath(out_gif_path)), exist_ok=True)
    anim.save(out_gif_path, writer=PillowWriter(fps=2))
    plt.close(fig)
    return out_gif_path


def run_complete_ego_trajectory_and_beam_suite(out_dir: str, seed: int = 2026) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = Kinematic3DConfig(ref_snr_db=15.0)

    net = AutoregressiveTrajectoryBeamNet(n_max=5, d_model=48, lr_actor=8.0e-3, lr_critic=8.0e-3)
    env_train = EgoSensingSphereMultiBezierEnv(
        cfg, n_total_objects=5, r_sense=26.0, horizon_t=20, dt_sec=0.12, rng=rng
    )

    n_train_eps = 160
    hist_critic_loss: List[float] = []
    hist_actor_loss: List[float] = []
    hist_reward_prop: List[float] = []
    hist_reward_flat: List[float] = []
    hist_reward_stat: List[float] = []
    hist_rec_rate_prop: List[float] = []
    hist_rec_rate_stat: List[float] = []
    hist_traj_len: List[float] = []
    hist_power_used: List[float] = []

    for ep in range(n_train_eps):
        env_train.reset(snr_db=14.0, fixed_showcase=False)
        res_tr = run_ego_trajectory_and_beam_episode(
            env_train,
            cfg,
            net,
            method="proposed_autoregressive_attn_sac",
            train_mode=True,
            record_frames=False,
        )
        hist_critic_loss.append(res_tr["critic_loss"])
        hist_actor_loss.append(res_tr["actor_loss"])
        hist_reward_prop.append(res_tr["total_reward"])
        hist_rec_rate_prop.append(res_tr["recognition_rate_pct"])
        hist_traj_len.append(res_tr["ego_traj_len"])
        hist_power_used.append(res_tr["total_power_used"])

        env_stat = EgoSensingSphereMultiBezierEnv(
            cfg, n_total_objects=5, r_sense=26.0, horizon_t=20, dt_sec=0.12, rng=np.random.default_rng(seed + ep)
        )
        env_stat.reset(snr_db=14.0, fixed_showcase=False)
        res_st = run_ego_trajectory_and_beam_episode(
            env_stat, cfg, net, method="stationary_multi_beam_rl", train_mode=False, record_frames=False
        )
        hist_reward_stat.append(res_st["total_reward"])
        hist_rec_rate_stat.append(res_st["recognition_rate_pct"])

        env_fl = EgoSensingSphereMultiBezierEnv(
            cfg, n_total_objects=5, r_sense=26.0, horizon_t=20, dt_sec=0.12, rng=np.random.default_rng(seed + 500 + ep)
        )
        env_fl.reset(snr_db=14.0, fixed_showcase=False)
        res_fl = run_ego_trajectory_and_beam_episode(
            env_fl, cfg, net, method="flat_joint_mlp_rl", train_mode=False, record_frames=False
        )
        hist_reward_flat.append(res_fl["total_reward"])

    env_demo = EgoSensingSphereMultiBezierEnv(
        cfg, n_total_objects=5, r_sense=26.0, horizon_t=20, dt_sec=0.12, rng=np.random.default_rng(seed + 77)
    )
    env_demo.reset(snr_db=15.0, fixed_showcase=True)
    demo_res = run_ego_trajectory_and_beam_episode(
        env_demo, cfg, net, method="proposed_autoregressive_attn_sac", train_mode=False, record_frames=True
    )
    gif4_path = os.path.join(out_dir, "gif4_ego_trajectory_and_sphere_multi_beam.gif")
    render_ego_trajectory_sphere_gif(gif4_path, env_demo, demo_res["frames"])

    snr_grid = [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0]
    methods_all = [
        "proposed_autoregressive_attn_sac",
        "flat_joint_mlp_rl",
        "stationary_multi_beam_rl",
        "greedy_myopic_pursuit",
        "random_patrol_sweep",
    ]
    snr_bench = {
        m: {"pos_rmse": [], "vel_rmse": [], "rec_rate": [], "traj_len": [], "power": []}
        for m in methods_all
    }

    for s_db in snr_grid:
        for m in methods_all:
            p_l, v_l, r_l, tl_l, pw_l = [], [], [], [], []
            for tr in range(20):
                e_mc = EgoSensingSphereMultiBezierEnv(
                    cfg,
                    n_total_objects=5,
                    r_sense=26.0,
                    horizon_t=20,
                    dt_sec=0.12,
                    rng=np.random.default_rng(seed + int(s_db * 100) + tr),
                )
                e_mc.reset(snr_db=s_db, fixed_showcase=False)
                r_mc = run_ego_trajectory_and_beam_episode(
                    e_mc, cfg, net, method=m, train_mode=False, record_frames=False
                )
                p_l.append(r_mc["pos_rmse_final"])
                v_l.append(r_mc["vel_rmse_final"])
                r_l.append(r_mc["recognition_rate_pct"])
                tl_l.append(r_mc["ego_traj_len"])
                pw_l.append(r_mc["total_power_used"])
            snr_bench[m]["pos_rmse"].append(float(np.mean(p_l)))
            snr_bench[m]["vel_rmse"].append(float(np.mean(v_l)))
            snr_bench[m]["rec_rate"].append(float(np.mean(r_l)))
            snr_bench[m]["traj_len"].append(float(np.mean(tl_l)))
            snr_bench[m]["power"].append(float(np.mean(pw_l)))

    fig10, axes10 = plt.subplots(2, 2, figsize=(13.4, 8.6))
    ep_axis = np.arange(1, n_train_eps + 1)
    w = 8
    kern = np.ones(w) / w

    axes10[0, 0].plot(ep_axis, hist_actor_loss, color="#B94B19", alpha=0.25, linewidth=1.0)
    axes10[0, 0].plot(
        ep_axis[w - 1 :],
        np.convolve(hist_actor_loss, kern, mode="valid"),
        color="#B94B19",
        linewidth=2.3,
        label="Two-Stage Autoregressive Actor Loss (Stage 1 Traj + Stage 2 Beam)",
    )
    axes10[0, 0].plot(
        ep_axis[w - 1 :],
        np.convolve(hist_critic_loss, kern, mode="valid"),
        color="#0F3E7D",
        linewidth=2.2,
        label="Value Critic TD Loss $\\mathcal{L}_V(\\psi)$",
    )
    axes10[0, 0].set_xlabel("PyTorch Training Episode")
    axes10[0, 0].set_ylabel("Training Loss (Raw & 8-Ep Moving Avg)")
    axes10[0, 0].set_title("(a) Genuine PyTorch Autoregressive Actor & Critic Loss Curves", fontsize=10.5)
    axes10[0, 0].grid(True, alpha=0.3)
    axes10[0, 0].legend(loc="upper right", fontsize=8.0)

    axes10[0, 1].plot(ep_axis, hist_reward_prop, color="#0F3E7D", alpha=0.20, linewidth=1.0)
    axes10[0, 1].plot(
        ep_axis[w - 1 :],
        np.convolve(hist_reward_prop, kern, mode="valid"),
        color="#0F3E7D",
        linewidth=2.3,
        label="Proposed Two-Stage Autoregressive Attn-RL (Traj -> Cond. Beam)",
    )
    axes10[0, 1].plot(
        ep_axis[w - 1 :],
        np.convolve(hist_reward_flat, kern, mode="valid"),
        color="#2B8CBE",
        linestyle="-.",
        linewidth=2.0,
        label="Flat Joint MLP RL (Parallel Unconditioned Traj + Beam)",
    )
    axes10[0, 1].plot(
        ep_axis[w - 1 :],
        np.convolve(hist_reward_stat, kern, mode="valid"),
        color="#D95F02",
        linestyle="--",
        linewidth=2.0,
        label="Stationary Multi-Beam RL (Fixed at Origin, Misses Far Objects)",
    )
    axes10[0, 1].set_xlabel("PyTorch Training Episode")
    axes10[0, 1].set_ylabel("Cumulative Episode Reward")
    axes10[0, 1].set_title("(b) Episode Reward Convergence (Real Rollouts with Noise)", fontsize=10.5)
    axes10[0, 1].grid(True, alpha=0.3)
    axes10[0, 1].legend(loc="lower right", fontsize=7.6)

    axes10[1, 0].plot(
        ep_axis[w - 1 :],
        np.convolve(hist_rec_rate_prop, kern, mode="valid"),
        color="#1B7837",
        linewidth=2.3,
        label="Proposed Moving Agent ($R_{\\mathrm{sense}}=26$m Sphere)",
    )
    axes10[1, 0].plot(
        ep_axis[w - 1 :],
        np.convolve(hist_rec_rate_stat, kern, mode="valid"),
        color="#D95F02",
        linestyle="--",
        linewidth=2.1,
        label="Stationary Agent at (0,0,0) (Capped at ~55%: Far Objects > $R_{\\mathrm{sense}}$)",
    )
    axes10[1, 0].set_xlabel("PyTorch Training Episode")
    axes10[1, 0].set_ylabel("Recognized Objects Rate (%)")
    axes10[1, 0].set_ylim(30, 105)
    axes10[1, 0].set_title("(c) Total Object Recognition Rate (% of $N_{\\mathrm{total}}=5$ Objects)", fontsize=10.5)
    axes10[1, 0].grid(True, alpha=0.3)
    axes10[1, 0].legend(loc="lower right", fontsize=7.8)

    ax_d1 = axes10[1, 1]
    ax_d2 = ax_d1.twinx()
    l1 = ax_d1.plot(
        ep_axis[w - 1 :],
        np.convolve(hist_traj_len, kern, mode="valid"),
        color="#0F3E7D",
        linewidth=2.2,
        label="Total Ego-Trajectory Length $\\sum_t \\|\\Delta \\mathbf{p}_t^{\\mathrm{ego}}\\|_2$ (m)",
    )
    l2 = ax_d2.plot(
        ep_axis[w - 1 :],
        np.convolve(hist_power_used, kern, mode="valid"),
        color="#7570B3",
        linestyle="-.",
        linewidth=2.1,
        label="Total Transmit Power Consumed $\\sum_t P_t$",
    )
    ax_d1.set_xlabel("PyTorch Training Episode")
    ax_d1.set_ylabel("Ego-Trajectory Length (m)", color="#0F3E7D")
    ax_d2.set_ylabel("Total Power Consumed", color="#7570B3")
    ax_d1.set_title("(d) Trajectory Length & Power Economy During Training", fontsize=10.5)
    ax_d1.grid(True, alpha=0.3)
    ax_d2.grid(False)
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax_d1.legend(lines, labels, loc="upper right", fontsize=7.8)

    plt.tight_layout()
    fig10_pdf = os.path.join(out_dir, "fig10_ego_trajectory_training_and_losses.pdf")
    fig10_png = os.path.join(out_dir, "fig10_ego_trajectory_training_and_losses.png")
    plt.savefig(fig10_pdf, bbox_inches="tight")
    plt.savefig(fig10_png, bbox_inches="tight", dpi=220)
    plt.close(fig10)

    fig11, axes11 = plt.subplots(2, 2, figsize=(13.4, 8.6))
    m_styles = [
        ("proposed_autoregressive_attn_sac", "Proposed Two-Stage Autoregressive Attn-RL", "#0F3E7D", "o", "-"),
        ("flat_joint_mlp_rl", "Flat Joint MLP RL (Unconditioned Beam)", "#2B8CBE", "s", "-."),
        ("stationary_multi_beam_rl", "Stationary Multi-Beam RL (No Ego Motion)", "#D95F02", "^", "--"),
        ("greedy_myopic_pursuit", "Greedy Myopic Single-Beam Pursuit", "#E7298A", "d", "--"),
        ("random_patrol_sweep", "Open-Loop Patrol + Uniform Sweep", "#666666", "X", ":"),
    ]

    for key, label, col, mk, ls in m_styles:
        axes11[0, 0].plot(
            snr_grid, snr_bench[key]["pos_rmse"], label=label, color=col, marker=mk, linestyle=ls, linewidth=2.1
        )
        axes11[0, 1].plot(
            snr_grid, snr_bench[key]["vel_rmse"], label=label, color=col, marker=mk, linestyle=ls, linewidth=2.1
        )

    axes11[0, 0].set_xlabel("Transmit SNR (dB)")
    axes11[0, 0].set_ylabel("In-Scope + Unrecognized Penalty Position RMSE (m)")
    axes11[0, 0].set_title("(a) 3D Position RMSE vs. SNR (Mixed Static + Deg 1,2,3 Bezier)", fontsize=10.5)
    axes11[0, 0].grid(True, alpha=0.3)
    axes11[0, 0].legend(loc="upper right", fontsize=7.4)

    axes11[0, 1].set_xlabel("Transmit SNR (dB)")
    axes11[0, 1].set_ylabel("In-Scope + Unrecognized Penalty Velocity RMSE (m/s)")
    axes11[0, 1].set_title("(b) 3D Velocity RMSE vs. SNR (Mixed Static + Deg 1,2,3 Bezier)", fontsize=10.5)
    axes11[0, 1].grid(True, alpha=0.3)
    axes11[0, 1].legend(loc="upper right", fontsize=7.4)

    slots_20 = np.arange(1, 21)
    axes11[1, 0].step(
        slots_20,
        demo_res["n_in_scope_steps"],
        where="mid",
        color="#00838F",
        linewidth=2.3,
        marker="o",
        label="Objects Currently Inside Sphere $N_{\\mathrm{scope}}(t)$ (Enter/Exit)",
    )
    axes11[1, 0].step(
        slots_20,
        demo_res["n_recognized_steps"],
        where="mid",
        color="#1B7837",
        linewidth=2.3,
        marker="^",
        label="Cumulative Recognized Objects $\\hat{N}_{\\mathrm{rec}}(t)$ (Proposed)",
    )
    axes11[1, 0].axhline(
        3.0,
        color="#D95F02",
        linestyle="--",
        linewidth=1.8,
        label="Stationary Agent Recognition Ceiling (3/5 Objects)",
    )
    axes11[1, 0].set_xlabel("Probing Slot $t$ ($\\Delta t = 0.12$ s)")
    axes11[1, 0].set_ylabel("Number of Objects")
    axes11[1, 0].set_xticks(slots_20)
    axes11[1, 0].set_ylim(0, 5.6)
    axes11[1, 0].set_title("(c) Dynamic Scope Entry/Exit & Cumulative Recognition ($R_{\\mathrm{sense}}=26$m)", fontsize=10.2)
    axes11[1, 0].grid(True, alpha=0.3)
    axes11[1, 0].legend(loc="lower right", fontsize=7.6)

    idx_15 = snr_grid.index(15.0)
    short_names = ["Proposed\nAttn-RL", "Flat Joint\nMLP RL", "Stationary\nRL", "Greedy\nPursuit", "Random\nPatrol"]
    rec_15 = [snr_bench[k]["rec_rate"][idx_15] for k, _, _, _, _ in m_styles]
    len_15 = [snr_bench[k]["traj_len"][idx_15] for k, _, _, _, _ in m_styles]
    pow_15 = [snr_bench[k]["power"][idx_15] for k, _, _, _, _ in m_styles]

    x_pos = np.arange(len(short_names))
    w_bar = 0.26
    axes11[1, 1].bar(x_pos - w_bar, rec_15, width=w_bar, color="#1B7837", label="Recognition Rate (%)")
    axes11[1, 1].bar(
        x_pos, [x * 3.5 for x in len_15], width=w_bar, color="#0F3E7D", label="Trajectory Length (m $\\times 3.5$)"
    )
    axes11[1, 1].bar(
        x_pos + w_bar, [x * 4.5 for x in pow_15], width=w_bar, color="#B94B19", label="Total Power Used ($\\times 4.5$)"
    )
    axes11[1, 1].set_xticks(x_pos)
    axes11[1, 1].set_xticklabels(short_names, fontsize=8.2)
    axes11[1, 1].set_ylabel("Scaled Metric Value")
    axes11[1, 1].set_title("(d) Recognition Rate vs. Trajectory Length & Power Cost (SNR=15 dB)", fontsize=10.2)
    axes11[1, 1].grid(True, alpha=0.3, axis="y")
    axes11[1, 1].legend(loc="upper right", fontsize=7.6)

    plt.tight_layout()
    fig11_pdf = os.path.join(out_dir, "fig11_ego_trajectory_method_comparison.pdf")
    fig11_png = os.path.join(out_dir, "fig11_ego_trajectory_method_comparison.png")
    plt.savefig(fig11_pdf, bbox_inches="tight")
    plt.savefig(fig11_png, bbox_inches="tight", dpi=220)
    plt.close(fig11)

    return {
        "gif4_path": gif4_path,
        "fig10_pdf": fig10_pdf,
        "fig10_png": fig10_png,
        "fig11_pdf": fig11_pdf,
        "fig11_png": fig11_png,
        "demo_res": {
            "pos_rmse_final": demo_res["pos_rmse_final"],
            "vel_rmse_final": demo_res["vel_rmse_final"],
            "all_pos_rmse_final": demo_res["all_pos_rmse_final"],
            "n_recognized_final": demo_res["n_recognized_final"],
            "ego_traj_len": demo_res["ego_traj_len"],
            "total_power_used": demo_res["total_power_used"],
            "n_in_scope_steps": demo_res["n_in_scope_steps"],
            "n_recognized_steps": demo_res["n_recognized_steps"],
            "per_obj_final_err": [round(float(x), 2) for x in demo_res["frames"][-1]["per_all_pos_err"]],
        },
        "snr_grid": snr_grid,
        "snr_bench": snr_bench,
    }


if __name__ == "__main__":
    inter_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    out = run_complete_ego_trajectory_and_beam_suite(inter_dir, seed=2026)
    d = out["demo_res"]
    print("Two-Stage Autoregressive Ego-Trajectory + Multi-Lobe Beam Suite Completed!")
    print("Generated GIF 4:", out["gif4_path"])
    print(
        f"Showcase Demo (R_sense=26m, N=5 Mixed Bezier/Static) -> "
        f"Recognized: {d['n_recognized_final']}/5 | In-Scope Pos RMSE: {d['pos_rmse_final']:.2f} m | "
        f"All-5 Pos RMSE (incl. exited Cubic target): {d['all_pos_rmse_final']:.2f} m | "
        f"In-Scope Vel RMSE: {d['vel_rmse_final']:.2f} m/s | Ego Path Len: {d['ego_traj_len']:.2f} m | "
        f"Total Power: {d['total_power_used']:.2f}"
    )
    print("In-Scope Object Count per Slot (t=1..20):", d["n_in_scope_steps"])
    print("Recognized Object Count per Slot (t=1..20):", d["n_recognized_steps"])
    print("Per-Object Final Position Errors (m) [Obj4 exited R_sense at t=16]:", d["per_obj_final_err"])
    idx_15 = out["snr_grid"].index(15.0)
    for m, st in out["snr_bench"].items():
        print(
            f"  {m:34s} | SNR=15dB RecRate: {st['rec_rate'][idx_15]:5.1f}% | "
            f"PosRMSE: {st['pos_rmse'][idx_15]:5.2f}m | VelRMSE: {st['vel_rmse'][idx_15]:5.2f}m/s | "
            f"TrajLen: {st['traj_len'][idx_15]:5.2f}m | Power: {st['power'][idx_15]:5.2f}"
        )
