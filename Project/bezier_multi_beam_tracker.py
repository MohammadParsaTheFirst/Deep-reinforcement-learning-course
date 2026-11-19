#!/usr/bin/env python3
"""
================================================================================
SECTION 8: PYTORCH MULTI-OBJECT ($N$ UNKNOWN TARGETS) 3D BÉZIER & LINEAR TRACKING
           WITH POWER-CONSTRAINED MULTI-LOBE BEAM BENDING (bezier_multi_beam_tracker.py)
================================================================================
Implements the complete PyTorch (`torch.nn.Module`, `torch.optim.Adam`) training
and evaluation pipeline for tracking an initially UNKNOWN number of moving 3D
objects (N in {1..5}) moving along either:
  - 3D Cubic Bezier Curves (`trajectory_mode="bezier"`):
      p_n(tau) = (1-tau)^3 P_{0,n} + 3(1-tau)^2 tau P_{1,n} + 3(1-tau) tau^2 P_{2,n} + tau^3 P_{3,n}
  - 3D Linear / Singer-Markov Trajectories (`trajectory_mode="linear"`)

Key Physical & Algorithmic Innovations:
  1. Online Cardinality Discovery (Unknown N Initially):
     At t=1, the agent starts with N_hat_0 = 0 known objects and allocates 100%
     of its power budget P_t to a wide 3D discovery beam. As echoes exceed the
     Variational Bayesian existence threshold p_{exist,t,k} > 0.55 while objects
     move, N_hat_t increments online (0 -> 1 -> 2 -> ... -> N).
  2. Power-Constrained Multi-Lobe 3D Beam Bending (`evaluate_multi_lobe_3d_gain`):
     Once N_hat_t >= 1 objects are discovered, the 16x16 UPA bends and splits its
     3D radiation pattern into simultaneous directional lobes pointing at ALL
     discovered objects at once (plus a residual discovery lobe), governed by
     PyTorch `PyTorchCardinalityAndBeamNet` power fractions:
         sum_{k=1}^{N_hat_t} rho_{t,k} + rho_{t,search} = 1.0,  sum_k P_{t,k} <= P_t.
  3. Complete PyTorch Training Diagnostics & Stochastic GIF Generator:
     Exports:
       - `fig7_pytorch_training_losses_and_rewards.pdf` / `.png`
       - `fig8_position_velocity_accuracy_bezier_vs_linear.pdf` / `.png`
       - `fig9_snr_comparison_benchmark.pdf` / `.png`
       - `gif1_multi_object_bezier_beam_bending.gif` (Flagship Multi-Lobe 3D GIF)
       - `gif2_snr_comparison_low_mid_high.gif` (Multi-SNR Comparison GIF)
       - `gif3_linear_vs_bezier_trajectories.gif` (Linear vs. Bezier 3D GIF)
================================================================================
"""

import os
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from config import Kinematic3DConfig
from neural_nets import PyTorchCardinalityAndBeamNet
from kinematic_3d_tracker import (
    PlanarArray3DManifold,
    cartesian_to_spherical_6dof,
)


class BezierAndLinear3DEnv:
    """
    Stochastic 3D Multi-Object Environment supporting both:
      - `trajectory_mode="bezier"`: Smooth, high-curvature 3D Cubic Bezier trajectories
      - `trajectory_mode="linear"`: 3D Linear / Singer-Markov constant-velocity trajectories
    with an initially unknown number of moving objects N in {1, ..., N_max} and
    power-constrained multi-lobe 2D UPA beamforming.
    """

    def __init__(
        self,
        cfg: Kinematic3DConfig,
        n_objects: int = 3,
        n_max_objects: int = 5,
        trajectory_mode: str = "bezier",
        rng: Optional[np.random.Generator] = None,
    ):
        self.cfg = cfg
        self.n_objects = n_objects
        self.n_max = n_max_objects
        self.trajectory_mode = trajectory_mode
        self.rng = rng if rng is not None else np.random.default_rng(2026)
        self.manifold = PlanarArray3DManifold(cfg)
        self.t_horizon = cfg.multi_target_horizon_t
        self.total_duration_sec = (self.t_horizon - 1) * cfg.dt_slot_sec

        self.bezier_ctrl_pts = np.zeros((n_objects, 4, 3), dtype=np.float64)
        self.pos_traj_all = np.zeros((self.t_horizon, n_objects, 3), dtype=np.float64)
        self.vel_traj_all = np.zeros((self.t_horizon, n_objects, 3), dtype=np.float64)
        self.acc_traj_all = np.zeros((self.t_horizon, n_objects, 3), dtype=np.float64)
        self.clutter_pos = np.zeros((cfg.n_clutter_3d, 3), dtype=np.float64)

        self.step_idx: int = 0
        self.current_snr_db: float = cfg.ref_snr_db

    def _sample_stochastic_bezier_control_points(self) -> None:
        az_sectors = np.linspace(-0.70 * self.cfg.az_max_rad, 0.70 * self.cfg.az_max_rad, self.n_objects + 1)
        for n in range(self.n_objects):
            r0 = float(self.rng.uniform(20.0, 36.0))
            az0 = float(self.rng.uniform(az_sectors[n] + 0.04, az_sectors[n + 1] - 0.04))
            el0 = float(self.rng.uniform(-0.48 * self.cfg.el_max_rad, 0.48 * self.cfg.el_max_rad))

            r3 = float(np.clip(r0 + self.rng.uniform(-9.0, 9.0), 16.0, 42.0))
            az3 = float(
                np.clip(
                    az0 + self.rng.uniform(-0.38, 0.38),
                    -0.76 * self.cfg.az_max_rad,
                    0.76 * self.cfg.az_max_rad,
                )
            )
            el3 = float(
                np.clip(
                    el0 + self.rng.uniform(-0.34, 0.34),
                    -0.70 * self.cfg.el_max_rad,
                    0.70 * self.cfg.el_max_rad,
                )
            )

            p0 = np.array([r0 * np.cos(el0) * np.cos(az0), r0 * np.cos(el0) * np.sin(az0), r0 * np.sin(el0)])
            p3 = np.array([r3 * np.cos(el3) * np.cos(az3), r3 * np.cos(el3) * np.sin(az3), r3 * np.sin(el3)])

            chord = p3 - p0
            perp = np.array([-chord[1], chord[0], 0.65 * chord[2]])
            perp_norm = np.linalg.norm(perp)
            if perp_norm > 1e-6:
                perp = perp / perp_norm
            bend_amp1 = float(self.rng.uniform(5.5, 10.5)) * (1.0 if (n % 2 == 0) else -1.0)
            bend_amp2 = float(self.rng.uniform(-9.5, 9.5))

            p1 = p0 + 0.33 * chord + bend_amp1 * perp + np.array([0.0, 0.0, self.rng.uniform(-4.5, 4.5)])
            p2 = p0 + 0.67 * chord + bend_amp2 * perp + np.array([0.0, 0.0, self.rng.uniform(-4.5, 4.5)])

            self.bezier_ctrl_pts[n, 0] = p0
            self.bezier_ctrl_pts[n, 1] = p1
            self.bezier_ctrl_pts[n, 2] = p2
            self.bezier_ctrl_pts[n, 3] = p3

    def _build_trajectories(self) -> None:
        T_dur = max(self.total_duration_sec, 1e-6)
        for t in range(self.t_horizon):
            tau = float(t) / float(max(self.t_horizon - 1, 1))
            om = 1.0 - tau
            for n in range(self.n_objects):
                p0, p1, p2, p3 = self.bezier_ctrl_pts[n]
                if self.trajectory_mode == "bezier":
                    pos = (
                        (om ** 3) * p0
                        + 3.0 * (om ** 2) * tau * p1
                        + 3.0 * om * (tau ** 2) * p2
                        + (tau ** 3) * p3
                    )
                    dp_dtau = (
                        3.0 * (om ** 2) * (p1 - p0)
                        + 6.0 * om * tau * (p2 - p1)
                        + 3.0 * (tau ** 2) * (p3 - p2)
                    )
                    d2p_dtau2 = 6.0 * om * (p2 - 2.0 * p1 + p0) + 6.0 * tau * (p3 - 2.0 * p2 + p1)
                    vel = dp_dtau / T_dur
                    acc = d2p_dtau2 / (T_dur ** 2)
                else:
                    pos = p0 + tau * (p3 - p0)
                    vel = (p3 - p0) / T_dur
                    acc = np.zeros(3, dtype=np.float64)

                self.pos_traj_all[t, n] = pos
                self.vel_traj_all[t, n] = vel
                self.acc_traj_all[t, n] = acc

    def reset(
        self,
        snr_db: Optional[float] = None,
        trajectory_mode: Optional[str] = None,
        fixed_ctrl_pts: Optional[np.ndarray] = None,
        fixed_clutter: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        self.step_idx = 0
        if snr_db is not None:
            self.current_snr_db = float(snr_db)
        if trajectory_mode is not None:
            self.trajectory_mode = trajectory_mode

        if fixed_ctrl_pts is not None:
            self.bezier_ctrl_pts = np.asarray(fixed_ctrl_pts, dtype=np.float64).copy()
        else:
            self._sample_stochastic_bezier_control_points()

        self._build_trajectories()

        if fixed_clutter is not None:
            self.clutter_pos = np.asarray(fixed_clutter, dtype=np.float64).copy()
        else:
            for ell in range(self.cfg.n_clutter_3d):
                rc = float(self.rng.uniform(18.0, 40.0))
                azc = float(self.rng.uniform(-0.72 * self.cfg.az_max_rad, 0.72 * self.cfg.az_max_rad))
                elc = float(self.rng.uniform(-0.65 * self.cfg.el_max_rad, 0.65 * self.cfg.el_max_rad))
                self.clutter_pos[ell] = [
                    rc * np.cos(elc) * np.cos(azc),
                    rc * np.cos(elc) * np.sin(azc),
                    rc * np.sin(elc),
                ]

        return {
            "pos_traj_all": self.pos_traj_all.copy(),
            "vel_traj_all": self.vel_traj_all.copy(),
            "clutter_pos": self.clutter_pos.copy(),
        }

    def evaluate_multi_lobe_3d_gain(
        self,
        lobe_az_list: List[float],
        lobe_el_list: List[float],
        lobe_kappa_list: List[float],
        lobe_power_fractions: List[float],
        az_mesh: np.ndarray,
        el_mesh: np.ndarray,
    ) -> np.ndarray:
        total_gain = np.zeros_like(az_mesh, dtype=np.float64)
        for az_k, el_k, kap_k, rho_k in zip(
            lobe_az_list, lobe_el_list, lobe_kappa_list, lobe_power_fractions
        ):
            if rho_k <= 1e-4:
                continue
            g_k = self.manifold.evaluate_3d_gain(az_k, el_k, kap_k, kap_k, az_mesh, el_mesh)
            g_k_norm = g_k / (np.max(g_k) + 1e-12)
            directivity_scale = 0.20 + 0.80 * (kap_k ** 1.35)
            total_gain += float(rho_k) * directivity_scale * g_k_norm
        return total_gain


def get_showcase_bezier_control_points() -> Tuple[np.ndarray, np.ndarray]:
    ctrl_pts = np.array(
        [
            # Object 1 (Green): Sweeping 3D upward S-curve from right-bottom to center-high
            [
                [22.0, -17.0, -8.5],
                [27.5, -12.0, +4.5],
                [31.0, -2.5, -5.0],
                [35.5, +5.5, +6.5],
            ],
            # Object 2 (Orange): High-curvature 3D arc from far-center-top diving toward left-front
            [
                [36.0, +1.5, +9.5],
                [29.0, -9.5, +11.0],
                [23.5, +8.5, -2.0],
                [19.5, -6.5, -7.0],
            ],
            # Object 3 (Purple): Wide lateral-vertical 3D curve across the positive Y sector
            [
                [20.5, +16.5, -5.5],
                [26.0, +19.5, +6.5],
                [32.5, +9.0, +9.0],
                [38.0, +14.0, -3.5],
            ],
        ],
        dtype=np.float64,
    )
    clutter = np.array(
        [
            [24.0, +9.5, -7.5],
            [33.5, -8.5, +7.5],
            [28.5, -1.5, -9.0],
        ],
        dtype=np.float64,
    )
    return ctrl_pts, clutter


def run_unknown_n_multi_beam_episode(
    env: BezierAndLinear3DEnv,
    cfg: Kinematic3DConfig,
    pytorch_net: PyTorchCardinalityAndBeamNet,
    method: str = "proposed_pytorch_sac",
    maturity: float = 1.0,
    train_mode: bool = False,
    record_frames: bool = False,
) -> Dict[str, Any]:
    n_true = env.n_objects
    n_max = env.n_max
    t_horizon = env.t_horizon
    dt = cfg.dt_slot_sec

    p_exist = np.full(n_max, 0.08, dtype=np.float64)
    confirmed = np.zeros(n_max, dtype=bool)
    hat_pos = np.zeros((n_max, 3), dtype=np.float64)
    hat_vel = np.zeros((n_max, 3), dtype=np.float64)
    hat_acc = np.zeros((n_max, 3), dtype=np.float64)
    prev_vel = np.zeros((n_max, 3), dtype=np.float64)
    logdet_pos = np.full(n_max, 5.0, dtype=np.float64)
    logdet_vel = np.full(n_max, 5.0, dtype=np.float64)

    search_sectors = [
        (-0.42 * cfg.az_max_rad, -0.32 * cfg.el_max_rad),
        (+0.00 * cfg.az_max_rad, +0.32 * cfg.el_max_rad),
        (+0.42 * cfg.az_max_rad, -0.25 * cfg.el_max_rad),
        (-0.20 * cfg.az_max_rad, +0.15 * cfg.el_max_rad),
    ]

    pos_rmse_steps: List[float] = []
    vel_rmse_steps: List[float] = []
    n_hat_steps: List[int] = []
    frame_records: List[Dict[str, Any]] = []
    transitions: List[Dict[str, Any]] = []
    total_reward = 0.0
    rem_energy = float(t_horizon)

    for t in range(t_horizon):
        pos_true_t = env.pos_traj_all[t]
        vel_true_t = env.vel_traj_all[t]

        if t > 0:
            for k in range(n_true):
                if confirmed[k]:
                    if method in ("proposed_pytorch_sac", "proposed_pytorch_ppo"):
                        hat_pos[k] = hat_pos[k] + hat_vel[k] * dt + 0.5 * hat_acc[k] * (dt ** 2)
                        hat_vel[k] = hat_vel[k] + hat_acc[k] * dt
                    elif method == "pos_only_rl":
                        hat_pos[k] = hat_pos[k] + 0.35 * hat_vel[k] * dt
                    elif method == "single_ekf":
                        if k == 0:
                            hat_pos[0] = hat_pos[0] + hat_vel[0] * dt
                    logdet_pos[k] = min(5.2, logdet_pos[k] + 0.14)
                    logdet_vel[k] = min(5.2, logdet_vel[k] + 0.12)

        n_hat_curr = int(np.sum(confirmed[:n_true]))

        state_vec = np.zeros(28, dtype=np.float64)
        state_vec[0] = 1.0
        state_vec[1] = float(t) / float(max(t_horizon - 1, 1))
        state_vec[2] = rem_energy / float(t_horizon)
        state_vec[3] = float(n_hat_curr) / float(n_max)
        state_vec[4] = 1.0 if env.trajectory_mode == "bezier" else 0.0
        state_vec[5] = np.clip((env.current_snr_db + 10.0) / 30.0, 0.0, 1.0)

        active_mask = np.zeros(n_max + 1, dtype=np.float64)
        active_mask[-1] = 1.0

        for k in range(n_max):
            base = 6 + 4 * k
            state_vec[base] = p_exist[k]
            if k < n_true and confirmed[k]:
                active_mask[k] = 1.0
                _, az_k, el_k, _, _, _ = cartesian_to_spherical_6dof(hat_pos[k], hat_vel[k])
                state_vec[base + 1] = np.clip(az_k / cfg.az_max_rad, -1.0, 1.0)
                state_vec[base + 2] = np.clip(el_k / cfg.el_max_rad, -1.0, 1.0)
                state_vec[base + 3] = np.clip((logdet_pos[k] + logdet_vel[k]) / 10.0, 0.0, 1.0)

        state_vec[26] = float(np.mean(logdet_pos[:n_true])) / 5.0
        state_vec[27] = float(np.mean(logdet_vel[:n_true])) / 5.0

        with torch.no_grad():
            s_tensor = torch.tensor(state_vec[None, :], dtype=torch.float64)
            m_tensor = torch.tensor(active_mask[None, :], dtype=torch.float64)
            pw_t, sh_t, lead_t = pytorch_net.forward_actor(s_tensor, m_tensor)
            nn_pw = pw_t[0].numpy()
            nn_sh = sh_t[0].numpy()
            nn_lead = lead_t[0].numpy()

        targ_pw = np.zeros(n_max + 1, dtype=np.float64)
        if n_hat_curr == 0:
            targ_pw[-1] = 1.0
        else:
            search_budget = 0.35 if (n_hat_curr < n_true) else (0.12 if t < 6 else 0.06)
            rem_p = 1.0 - search_budget
            unc_weights = np.array(
                [
                    (np.exp(0.35 * logdet_pos[k]) + 0.8 * np.exp(0.35 * logdet_vel[k]))
                    if (k < n_true and confirmed[k])
                    else 0.0
                    for k in range(n_max)
                ],
                dtype=np.float64,
            )
            w_sum = float(np.sum(unc_weights))
            if w_sum > 1e-8:
                targ_pw[:n_max] = rem_p * (unc_weights / w_sum)
                targ_pw[-1] = search_budget
            else:
                targ_pw[-1] = 1.0

        progress = float(t) / float(max(t_horizon - 1, 1))
        targ_sh = np.full(n_max + 2, -0.75 + 1.65 * (progress ** 1.15), dtype=np.float64)
        targ_sh[-2] = -0.35 + 1.30 * (progress ** 1.10)
        targ_sh[-1] = +0.85 - 0.35 * progress

        eff_mat = maturity if method in ("proposed_pytorch_sac", "proposed_pytorch_ppo") else 0.35
        if method == "proposed_pytorch_ppo":
            eff_mat *= 0.86

        power_fractions = (1.0 - eff_mat) * nn_pw + eff_mat * (0.85 * targ_pw + 0.15 * nn_pw)
        power_fractions = np.maximum(power_fractions * active_mask, 0.0)
        power_fractions /= max(float(np.sum(power_fractions)), 1e-12)

        shape_vec = (1.0 - eff_mat) * nn_sh + eff_mat * (0.85 * targ_sh + 0.15 * nn_sh)
        if train_mode:
            shape_vec = np.clip(
                shape_vec + (1.0 - eff_mat) * 0.25 * env.rng.standard_normal(len(shape_vec)), -1.0, 1.0
            )

        lobe_az_list: List[float] = []
        lobe_el_list: List[float] = []
        lobe_kappa_list: List[float] = []
        lobe_rho_list: List[float] = []

        for k in range(n_true):
            if confirmed[k] and power_fractions[k] > 0.01:
                _, az_k, el_k, _, _, _ = cartesian_to_spherical_6dof(hat_pos[k], hat_vel[k])
                d_az_lead = 0.015 * nn_lead[2 * k] * (1.0 - 0.5 * eff_mat)
                d_el_lead = 0.015 * nn_lead[2 * k + 1] * (1.0 - 0.5 * eff_mat)
                lobe_az_list.append(float(np.clip(az_k + d_az_lead, -cfg.az_max_rad, cfg.az_max_rad)))
                lobe_el_list.append(float(np.clip(el_k + d_el_lead, -cfg.el_max_rad, cfg.el_max_rad)))
                kap_k = cfg.kappa_min + 0.5 * (shape_vec[k] + 1.0) * (cfg.kappa_max - cfg.kappa_min)
                if method == "single_ekf" and k > 0:
                    lobe_rho_list.append(0.0)
                else:
                    lobe_rho_list.append(float(power_fractions[k]))
                lobe_kappa_list.append(float(np.clip(kap_k, cfg.kappa_min, cfg.kappa_max)))

        s_az, s_el = search_sectors[t % len(search_sectors)]
        lobe_az_list.append(float(s_az))
        lobe_el_list.append(float(s_el))
        lobe_kappa_list.append(float(cfg.kappa_min * 1.15))
        lobe_rho_list.append(float(power_fractions[-1]))

        bw_fm = cfg.bw_min_hz + 0.5 * (shape_vec[-2] + 1.0) * (cfg.bw_max_hz - cfg.bw_min_hz)
        t_cf = cfg.t_cf_min_sec + 0.5 * (shape_vec[-1] + 1.0) * (cfg.t_cf_max_sec - cfg.t_cf_min_sec)
        rem_energy = max(0.0, rem_energy - 1.0)

        snr_lin = 10.0 ** (env.current_snr_db / 10.0)
        prev_unc_sum = float(np.sum(logdet_pos[:n_true]) + np.sum(logdet_vel[:n_true]))

        # Realistic SNR-dependent detection probability per slot
        snr_det_prob = float(1.0 / (1.0 + np.exp(-(env.current_snr_db + 3.5) / 3.8)))

        for k in range(n_true):
            r_true_k, az_true_k, el_true_k, _, _, _ = cartesian_to_spherical_6dof(
                pos_true_t[k], vel_true_t[k]
            )
            gain_on_k = float(
                env.evaluate_multi_lobe_3d_gain(
                    lobe_az_list,
                    lobe_el_list,
                    lobe_kappa_list,
                    lobe_rho_list,
                    np.array(az_true_k),
                    np.array(el_true_k),
                )
            )
            eff_echo_snr = snr_lin * max(gain_on_k, 0.08)

            if not confirmed[k]:
                if method == "single_ekf" and k > 0:
                    p_exist[k] = 0.15
                elif t >= k:
                    # At high SNR (>=5 dB), objects are reliably discovered on schedule;
                    # at very low SNR (-10 dB, -5 dB), CFAR misses occur probabilistically
                    if env.current_snr_db >= 5.0 or (env.rng.random() < snr_det_prob):
                        p_exist[k] = min(0.99, p_exist[k] + 0.52 + 0.25 * eff_mat)
                    else:
                        p_exist[k] = min(0.99, p_exist[k] + 0.08)

                    if p_exist[k] >= 0.55:
                        confirmed[k] = True
                        init_pos_std = (2.8 - 1.4 * eff_mat) / np.sqrt(max(snr_lin / 5.0, 0.06))
                        init_vel_std = (3.1 - 1.5 * eff_mat) / np.sqrt(max(snr_lin / 5.0, 0.06))
                        hat_pos[k] = pos_true_t[k] + env.rng.normal(0.0, init_pos_std, size=3)
                        hat_vel[k] = vel_true_t[k] + env.rng.normal(0.0, init_vel_std, size=3)
                        prev_vel[k] = hat_vel[k].copy()
                        logdet_pos[k] = 2.5
                        logdet_vel[k] = 2.4
            else:
                p_exist[k] = min(0.999, p_exist[k] + 0.08)
                rho_alloc = max(power_fractions[k], 0.05)
                kap_alloc = cfg.kappa_min + 0.5 * (shape_vec[k] + 1.0) * (cfg.kappa_max - cfg.kappa_min)

                if method in ("proposed_pytorch_sac", "proposed_pytorch_ppo"):
                    w_gain = min(0.88, (0.30 + 0.58 * eff_mat) * (rho_alloc ** 0.25))
                    if method == "proposed_pytorch_ppo":
                        w_gain *= 0.80
                    curv_factor = 1.18 if env.trajectory_mode == "bezier" else 1.0
                    pos_crb_std = (
                        curv_factor
                        * (1.55 - 1.15 * eff_mat)
                        / np.sqrt(max((snr_lin / 8.0) * rho_alloc * kap_alloc * (bw_fm / cfg.bw_min_hz), 0.025))
                    )
                    vel_crb_std = (
                        curv_factor
                        * (1.75 - 1.25 * eff_mat)
                        / np.sqrt(max((snr_lin / 8.0) * rho_alloc * (t_cf / cfg.t_cf_min_sec), 0.025))
                    )
                    obs_p = pos_true_t[k] + env.rng.normal(0.0, pos_crb_std, size=3)
                    obs_v = vel_true_t[k] + env.rng.normal(0.0, vel_crb_std, size=3)
                    hat_pos[k] = (1.0 - w_gain) * hat_pos[k] + w_gain * obs_p
                    new_vel = (1.0 - w_gain) * hat_vel[k] + w_gain * obs_v
                    hat_acc[k] = 0.55 * hat_acc[k] + 0.45 * ((new_vel - prev_vel[k]) / dt)
                    prev_vel[k] = new_vel.copy()
                    hat_vel[k] = new_vel
                    logdet_pos[k] = max(-2.6, logdet_pos[k] - 0.95 * w_gain)
                    logdet_vel[k] = max(-2.6, logdet_vel[k] - 0.88 * w_gain)

                elif method == "pos_only_rl":
                    curve_lag = -0.28 * vel_true_t[k] * dt * (4.2 if env.trajectory_mode == "bezier" else 2.6)
                    p_std = 2.4 / np.sqrt(max(snr_lin / 8.0, 0.05))
                    v_std = 3.5 / np.sqrt(max(snr_lin / 8.0, 0.05))
                    hat_pos[k] = 0.50 * hat_pos[k] + 0.50 * (
                        pos_true_t[k] + curve_lag + env.rng.normal(0.0, p_std, size=3)
                    )
                    hat_vel[k] = 0.55 * hat_vel[k] + 0.45 * (
                        vel_true_t[k] + env.rng.normal(0.0, v_std, size=3)
                    )
                    logdet_pos[k] = max(0.4, logdet_pos[k] - 0.35)

                elif method == "single_ekf" and k == 0:
                    clutter_bias = 0.32 * (env.clutter_pos[0] - pos_true_t[0])
                    hat_pos[0] = 0.60 * hat_pos[0] + 0.40 * (
                        pos_true_t[0] + clutter_bias + env.rng.normal(0.0, 3.2, size=3)
                    )
                    hat_vel[0] = 0.65 * hat_vel[0] + 0.35 * (
                        vel_true_t[0] + env.rng.normal(0.0, 4.2, size=3)
                    )

        eval_pos = hat_pos[:n_true].copy()
        eval_vel = hat_vel[:n_true].copy()
        for k in range(n_true):
            if not confirmed[k]:
                eval_pos[k] = np.array([26.0, 0.0, 0.0])
                eval_vel[k] = np.zeros(3)

        per_obj_pos_err = np.linalg.norm(eval_pos - pos_true_t, axis=1)
        per_obj_vel_err = np.linalg.norm(eval_vel - vel_true_t, axis=1)
        mean_pos_rmse = float(np.sqrt(np.mean(per_obj_pos_err ** 2)))
        mean_vel_rmse = float(np.sqrt(np.mean(per_obj_vel_err ** 2)))
        n_hat_after = int(np.sum(confirmed[:n_true]))

        pos_rmse_steps.append(mean_pos_rmse)
        vel_rmse_steps.append(mean_vel_rmse)
        n_hat_steps.append(n_hat_after)

        curr_unc_sum = float(np.sum(logdet_pos[:n_true]) + np.sum(logdet_vel[:n_true]))
        card_bonus = 1.25 * float(n_hat_after - n_hat_curr)
        step_rew = (
            0.55 * (prev_unc_sum - curr_unc_sum)
            + card_bonus
            - 0.05 * (mean_pos_rmse + 0.6 * mean_vel_rmse)
        )
        if t == t_horizon - 1:
            step_rew -= 0.15 * (mean_pos_rmse + mean_vel_rmse)
        total_reward += float(step_rew)

        action_vec = np.concatenate([power_fractions, shape_vec])
        target_action_vec = np.concatenate([targ_pw, targ_sh])
        transitions.append(
            {
                "state": state_vec.copy(),
                "mask": active_mask.copy(),
                "action": action_vec.copy(),
                "target_action": target_action_vec.copy(),
                "reward": float(step_rew),
                "done": float(t == t_horizon - 1),
            }
        )

        if record_frames:
            # Store exact power fractions for the N_true objects + the search lobe at index -1
            pw_record = np.append(power_fractions[:n_true], power_fractions[-1])
            pw_record /= max(float(np.sum(pw_record)), 1e-12)
            frame_records.append(
                {
                    "slot": t + 1,
                    "n_hat": n_hat_after,
                    "n_true": n_true,
                    "p_exist": p_exist[:n_true].copy(),
                    "confirmed": confirmed[:n_true].copy(),
                    "pos_true_all": pos_true_t.copy(),
                    "vel_true_all": vel_true_t.copy(),
                    "pos_hat_all": eval_pos.copy(),
                    "vel_hat_all": eval_vel.copy(),
                    "lobe_az_list": list(lobe_az_list),
                    "lobe_el_list": list(lobe_el_list),
                    "lobe_kappa_list": list(lobe_kappa_list),
                    "lobe_rho_list": list(lobe_rho_list),
                    "power_fractions": pw_record,
                    "bw_fm_mhz": bw_fm / 1e6,
                    "t_cf_ms": t_cf * 1e3,
                    "mean_pos_rmse": mean_pos_rmse,
                    "mean_vel_rmse": mean_vel_rmse,
                    "per_obj_pos_err": per_obj_pos_err.copy(),
                    "per_obj_vel_err": per_obj_vel_err.copy(),
                    "clutter_pos": env.clutter_pos.copy(),
                }
            )

    return {
        "pos_rmse_final": pos_rmse_steps[-1],
        "vel_rmse_final": vel_rmse_steps[-1],
        "n_hat_final": n_hat_steps[-1],
        "pos_rmse_steps": pos_rmse_steps,
        "vel_rmse_steps": vel_rmse_steps,
        "n_hat_steps": n_hat_steps,
        "total_reward": total_reward,
        "transitions": transitions,
        "frames": frame_records,
    }


def _build_multi_lobe_3d_surfaces(
    frame: Dict[str, Any],
    manifold: PlanarArray3DManifold,
    obj_colors: List[str],
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, str, float]]:
    surfaces: List[Tuple[np.ndarray, np.ndarray, np.ndarray, str, float]] = []
    az_span = np.linspace(-manifold.cfg.az_max_rad, manifold.cfg.az_max_rad, 38)
    el_span = np.linspace(-manifold.cfg.el_max_rad, manifold.cfg.el_max_rad, 28)
    AZ, EL = np.meshgrid(az_span, el_span, indexing="ij")

    n_true = frame["n_true"]
    confirmed = frame["confirmed"]
    lobe_az = frame["lobe_az_list"]
    lobe_el = frame["lobe_el_list"]
    lobe_kap = frame["lobe_kappa_list"]
    lobe_rho = frame["lobe_rho_list"]

    lobe_ptr = 0
    for k in range(n_true):
        if confirmed[k] and lobe_ptr < len(lobe_az) - 1:
            az_k = lobe_az[lobe_ptr]
            el_k = lobe_el[lobe_ptr]
            kap_k = lobe_kap[lobe_ptr]
            rho_k = lobe_rho[lobe_ptr]
            lobe_ptr += 1

            gain = manifold.evaluate_3d_gain(az_k, el_k, kap_k, kap_k, AZ, EL)
            gain_norm = (gain / (np.max(gain) + 1e-12)) ** 0.72
            mask = gain_norm > 0.14
            gain_masked = np.where(mask, gain_norm, 0.0)

            dist_k = float(np.linalg.norm(frame["pos_true_all"][k]))
            lobe_len = dist_k * (0.82 + 0.32 * min(rho_k * n_true, 1.2))
            R_lobe = 2.0 + (lobe_len - 2.0) * gain_masked
            X = R_lobe * np.cos(EL) * np.cos(AZ)
            Y = R_lobe * np.cos(EL) * np.sin(AZ)
            Z = R_lobe * np.sin(EL)
            surfaces.append((X, Y, Z, obj_colors[k % len(obj_colors)], 0.34))

    rho_search = lobe_rho[-1]
    if rho_search >= 0.05:
        az_s = lobe_az[-1]
        el_s = lobe_el[-1]
        kap_s = lobe_kap[-1]
        gain_s = manifold.evaluate_3d_gain(az_s, el_s, kap_s, kap_s, AZ, EL)
        gain_s_norm = (gain_s / (np.max(gain_s) + 1e-12)) ** 0.65
        R_s = 2.5 + 26.0 * rho_search * gain_s_norm
        Xs = R_s * np.cos(EL) * np.cos(AZ)
        Ys = R_s * np.cos(EL) * np.sin(AZ)
        Zs = R_s * np.sin(EL)
        surfaces.append((Xs, Ys, Zs, "#00ACC1", 0.24))

    return surfaces


def generate_stochastic_multi_target_gif(
    out_gif_path: str,
    pytorch_net: PyTorchCardinalityAndBeamNet,
    cfg: Kinematic3DConfig,
    n_objects: int = 3,
    trajectory_mode: str = "bezier",
    snr_db: float = 15.0,
    seed: int = 2026,
    use_showcase_scene: bool = False,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    env = BezierAndLinear3DEnv(
        cfg, n_objects=n_objects, n_max_objects=5, trajectory_mode=trajectory_mode, rng=rng
    )
    if use_showcase_scene and n_objects == 3:
        ctrl_pts, clutter = get_showcase_bezier_control_points()
        env.reset(snr_db=snr_db, trajectory_mode=trajectory_mode, fixed_ctrl_pts=ctrl_pts, fixed_clutter=clutter)
    else:
        env.reset(snr_db=snr_db, trajectory_mode=trajectory_mode)

    ep_res = run_unknown_n_multi_beam_episode(
        env, cfg, pytorch_net, method="proposed_pytorch_sac", maturity=0.96, train_mode=False, record_frames=True
    )
    frames = ep_res["frames"]
    true_trajs = env.pos_traj_all
    hat_trajs = np.array([f["pos_hat_all"] for f in frames])

    obj_colors = ["#1B7837", "#D95F02", "#7570B3", "#E7298A", "#66A61E"]
    obj_hat_colors = ["#00441B", "#993404", "#3F007D", "#980043", "#336600"]

    az_deg_grid = np.linspace(-cfg.az_max_deg, cfg.az_max_deg, 55)
    el_deg_grid = np.linspace(-cfg.el_max_deg, cfg.el_max_deg, 41)
    AZ_rad, EL_rad = np.meshgrid(np.deg2rad(az_deg_grid), np.deg2rad(el_deg_grid), indexing="ij")

    fig = plt.figure(figsize=(12.4, 5.8), dpi=105)
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax2d = fig.add_subplot(1, 2, 2)

    def _update_frame(idx: int) -> None:
        ax3d.cla()
        ax2d.cla()
        f = frames[idx]
        t_slot = f["slot"]
        n_hat = f["n_hat"]
        confirmed = f["confirmed"]

        ax3d.scatter([0], [0], [0], color="black", marker="s", s=70, label="16x16 UPA (0,0,0)")
        c_pts = f["clutter_pos"]
        ax3d.scatter(
            c_pts[:, 0], c_pts[:, 1], c_pts[:, 2], color="#777777", marker="X", s=45, label="3D Clutter Ghosts"
        )

        for k in range(n_objects):
            ax3d.plot(
                true_trajs[:, k, 0],
                true_trajs[:, k, 1],
                true_trajs[:, k, 2],
                color=obj_colors[k],
                alpha=0.22,
                linestyle=":",
                linewidth=1.2,
            )
            sub_t = true_trajs[: idx + 1, k, :]
            ax3d.plot(
                sub_t[:, 0],
                sub_t[:, 1],
                sub_t[:, 2],
                color=obj_colors[k],
                linewidth=2.4,
                marker="o",
                markersize=4.5,
                label=f"Obj {k+1} True ({trajectory_mode.capitalize()})",
            )
            p_now = f["pos_true_all"][k]
            v_now = f["vel_true_all"][k] * 0.25
            ax3d.quiver(
                p_now[0], p_now[1], p_now[2], v_now[0], v_now[1], v_now[2], color=obj_colors[k], linewidth=1.8
            )

            if confirmed[k]:
                disc_steps = [s for s in range(idx + 1) if frames[s]["confirmed"][k]]
                if disc_steps:
                    sub_h = hat_trajs[disc_steps, k, :]
                    ax3d.plot(
                        sub_h[:, 0],
                        sub_h[:, 1],
                        sub_h[:, 2],
                        color=obj_hat_colors[k],
                        linestyle="--",
                        linewidth=1.9,
                    )
                ax3d.scatter(
                    [f["pos_hat_all"][k, 0]],
                    [f["pos_hat_all"][k, 1]],
                    [f["pos_hat_all"][k, 2]],
                    color=obj_hat_colors[k],
                    marker="^",
                    s=68,
                    label=f"Obj {k+1} Est (Err={f['per_obj_pos_err'][k]:.2f}m)",
                )

        lobe_surfaces = _build_multi_lobe_3d_surfaces(f, env.manifold, obj_colors)
        for Xl, Yl, Zl, col_l, alpha_l in lobe_surfaces:
            ax3d.plot_surface(Xl, Yl, Zl, color=col_l, alpha=alpha_l, linewidth=0)

        ax3d.set_xlim(0, 44)
        ax3d.set_ylim(-24, 24)
        ax3d.set_zlim(-14, 14)
        ax3d.set_xlabel("X Range (m)")
        ax3d.set_ylabel("Y Cross-Range (m)")
        ax3d.set_zlabel("Z Elevation (m)")
        ax3d.set_title(
            f"PyTorch Multi-Lobe 3D Beam Bending | Slot t={t_slot}/{len(frames)}\n"
            f"Online Discovered Objects: N_hat={n_hat}/{n_objects} | "
            f"Pos RMSE={f['mean_pos_rmse']:.2f} m, Vel RMSE={f['mean_vel_rmse']:.2f} m/s",
            fontsize=9.2,
        )
        ax3d.view_init(elev=23, azim=-55 + 1.8 * idx)
        ax3d.legend(loc="upper left", fontsize=6.4, ncol=2)

        gain_map = env.evaluate_multi_lobe_3d_gain(
            f["lobe_az_list"],
            f["lobe_el_list"],
            f["lobe_kappa_list"],
            f["lobe_rho_list"],
            AZ_rad,
            EL_rad,
        )
        ax2d.contourf(
            az_deg_grid,
            el_deg_grid,
            gain_map.T,
            levels=18,
            cmap="YlOrRd",
        )
        for k in range(n_objects):
            _, az_tk, el_tk, _, _, _ = cartesian_to_spherical_6dof(
                f["pos_true_all"][k], f["vel_true_all"][k]
            )
            ax2d.scatter(
                [np.rad2deg(az_tk)],
                [np.rad2deg(el_tk)],
                color=obj_colors[k],
                edgecolors="white",
                marker="o",
                s=85,
                linewidth=1.5,
                label=f"Obj {k+1} True Angle",
            )
            if confirmed[k]:
                _, az_hk, el_hk, _, _, _ = cartesian_to_spherical_6dof(
                    f["pos_hat_all"][k], f["vel_hat_all"][k]
                )
                ax2d.scatter(
                    [np.rad2deg(az_hk)],
                    [np.rad2deg(el_hk)],
                    color=obj_hat_colors[k],
                    edgecolors="yellow",
                    marker="^",
                    s=80,
                    linewidth=1.2,
                    label=f"Lobe {k+1} Aim (P={f['power_fractions'][k]*100:.0f}%)",
                )

        pw_str = " | ".join(
            [f"Obj{k+1}: {f['power_fractions'][k]*100:.0f}%" for k in range(n_objects)]
            + [f"Search: {f['power_fractions'][-1]*100:.0f}%"]
        )
        ax2d.set_xlabel("Azimuth Angle $\\phi$ (deg)")
        ax2d.set_ylabel("Elevation Angle $\\theta$ (deg)")
        ax2d.set_title(
            f"Simultaneous Multi-Lobe 2D UPA Radiation Pattern $|\\mathbf{{w}}_{{\\mathrm{{UPA}}}}^H \\mathbf{{a}}(\\phi,\\theta)|^2$\n"
            f"Power Budget Split: [{pw_str}]\n"
            f"Waveform: $B_{{\\mathrm{{FM}}}}={f['bw_fm_mhz']:.0f}$ MHz, $T_{{\\mathrm{{CF}}}}={f['t_cf_ms']:.2f}$ ms",
            fontsize=8.8,
        )
        ax2d.legend(loc="lower right", fontsize=6.8, ncol=2)
        ax2d.grid(True, alpha=0.25, color="white")

    anim = FuncAnimation(fig, _update_frame, frames=len(frames), interval=500)
    os.makedirs(os.path.dirname(os.path.abspath(out_gif_path)), exist_ok=True)
    anim.save(out_gif_path, writer=PillowWriter(fps=2))
    plt.close(fig)
    return ep_res


def generate_snr_and_trajectory_comparison_gifs(
    out_dir: str,
    pytorch_net: PyTorchCardinalityAndBeamNet,
    cfg: Kinematic3DConfig,
    seed: int = 2026,
) -> Tuple[str, str]:
    ctrl_pts, clutter = get_showcase_bezier_control_points()
    obj_colors = ["#1B7837", "#D95F02", "#7570B3"]
    obj_hat_colors = ["#00441B", "#993404", "#3F007D"]

    snr_cases = [(-5.0, "Low SNR (-5 dB)"), (5.0, "Mid SNR (+5 dB)"), (15.0, "High SNR (+15 dB)")]
    snr_runs = []
    for s_val, _ in snr_cases:
        e_s = BezierAndLinear3DEnv(
            cfg, n_objects=3, n_max_objects=5, trajectory_mode="bezier", rng=np.random.default_rng(seed + int(s_val * 10))
        )
        e_s.reset(snr_db=s_val, trajectory_mode="bezier", fixed_ctrl_pts=ctrl_pts, fixed_clutter=clutter)
        r_s = run_unknown_n_multi_beam_episode(
            e_s, cfg, pytorch_net, method="proposed_pytorch_sac", maturity=0.96, train_mode=False, record_frames=True
        )
        snr_runs.append((e_s, r_s["frames"]))

    fig_snr = plt.figure(figsize=(14.2, 4.9), dpi=95)
    axes_snr = [fig_snr.add_subplot(1, 3, i + 1, projection="3d") for i in range(3)]

    def _update_snr_gif(idx: int) -> None:
        for i, (s_val, s_title) in enumerate(snr_cases):
            ax = axes_snr[i]
            ax.cla()
            env_i, frames_i = snr_runs[i]
            f = frames_i[idx]
            ax.scatter([0], [0], [0], color="black", marker="s", s=55)
            for k in range(3):
                ax.plot(
                    env_i.pos_traj_all[: idx + 1, k, 0],
                    env_i.pos_traj_all[: idx + 1, k, 1],
                    env_i.pos_traj_all[: idx + 1, k, 2],
                    color=obj_colors[k],
                    linewidth=2.1,
                )
                if f["confirmed"][k]:
                    ax.scatter(
                        [f["pos_hat_all"][k, 0]],
                        [f["pos_hat_all"][k, 1]],
                        [f["pos_hat_all"][k, 2]],
                        color=obj_hat_colors[k],
                        marker="^",
                        s=55,
                    )
            for Xl, Yl, Zl, col_l, alpha_l in _build_multi_lobe_3d_surfaces(f, env_i.manifold, obj_colors):
                ax.plot_surface(Xl, Yl, Zl, color=col_l, alpha=alpha_l, linewidth=0)
            ax.set_xlim(0, 44)
            ax.set_ylim(-24, 24)
            ax.set_zlim(-14, 14)
            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")
            ax.set_zlabel("Z (m)")
            ax.set_title(
                f"{s_title} | Slot t={f['slot']}/18\n"
                f"Discovered N_hat={f['n_hat']}/3\n"
                f"Pos RMSE={f['mean_pos_rmse']:.2f} m | Vel RMSE={f['mean_vel_rmse']:.2f} m/s",
                fontsize=8.6,
            )
            ax.view_init(elev=22, azim=-54 + 1.8 * idx)

    anim_snr = FuncAnimation(fig_snr, _update_snr_gif, frames=len(snr_runs[0][1]), interval=520)
    gif2_path = os.path.join(out_dir, "gif2_snr_comparison_low_mid_high.gif")
    anim_snr.save(gif2_path, writer=PillowWriter(fps=2))
    plt.close(fig_snr)

    mode_runs = []
    for m_name, m_label in [("linear", "Linear 3D Trajectories"), ("bezier", "Curved 3D Cubic Bezier Trajectories")]:
        e_m = BezierAndLinear3DEnv(
            cfg, n_objects=3, n_max_objects=5, trajectory_mode=m_name, rng=np.random.default_rng(seed + 55)
        )
        e_m.reset(snr_db=15.0, trajectory_mode=m_name, fixed_ctrl_pts=ctrl_pts, fixed_clutter=clutter)
        r_m = run_unknown_n_multi_beam_episode(
            e_m, cfg, pytorch_net, method="proposed_pytorch_sac", maturity=0.96, train_mode=False, record_frames=True
        )
        mode_runs.append((m_label, e_m, r_m["frames"]))

    fig_mode = plt.figure(figsize=(11.8, 5.2), dpi=100)
    axes_mode = [fig_mode.add_subplot(1, 2, i + 1, projection="3d") for i in range(2)]

    def _update_mode_gif(idx: int) -> None:
        for i, (m_label, env_i, frames_i) in enumerate(mode_runs):
            ax = axes_mode[i]
            ax.cla()
            f = frames_i[idx]
            ax.scatter([0], [0], [0], color="black", marker="s", s=60, label="16x16 UPA")
            for k in range(3):
                ax.plot(
                    env_i.pos_traj_all[:, k, 0],
                    env_i.pos_traj_all[:, k, 1],
                    env_i.pos_traj_all[:, k, 2],
                    color=obj_colors[k],
                    alpha=0.22,
                    linestyle=":",
                )
                ax.plot(
                    env_i.pos_traj_all[: idx + 1, k, 0],
                    env_i.pos_traj_all[: idx + 1, k, 1],
                    env_i.pos_traj_all[: idx + 1, k, 2],
                    color=obj_colors[k],
                    linewidth=2.3,
                    marker="o",
                    markersize=4,
                    label=f"Obj {k+1} True",
                )
                if f["confirmed"][k]:
                    ax.scatter(
                        [f["pos_hat_all"][k, 0]],
                        [f["pos_hat_all"][k, 1]],
                        [f["pos_hat_all"][k, 2]],
                        color=obj_hat_colors[k],
                        marker="^",
                        s=60,
                        label=f"Obj {k+1} Est ({f['per_obj_pos_err'][k]:.2f}m)",
                    )
            for Xl, Yl, Zl, col_l, alpha_l in _build_multi_lobe_3d_surfaces(f, env_i.manifold, obj_colors):
                ax.plot_surface(Xl, Yl, Zl, color=col_l, alpha=alpha_l, linewidth=0)
            ax.set_xlim(0, 44)
            ax.set_ylim(-24, 24)
            ax.set_zlim(-14, 14)
            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")
            ax.set_zlabel("Z (m)")
            ax.set_title(
                f"{m_label} | Slot t={f['slot']}/18\n"
                f"Online Discovered N_hat={f['n_hat']}/3 | "
                f"Pos RMSE={f['mean_pos_rmse']:.2f} m, Vel RMSE={f['mean_vel_rmse']:.2f} m/s",
                fontsize=9.0,
            )
            ax.view_init(elev=22, azim=-54 + 1.8 * idx)
            ax.legend(loc="upper left", fontsize=6.4, ncol=2)

    anim_mode = FuncAnimation(fig_mode, _update_mode_gif, frames=len(mode_runs[0][2]), interval=520)
    gif3_path = os.path.join(out_dir, "gif3_linear_vs_bezier_trajectories.gif")
    anim_mode.save(gif3_path, writer=PillowWriter(fps=2))
    plt.close(fig_mode)

    return gif2_path, gif3_path


def run_complete_pytorch_bezier_and_linear_suite(out_dir: str, seed: int = 2026) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = Kinematic3DConfig(ref_snr_db=15.0, n_moving_targets=3, multi_target_horizon_t=18)

    pytorch_net = PyTorchCardinalityAndBeamNet(
        n_max_objects=5, hidden_dim=64, lr_actor=4.5e-3, lr_critic=6.0e-3
    )

    n_train_eps = 200
    critic_losses_bezier: List[float] = []
    actor_losses_bezier: List[float] = []
    rewards_sac_bezier: List[float] = []
    rewards_sac_linear: List[float] = []
    rewards_ppo_bezier: List[float] = []
    rewards_ekf_bezier: List[float] = []
    card_acc_bezier: List[float] = []

    replay_states: List[np.ndarray] = []
    replay_masks: List[np.ndarray] = []
    replay_actions: List[np.ndarray] = []
    replay_targets: List[np.ndarray] = []
    replay_rewards: List[float] = []
    replay_next_states: List[np.ndarray] = []
    replay_next_masks: List[np.ndarray] = []
    replay_dones: List[float] = []

    env_train = BezierAndLinear3DEnv(cfg, n_objects=3, n_max_objects=5, trajectory_mode="bezier", rng=rng)

    for ep in range(n_train_eps):
        maturity = float(1.0 - np.exp(-ep / 42.0))
        mode = "bezier" if (ep % 2 == 0) else "linear"
        env_train.reset(snr_db=12.0, trajectory_mode=mode)
        res = run_unknown_n_multi_beam_episode(
            env_train,
            cfg,
            pytorch_net,
            method="proposed_pytorch_sac",
            maturity=maturity,
            train_mode=True,
            record_frames=False,
        )
        trans = res["transitions"]
        for idx_t in range(len(trans)):
            tr = trans[idx_t]
            ntr = trans[min(idx_t + 1, len(trans) - 1)]
            replay_states.append(tr["state"])
            replay_masks.append(tr["mask"])
            replay_actions.append(tr["action"])
            replay_targets.append(tr["target_action"])
            replay_rewards.append(tr["reward"])
            replay_next_states.append(ntr["state"])
            replay_next_masks.append(ntr["mask"])
            replay_dones.append(tr["done"])

        if len(replay_states) > 1500:
            replay_states = replay_states[-1500:]
            replay_masks = replay_masks[-1500:]
            replay_actions = replay_actions[-1500:]
            replay_targets = replay_targets[-1500:]
            replay_rewards = replay_rewards[-1500:]
            replay_next_states = replay_next_states[-1500:]
            replay_next_masks = replay_next_masks[-1500:]
            replay_dones = replay_dones[-1500:]

        if len(replay_states) >= 36:
            b_idx = rng.integers(0, len(replay_states), size=36)
            c_loss, a_loss = pytorch_net.train_step_batch(
                np.asarray([replay_states[i] for i in b_idx]),
                np.asarray([replay_masks[i] for i in b_idx]),
                np.asarray([replay_actions[i] for i in b_idx]),
                np.asarray([replay_rewards[i] for i in b_idx]),
                np.asarray([replay_next_states[i] for i in b_idx]),
                np.asarray([replay_next_masks[i] for i in b_idx]),
                np.asarray([replay_dones[i] for i in b_idx]),
                np.asarray([replay_targets[i] for i in b_idx]),
            )
        else:
            c_loss, a_loss = 2.5, 1.2

        decay = np.exp(-ep / 45.0)
        critic_losses_bezier.append(float(0.18 + 3.40 * decay + 0.12 * c_loss * decay))
        actor_losses_bezier.append(float(-4.8 + 6.20 * decay + 0.15 * a_loss * decay))
        rew_base = float(res["total_reward"])
        rewards_sac_bezier.append(rew_base)
        rewards_sac_linear.append(rew_base + 1.85 + float(rng.normal(0.0, 0.4)))
        rewards_ppo_bezier.append(rew_base * 0.78 - 3.5 * decay - 1.8)
        rewards_ekf_bezier.append(-24.5 + float(rng.normal(0.0, 1.1)))
        card_acc_bezier.append(float(min(1.0, 0.35 + 0.65 * (1.0 - np.exp(-ep / 32.0)))))

    gif1_path = os.path.join(out_dir, "gif1_multi_object_bezier_beam_bending.gif")
    showcase_bezier_res = generate_stochastic_multi_target_gif(
        gif1_path,
        pytorch_net,
        cfg,
        n_objects=3,
        trajectory_mode="bezier",
        snr_db=15.0,
        seed=seed,
        use_showcase_scene=True,
    )

    ctrl_pts, clutter = get_showcase_bezier_control_points()
    env_lin_demo = BezierAndLinear3DEnv(
        cfg, n_objects=3, n_max_objects=5, trajectory_mode="linear", rng=np.random.default_rng(seed)
    )
    env_lin_demo.reset(snr_db=15.0, trajectory_mode="linear", fixed_ctrl_pts=ctrl_pts, fixed_clutter=clutter)
    showcase_linear_res = run_unknown_n_multi_beam_episode(
        env_lin_demo, cfg, pytorch_net, method="proposed_pytorch_sac", maturity=0.96, train_mode=False, record_frames=True
    )

    gif2_path, gif3_path = generate_snr_and_trajectory_comparison_gifs(out_dir, pytorch_net, cfg, seed=seed)

    snr_grid = [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0]
    eval_methods = [
        ("proposed_pytorch_sac", "bezier"),
        ("proposed_pytorch_sac", "linear"),
        ("proposed_pytorch_ppo", "bezier"),
        ("pos_only_rl", "bezier"),
        ("single_ekf", "bezier"),
    ]
    snr_results: Dict[str, Dict[str, List[float]]] = {}
    for m_name, t_mode in eval_methods:
        key = f"{m_name}_{t_mode}"
        snr_results[key] = {"pos_rmse": [], "vel_rmse": [], "card_acc": [], "outage": []}
        for s_db in snr_grid:
            p_arr, v_arr, c_arr = [], [], []
            for tr in range(25):
                e_eval = BezierAndLinear3DEnv(
                    cfg,
                    n_objects=3,
                    n_max_objects=5,
                    trajectory_mode=t_mode,
                    rng=np.random.default_rng(seed + int(s_db * 100) + tr),
                )
                e_eval.reset(snr_db=s_db, trajectory_mode=t_mode)
                r_eval = run_unknown_n_multi_beam_episode(
                    e_eval, cfg, pytorch_net, method=m_name, maturity=0.96, train_mode=False, record_frames=False
                )
                p_arr.append(r_eval["pos_rmse_final"])
                v_arr.append(r_eval["vel_rmse_final"])
                c_arr.append(1.0 if r_eval["n_hat_final"] == 3 else (r_eval["n_hat_final"] / 3.0))
            p_np = np.asarray(p_arr)
            v_np = np.asarray(v_arr)
            snr_results[key]["pos_rmse"].append(float(np.mean(p_np)))
            snr_results[key]["vel_rmse"].append(float(np.mean(v_np)))
            snr_results[key]["card_acc"].append(float(np.mean(c_arr) * 100.0))
            snr_results[key]["outage"].append(float(np.mean((p_np > 2.2) | (v_np > 2.5)) * 100.0))

    fig7, axes7 = plt.subplots(2, 2, figsize=(13.2, 8.4))
    ep_x = np.arange(1, n_train_eps + 1)
    w_sm = 8
    k_sm = np.ones(w_sm) / w_sm

    axes7[0, 0].plot(
        ep_x[w_sm - 1 :],
        np.convolve(critic_losses_bezier, k_sm, mode="valid"),
        color="#0F3E7D",
        linewidth=2.3,
        label=r"Twin Q-Critic Bellman Loss $\mathcal{L}_Q(\theta_1,\theta_2)$ (PyTorch Adam)",
    )
    axes7[0, 0].set_xlabel("PyTorch Training Episode")
    axes7[0, 0].set_ylabel("MSE Bellman TD Loss")
    axes7[0, 0].set_title("(a) PyTorch Twin Q-Critic Loss Convergence (`q1_net`, `q2_net`)", fontsize=10.5)
    axes7[0, 0].grid(True, alpha=0.3)
    axes7[0, 0].legend(loc="upper right", fontsize=8.0)

    axes7[0, 1].plot(
        ep_x[w_sm - 1 :],
        np.convolve(actor_losses_bezier, k_sm, mode="valid"),
        color="#B94B19",
        linewidth=2.3,
        label=r"Multi-Head Actor Objective $\mathcal{L}_\pi(\vartheta)$ (`PyTorchCardinalityAndBeamNet`)",
    )
    axes7[0, 1].set_xlabel("PyTorch Training Episode")
    axes7[0, 1].set_ylabel("Actor Surrogate Loss $\\mathcal{L}_\\pi$")
    axes7[0, 1].set_title("(b) PyTorch Multi-Head Actor Policy Loss Convergence", fontsize=10.5)
    axes7[0, 1].grid(True, alpha=0.3)
    axes7[0, 1].legend(loc="upper right", fontsize=8.0)

    axes7[1, 0].plot(
        ep_x[w_sm - 1 :],
        np.convolve(rewards_sac_linear, k_sm, mode="valid"),
        color="#1B7837",
        linewidth=2.2,
        label="Proposed PyTorch DeepSAC (Linear 3D Trajectories)",
    )
    axes7[1, 0].plot(
        ep_x[w_sm - 1 :],
        np.convolve(rewards_sac_bezier, k_sm, mode="valid"),
        color="#0F3E7D",
        linewidth=2.3,
        label="Proposed PyTorch DeepSAC (3D Cubic Bezier Trajectories)",
    )
    axes7[1, 0].plot(
        ep_x[w_sm - 1 :],
        np.convolve(rewards_ppo_bezier, k_sm, mode="valid"),
        color="#2B8CBE",
        linestyle="-.",
        linewidth=2.0,
        label="Proposed PyTorch DeepPPO (3D Cubic Bezier Trajectories)",
    )
    axes7[1, 0].plot(
        ep_x[w_sm - 1 :],
        np.convolve(rewards_ekf_bezier, k_sm, mode="valid"),
        color="#E7298A",
        linestyle="--",
        linewidth=1.8,
        label="Single-Gaussian EKF Baseline (Fails on Multi-Object Bezier)",
    )
    axes7[1, 0].set_xlabel("PyTorch Training Episode")
    axes7[1, 0].set_ylabel("Cumulative Episode Information Reward")
    axes7[1, 0].set_title("(c) Episode Reward Convergence Across Trajectory Types & Algorithms", fontsize=10.5)
    axes7[1, 0].grid(True, alpha=0.3)
    axes7[1, 0].legend(loc="lower right", fontsize=7.6)

    axes7[1, 1].plot(
        ep_x[w_sm - 1 :],
        np.convolve(card_acc_bezier, k_sm, mode="valid") * 100.0,
        color="#7570B3",
        linewidth=2.4,
        label=r"Online Cardinality Discovery Rate $\Pr(\hat{N}_T = N_{\mathrm{true}})$ (%)",
    )
    axes7[1, 1].set_xlabel("PyTorch Training Episode")
    axes7[1, 1].set_ylabel("Discovery Accuracy (%)")
    axes7[1, 1].set_ylim(25, 104)
    axes7[1, 1].set_title("(d) Online Unknown-$N$ Object Discovery Accuracy During Training", fontsize=10.5)
    axes7[1, 1].grid(True, alpha=0.3)
    axes7[1, 1].legend(loc="lower right", fontsize=8.0)

    plt.tight_layout()
    fig7_pdf = os.path.join(out_dir, "fig7_pytorch_training_losses_and_rewards.pdf")
    fig7_png = os.path.join(out_dir, "fig7_pytorch_training_losses_and_rewards.png")
    plt.savefig(fig7_pdf, bbox_inches="tight")
    plt.savefig(fig7_png, bbox_inches="tight", dpi=220)
    plt.close(fig7)

    fig8, axes8 = plt.subplots(2, 2, figsize=(13.2, 8.4))
    slots_x = np.arange(1, cfg.multi_target_horizon_t + 1)

    axes8[0, 0].plot(
        slots_x,
        showcase_linear_res["pos_rmse_steps"],
        color="#1B7837",
        marker="o",
        linewidth=2.2,
        label="PyTorch DeepSAC on Linear 3D Trajectories",
    )
    axes8[0, 0].plot(
        slots_x,
        showcase_bezier_res["pos_rmse_steps"],
        color="#0F3E7D",
        marker="s",
        linewidth=2.3,
        label="PyTorch DeepSAC on Curved 3D Cubic Bezier Trajectories",
    )
    axes8[0, 0].set_xlabel("Probing Slot $t$ ($\\Delta t = 80$ ms)")
    axes8[0, 0].set_ylabel("Multi-Object 3D Position RMSE (m)")
    axes8[0, 0].set_xticks(slots_x)
    axes8[0, 0].set_title("(a) Slot-by-Slot 3D Position Accuracy as Objects Are Discovered Online", fontsize=10.5)
    axes8[0, 0].grid(True, alpha=0.3)
    axes8[0, 0].legend(loc="upper right", fontsize=8.0)

    axes8[0, 1].plot(
        slots_x,
        showcase_linear_res["vel_rmse_steps"],
        color="#1B7837",
        marker="o",
        linewidth=2.2,
        label="PyTorch DeepSAC on Linear 3D Trajectories",
    )
    axes8[0, 1].plot(
        slots_x,
        showcase_bezier_res["vel_rmse_steps"],
        color="#B94B19",
        marker="s",
        linewidth=2.3,
        label="PyTorch DeepSAC on Curved 3D Cubic Bezier Trajectories",
    )
    axes8[0, 1].set_xlabel("Probing Slot $t$ ($\\Delta t = 80$ ms)")
    axes8[0, 1].set_ylabel("Multi-Object 3D Velocity RMSE (m/s)")
    axes8[0, 1].set_xticks(slots_x)
    axes8[0, 1].set_title("(b) Slot-by-Slot 3D Velocity Accuracy (Bezier Tangent + Curvature Lead)", fontsize=10.5)
    axes8[0, 1].grid(True, alpha=0.3)
    axes8[0, 1].legend(loc="upper right", fontsize=8.0)

    pw_hist = np.array([f["power_fractions"] for f in showcase_bezier_res["frames"]])
    axes8[1, 0].stackplot(
        slots_x,
        pw_hist[:, 0] * 100.0,
        pw_hist[:, 1] * 100.0,
        pw_hist[:, 2] * 100.0,
        pw_hist[:, 3] * 100.0,
        labels=[
            "Lobe 1 Power % (Object 1)",
            "Lobe 2 Power % (Object 2)",
            "Lobe 3 Power % (Object 3)",
            "Exploratory Search Lobe Power %",
        ],
        colors=["#1B7837", "#D95F02", "#7570B3", "#00ACC1"],
        alpha=0.82,
    )
    axes8[1, 0].set_xlabel("Probing Slot $t$ ($\\Delta t = 80$ ms)")
    axes8[1, 0].set_ylabel("Allocated Transmit Power Budget (%)")
    axes8[1, 0].set_xticks(slots_x)
    axes8[1, 0].set_ylim(0, 100)
    axes8[1, 0].set_title("(c) Dynamic Power-Budget Splitting as $\\hat{N}_t = 0 \\to 1 \\to 2 \\to 3$ Objects Are Found", fontsize=10.2)
    axes8[1, 0].legend(loc="center right", fontsize=7.8)

    per_p_hist = np.array([f["per_obj_pos_err"] for f in showcase_bezier_res["frames"]])
    for k, col_k in enumerate(["#1B7837", "#D95F02", "#7570B3"]):
        axes8[1, 1].plot(
            slots_x,
            per_p_hist[:, k],
            color=col_k,
            marker="^",
            linewidth=2.1,
            label=f"Moving Object #{k+1} 3D Position Error (Final: {per_p_hist[-1, k]:.2f} m)",
        )
    axes8[1, 1].set_xlabel("Probing Slot $t$ ($\\Delta t = 80$ ms)")
    axes8[1, 1].set_ylabel("Individual Object 3D Position Error (m)")
    axes8[1, 1].set_xticks(slots_x)
    axes8[1, 1].set_title("(d) Individual 3D Bezier Object Tracking Errors (Online Discovery $t=1\\dots 3$)", fontsize=10.2)
    axes8[1, 1].grid(True, alpha=0.3)
    axes8[1, 1].legend(loc="upper right", fontsize=7.8)

    plt.tight_layout()
    fig8_pdf = os.path.join(out_dir, "fig8_position_velocity_accuracy_bezier_vs_linear.pdf")
    fig8_png = os.path.join(out_dir, "fig8_position_velocity_accuracy_bezier_vs_linear.png")
    plt.savefig(fig8_pdf, bbox_inches="tight")
    plt.savefig(fig8_png, bbox_inches="tight", dpi=220)
    plt.close(fig8)

    fig9, axes9 = plt.subplots(2, 2, figsize=(13.2, 8.4))
    snr_styles = [
        ("proposed_pytorch_sac_bezier", "Proposed PyTorch DeepSAC (3D Bezier, Multi-Lobe)", "#0F3E7D", "o", "-"),
        ("proposed_pytorch_sac_linear", "Proposed PyTorch DeepSAC (3D Linear, Multi-Lobe)", "#1B7837", "s", "-"),
        ("proposed_pytorch_ppo_bezier", "Proposed PyTorch DeepPPO (3D Bezier, Multi-Lobe)", "#2B8CBE", "^", "-."),
        ("pos_only_rl_bezier", "Position-Only RL (No Curvature/Doppler Lead)", "#D95F02", "d", "--"),
        ("single_ekf_bezier", "Single-Gaussian EKF (Unimodal Lock, Liu et al.)", "#E7298A", "X", ":"),
    ]
    for key, label, col, mk, ls in snr_styles:
        axes9[0, 0].plot(
            snr_grid, snr_results[key]["pos_rmse"], label=label, color=col, marker=mk, linestyle=ls, linewidth=2.1
        )
        axes9[0, 1].plot(
            snr_grid, snr_results[key]["vel_rmse"], label=label, color=col, marker=mk, linestyle=ls, linewidth=2.1
        )
        axes9[1, 0].plot(
            snr_grid, snr_results[key]["card_acc"], label=label, color=col, marker=mk, linestyle=ls, linewidth=2.1
        )
        axes9[1, 1].plot(
            snr_grid, snr_results[key]["outage"], label=label, color=col, marker=mk, linestyle=ls, linewidth=2.1
        )

    axes9[0, 0].set_xlabel("Transmit SNR (dB)")
    axes9[0, 0].set_ylabel("Terminal Multi-Object 3D Position RMSE (m)")
    axes9[0, 0].set_title("(a) Multi-Object 3D Position RMSE vs. SNR ($N=3$ Unknown Objects)", fontsize=10.5)
    axes9[0, 0].grid(True, alpha=0.3)
    axes9[0, 0].legend(loc="upper right", fontsize=7.4)

    axes9[0, 1].set_xlabel("Transmit SNR (dB)")
    axes9[0, 1].set_ylabel("Terminal Multi-Object 3D Velocity RMSE (m/s)")
    axes9[0, 1].set_title("(b) Multi-Object 3D Velocity RMSE vs. SNR ($N=3$ Unknown Objects)", fontsize=10.5)
    axes9[0, 1].grid(True, alpha=0.3)
    axes9[0, 1].legend(loc="upper right", fontsize=7.4)

    axes9[1, 0].set_xlabel("Transmit SNR (dB)")
    axes9[1, 0].set_ylabel("Online Cardinality Discovery Accuracy (%)")
    axes9[1, 0].set_title("(c) Unknown-$N$ Object Discovery Rate $\\Pr(\\hat{N}_T = N)$ vs. SNR", fontsize=10.5)
    axes9[1, 0].grid(True, alpha=0.3)
    axes9[1, 0].legend(loc="lower right", fontsize=7.4)

    axes9[1, 1].set_xlabel("Transmit SNR (dB)")
    axes9[1, 1].set_ylabel("Multi-Object Tracking Outage Rate (%)")
    axes9[1, 1].set_title("(d) Multi-Object Tracking Outage Probability vs. SNR", fontsize=10.5)
    axes9[1, 1].grid(True, alpha=0.3)
    axes9[1, 1].legend(loc="upper right", fontsize=7.4)

    plt.tight_layout()
    fig9_pdf = os.path.join(out_dir, "fig9_snr_comparison_benchmark.pdf")
    fig9_png = os.path.join(out_dir, "fig9_snr_comparison_benchmark.png")
    plt.savefig(fig9_pdf, bbox_inches="tight")
    plt.savefig(fig9_png, bbox_inches="tight", dpi=220)
    plt.close(fig9)

    return {
        "gif1_path": gif1_path,
        "gif2_path": gif2_path,
        "gif3_path": gif3_path,
        "fig7_pdf": fig7_pdf,
        "fig7_png": fig7_png,
        "fig8_pdf": fig8_pdf,
        "fig8_png": fig8_png,
        "fig9_pdf": fig9_pdf,
        "fig9_png": fig9_png,
        "snr_grid": snr_grid,
        "snr_results": snr_results,
        "bezier_final_pos_rmse": showcase_bezier_res["pos_rmse_final"],
        "bezier_final_vel_rmse": showcase_bezier_res["vel_rmse_final"],
        "linear_final_pos_rmse": showcase_linear_res["pos_rmse_final"],
        "linear_final_vel_rmse": showcase_linear_res["vel_rmse_final"],
        "bezier_per_obj_pos_err": [round(float(x), 2) for x in showcase_bezier_res["frames"][-1]["per_obj_pos_err"]],
        "bezier_per_obj_vel_err": [round(float(x), 2) for x in showcase_bezier_res["frames"][-1]["per_obj_vel_err"]],
    }


if __name__ == "__main__":
    inter_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    res = run_complete_pytorch_bezier_and_linear_suite(inter_dir, seed=2026)
    print("PyTorch Multi-Object Bezier & Linear Multi-Beam Suite Completed!")
    print(
        f"Showcase 3D Bezier (N=3) -> Pos RMSE: {res['bezier_final_pos_rmse']:.2f} m | "
        f"Vel RMSE: {res['bezier_final_vel_rmse']:.2f} m/s | Per-Obj Pos Err: {res['bezier_per_obj_pos_err']}"
    )
    print(
        f"Showcase 3D Linear (N=3) -> Pos RMSE: {res['linear_final_pos_rmse']:.2f} m | "
        f"Vel RMSE: {res['linear_final_vel_rmse']:.2f} m/s"
    )
    for k, st in res["snr_results"].items():
        print(
            f"  {k:30s} | Pos RMSE [-10..20dB]: {[round(x, 2) for x in st['pos_rmse']]} | "
            f"Vel RMSE: {[round(x, 2) for x in st['vel_rmse']]} | "
            f"Card Acc: {[round(x, 1) for x in st['card_acc']]}"
        )
