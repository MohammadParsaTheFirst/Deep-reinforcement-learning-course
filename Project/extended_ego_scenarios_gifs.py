#!/usr/bin/env python3
"""
================================================================================
SECTION 10: EXTENDED EGO-TRAJECTORY & MATERIAL-DEPENDENT SNR SCENARIOS
            (extended_ego_scenarios_gifs.py)
================================================================================
Builds on the Two-Stage Autoregressive PyTorch RL architecture
(`AutoregressiveTrajectoryBeamNet` + `SpatioTemporalAttentionEncoder`) to train
and evaluate two additional physical scenarios with creative multi-panel GIFs:

1. Scenario A (`opposite_reversal` -> `gif5_opposite_direction_reversal.gif`):
   - Initially 2 fast objects are in scope in the +X front hemisphere; they
     rapidly fly out of R_sense = 26.0 m so by t=7..8 ALL objects are out of
     scope (N_scope(t) = 0).
   - Meanwhile, 3 new objects enter from the OPPOSITE (-X) direction.
   - The trained agent reverses its acoustic gaze and flight velocity (-X),
     approaches the opposite-direction objects, brings them inside R_sense,
     and reduces transmit power P_t once they are close and recognized.

2. Scenario B (`material_rcs` -> `gif6_material_rcs_snr_beamforming.gif`):
   - 5 objects with distinct acoustic/radar material reflectivities (RCS):
     Steel Plate (+6.0 dB), Concrete (+1.5 dB), Hardwood (-1.5 dB),
     Dense Foliage (-5.5 dB), and Acoustic Foam (-9.5 dB).
   - Visualizes per-object returning echo SNR (dB) with pulsing wavefront
     rings and live SNR/power-share bars, showing how the trained beamformer
     conserves power on high-SNR Steel while focusing beam power and closer
     approach onto low-SNR absorptive Acoustic Foam & Foliage.
================================================================================
"""

import os
import sys
try:
    import torch
except ModuleNotFoundError:
    import torch_fallback as _tfb
    sys.modules["torch"] = _tfb
    sys.modules["torch.nn"] = _tfb.nn
    sys.modules["torch.nn.functional"] = _tfb.nn.functional
    sys.modules["torch.optim"] = _tfb.optim
    import torch
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from config import Kinematic3DConfig
from ego_trajectory_beam_rl import (
    DEVICE,
    EgoSensingSphereMultiBezierEnv,
    AutoregressiveTrajectoryBeamNet,
    _draw_wireframe_sphere,
    _build_ego_centered_multi_lobe_surfaces,
)


def _wrap_angle(ang: float) -> float:
    return float(np.arctan2(np.sin(ang), np.cos(ang)))


class ExtendedEgoSensingEnv(EgoSensingSphereMultiBezierEnv):
    """
    Extension of EgoSensingSphereMultiBezierEnv supporting:
      - `scenario_mode="opposite_reversal"`: Front +X targets exit R_sense so
        N_scope drops to 0, then 3 objects enter from the opposite -X direction.
      - `scenario_mode="material_rcs"`: Targets carry material-dependent RCS
        gains (Steel +6 dB, Concrete +1.5 dB, Hardwood -1.5 dB, Foliage -5.5 dB,
        Acoustic Foam -9.5 dB) that directly scale returning echo SNR.
    """

    def __init__(
        self,
        cfg: Kinematic3DConfig,
        scenario_mode: str = "opposite_reversal",
        r_sense: float = 26.0,
        horizon_t: int = 24,
        dt_sec: float = 0.12,
        rng: Optional[np.random.Generator] = None,
    ):
        super().__init__(
            cfg=cfg,
            n_total_objects=5,
            r_sense=r_sense,
            horizon_t=horizon_t,
            dt_sec=dt_sec,
            rng=rng,
        )
        self.scenario_mode = scenario_mode
        self.material_names: List[str] = [
            "Steel (+6 dB)",
            "Concrete (+1.5 dB)",
            "Hardwood (-1.5 dB)",
            "Foliage (-5.5 dB)",
            "Acoustic Foam (-9.5 dB)",
        ]
        self.material_rcs_db = np.zeros(5, dtype=np.float64)
        self.material_rcs_lin = np.ones(5, dtype=np.float64)

    def reset(
        self,
        snr_db: float = 15.0,
        fixed_showcase: bool = False,
        scenario_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        if scenario_mode is not None:
            self.scenario_mode = scenario_mode
        self.current_snr_db = float(snr_db)
        self.ego_pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.ego_vel = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.ego_yaw = 0.0
        self.ego_pitch = 0.0

        j = (lambda s: np.zeros(3)) if fixed_showcase else (lambda s: self.rng.uniform(-s, s, size=3))

        if self.scenario_mode == "opposite_reversal":
            self.horizon_t = 24
            self.total_dur = (self.horizon_t - 1) * self.dt
            self.pos_traj = np.zeros((self.horizon_t, 5, 3), dtype=np.float64)
            self.vel_traj = np.zeros((self.horizon_t, 5, 3), dtype=np.float64)
            self.material_rcs_db = np.zeros(5, dtype=np.float64)
            self.material_rcs_lin = np.ones(5, dtype=np.float64)
            self.order_names = [
                "Front-Exit Lin (Deg-1)",
                "Front-Exit Quad (Deg-2)",
                "Opp-Enter Lin (Deg-1)",
                "Opp-Enter Quad (Deg-2)",
                "Opp-Enter Cubic (Deg-3)",
            ]
            # Objects 1 & 2 start inside +X R_sense and fly rapidly out beyond 26 m by t=7..8
            # Objects 3, 4, 5 start OUTSIDE in -X (-31 to -36 m) and enter from opposite direction!
            self.ctrl_pts = [
                np.array([[13.0, -5.0, +2.0] + j(1.2), [52.0, -20.0, +6.5] + j(1.5)]),
                np.array([[14.5, +6.5, -2.5] + j(1.2), [31.0, +13.0, -4.5] + j(1.5), [54.0, +22.0, -7.5] + j(1.5)]),
                np.array([[-32.5, -6.5, +2.0] + j(1.2), [-14.0, -4.0, +1.0] + j(1.2)]),
                np.array([[-35.0, +8.0, -3.0] + j(1.2), [-24.5, +10.5, -2.0] + j(1.2), [-15.0, +5.5, -1.0] + j(1.2)]),
                np.array([
                    [-37.5, +1.0, +4.0] + j(1.2),
                    [-30.0, -5.0, +1.5] + j(1.2),
                    [-23.5, +5.5, -1.5] + j(1.2),
                    [-17.5, -1.5, +1.5] + j(1.2),
                ]),
            ]
        elif self.scenario_mode == "material_rcs":
            self.horizon_t = 20
            self.total_dur = (self.horizon_t - 1) * self.dt
            self.pos_traj = np.zeros((self.horizon_t, 5, 3), dtype=np.float64)
            self.vel_traj = np.zeros((self.horizon_t, 5, 3), dtype=np.float64)
            self.material_rcs_db = np.array([+6.0, +1.5, -1.5, -5.5, -9.5], dtype=np.float64)
            self.material_rcs_lin = 10.0 ** (self.material_rcs_db / 10.0)
            self.order_names = [
                "Steel (+6.0 dB, Deg-0)",
                "Concrete (+1.5 dB, Deg-1)",
                "Hardwood (-1.5 dB, Deg-2)",
                "Foliage (-5.5 dB, Deg-3)",
                "Foam (-9.5 dB, Deg-1)",
            ]
            # Place all 5 within or near R_sense so material SNR contrast drives beam & flight!
            self.ctrl_pts = [
                np.array([[18.5, -9.5, +3.5] + j(1.2)]),
                np.array([[17.5, +9.0, -3.0] + j(1.2), [23.0, +4.5, +2.0] + j(1.2)]),
                np.array([[19.5, -2.0, -4.5] + j(1.2), [23.5, +2.5, +1.5] + j(1.2), [21.0, +8.0, +4.0] + j(1.2)]),
                np.array([
                    [20.5, -7.0, +5.0] + j(1.2),
                    [23.0, -1.5, -2.5] + j(1.2),
                    [22.5, +4.5, +3.0] + j(1.2),
                    [19.0, +9.5, -3.5] + j(1.2),
                ]),
                np.array([[24.5, +0.5, -1.5] + j(1.2), [20.5, -5.0, +2.5] + j(1.2)]),
            ]
        else:
            return super().reset(snr_db=snr_db, fixed_showcase=fixed_showcase)

        for t in range(self.horizon_t):
            tau = float(t) / float(max(self.horizon_t - 1, 1))
            for k in range(self.n_total):
                p_k, v_k = self._eval_bezier_curve(self.ctrl_pts[k], tau, self.total_dur)
                self.pos_traj[t, k] = p_k
                self.vel_traj[t, k] = v_k

        return {
            "ego_pos": self.ego_pos.copy(),
            "pos_traj": self.pos_traj.copy(),
            "vel_traj": self.vel_traj.copy(),
        }


def run_extended_episode(
    env: ExtendedEgoSensingEnv,
    cfg: Kinematic3DConfig,
    net: AutoregressiveTrajectoryBeamNet,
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
    last_seen_slot = np.full(n_total, -99, dtype=np.int64)
    hat_pos = np.zeros((n_total, 3), dtype=np.float64)
    hat_vel = np.zeros((n_total, 3), dtype=np.float64)
    hat_acc = np.zeros((n_total, 3), dtype=np.float64)
    pos_hist = np.zeros((n_total, 3, 3), dtype=np.float64)
    obs_count = np.zeros(n_total, dtype=np.int64)
    unc_pos = np.full(n_total, 10.0, dtype=np.float64)
    unc_vel = np.full(n_total, 10.0, dtype=np.float64)
    last_echo_snr_db = np.full(n_total, np.nan, dtype=np.float64)

    ego_traj_len = 0.0
    total_power_used = 0.0
    total_reward = 0.0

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

    front_cleared = False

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

        active_rec = ever_recognized & ((t - last_seen_slot) <= 2)
        if t >= 6 and int(np.sum(currently_in_scope)) == 0:
            front_cleared = True

        # Frontier / search direction:
        if env.scenario_mode == "opposite_reversal":
            if not front_cleared:
                wp_target = np.array([5.5, 0.0, 0.0], dtype=np.float64)
            else:
                wp_target = np.array([-13.0, 0.5, 0.5], dtype=np.float64)
        elif env.scenario_mode == "material_rcs":
            wp_target = np.array([12.5, -1.0, 0.0], dtype=np.float64)
        else:
            wp_target = np.array([9.5, -3.5, 1.0] if t < 8 else [14.5, 3.0, -1.0], dtype=np.float64)

        frontier_vec = wp_target - env.ego_pos
        frontier_dist = float(np.linalg.norm(frontier_vec))
        frontier_dir = frontier_vec / max(frontier_dist, 1e-6)

        if np.any(active_rec):
            # Prioritize high-uncertainty active targets (e.g., low-SNR materials or newly entered rear targets)
            scores_k = [
                (unc_pos[k] + 0.25 * np.linalg.norm(hat_pos[k] - env.ego_pos)) if active_rec[k] else -1.0
                for k in range(n_total)
            ]
            focus_idx = int(np.argmax(scores_k))
            focus_vec = hat_pos[focus_idx] - env.ego_pos
            focus_dir = focus_vec / max(float(np.linalg.norm(focus_vec)), 1e-6)
            max_active_dist = float(np.max(np.linalg.norm(hat_pos[active_rec] - env.ego_pos, axis=1)))
        else:
            focus_dir = frontier_dir
            max_active_dist = 32.0

        n_rec_so_far = int(np.sum(ever_recognized))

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
            if active_rec[k]:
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

        z_attn_t, _, mu_traj_t, val_pred_t = net.forward_stage1_traj(
            ego_feat_t, obj_feats_t, obj_mask_t
        )
        mu_traj_np = mu_traj_t[0].detach().cpu().numpy()

        # Ideal economy-aware trajectory target for training supervision
        if env.scenario_mode == "opposite_reversal":
            if not front_cleared:
                # Hover/slow drift while front objects are still in scope
                ideal_v_norm = frontier_dir * 0.22
                ideal_p_norm = -0.10
            elif int(np.sum(active_rec)) < 3 or max_active_dist > r_sense * 0.78:
                # Reverse aggressively toward opposite (-X) objects!
                comb_dir = 0.65 * frontier_dir + 0.35 * focus_dir
                comb_dir /= max(float(np.linalg.norm(comb_dir)), 1e-6)
                ideal_v_norm = comb_dir * 0.88
                ideal_p_norm = 0.25
            else:
                # Once opposite-direction objects are inside R_sense and recognized: brake & cut power!
                ideal_v_norm = focus_dir * 0.12
                ideal_p_norm = -0.78
        elif env.scenario_mode == "material_rcs":
            # Fly closer to low-SNR absorptive objects, then brake and save power once converged
            mean_unc = float(np.mean(unc_pos[active_rec])) if np.any(active_rec) else 5.0
            if frontier_dist > 2.5 and mean_unc > 0.65:
                comb_dir = 0.55 * frontier_dir + 0.45 * focus_dir
                comb_dir /= max(float(np.linalg.norm(comb_dir)), 1e-6)
                ideal_v_norm = comb_dir * 0.72
                ideal_p_norm = 0.30
            else:
                ideal_v_norm = np.zeros(3, dtype=np.float64)
                ideal_p_norm = -0.55
        else:
            need_move = (n_rec_so_far < n_total) or (max_active_dist > r_sense * 0.88)
            if need_move:
                guide_dir = 0.65 * frontier_dir + 0.35 * focus_dir
                guide_dir /= max(float(np.linalg.norm(guide_dir)), 1e-6)
                ideal_v_norm = guide_dir * (0.72 if n_rec_so_far < n_total else 0.28)
                ideal_p_norm = 0.35 if n_rec_so_far < n_total else -0.25
            else:
                ideal_v_norm = np.zeros(3, dtype=np.float64)
                ideal_p_norm = -0.45

        ideal_traj_vec = np.append(ideal_v_norm, ideal_p_norm)

        noise_s1 = (
            np.exp(np.clip(net.traj_logstd.data, -1.8, -0.2)) * env.rng.standard_normal(4)
            if train_mode
            else np.zeros(4)
        )
        traj_act = np.clip(mu_traj_np + noise_s1, -1.0, 1.0)
        v_cmd = traj_act[:3] * env.v_ego_max
        p_tot = float(0.32 + 0.68 * (0.5 * (traj_act[3] + 1.0)))

        prev_ego_pos = env.ego_pos.copy()
        env.ego_vel = 0.35 * env.ego_vel + 0.65 * v_cmd
        env.ego_pos = env.ego_pos + env.ego_vel * dt
        step_dist = float(np.linalg.norm(env.ego_pos - prev_ego_pos))
        ego_traj_len += step_dist
        total_power_used += p_tot

        # Smoothly steer array boresight toward active targets or opposite-direction frontier (angle-wrap safe!)
        if np.any(active_rec):
            aim_vec = np.mean(hat_pos[active_rec], axis=0) - env.ego_pos
        else:
            aim_vec = wp_target - env.ego_pos
        a_dist = float(np.linalg.norm(aim_vec))
        if a_dist > 0.5:
            target_yaw = float(np.arctan2(aim_vec[1], aim_vec[0]))
            dyaw = _wrap_angle(target_yaw - env.ego_yaw)
            env.ego_yaw = _wrap_angle(env.ego_yaw + 0.48 * dyaw)
            target_pitch = float(np.arcsin(np.clip(aim_vec[2] / a_dist, -0.5, 0.5)))
            env.ego_pitch = float(0.65 * env.ego_pitch + 0.35 * target_pitch)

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
            if active_rec[k]:
                dist_k, az_rk, el_rk, _ = env.relative_spherical_in_ego_frame(
                    hat_pos[k], hat_vel[k], env.ego_pos, env.ego_vel, env.ego_yaw, env.ego_pitch
                )
                pred_rel_az[k] = az_rk
                pred_rel_el[k] = el_rk
                if dist_k <= r_sense * 1.04:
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
            s_reserve = 0.25 if (n_rec_so_far < n_total) else 0.08
            rem_b = 1.0 - s_reserve
            w_u = np.array(
                [
                    ((unc_pos[k] + 0.8 * unc_vel[k]) ** 1.35) if active_beam_mask[k] > 0.5 else 0.0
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
        ideal_ap_wave = np.full(n_total + 2, -0.55 + 1.40 * (prog ** 1.05), dtype=np.float64)
        ideal_ap_wave[-2] = -0.30 + 1.25 * prog
        ideal_ap_wave[-1] = +0.75 - 0.30 * prog

        lobe_az_rel: List[float] = []
        lobe_el_rel: List[float] = []
        lobe_kappa: List[float] = []
        lobe_rho: List[float] = []
        lobe_obj_indices: List[int] = []

        for k in range(n_total):
            if active_beam_mask[k] > 0.5 and pw_splits_np[k] > 0.02:
                az_aim = pred_rel_az[k] + 0.02 * lead_corr_np[2 * k]
                el_aim = pred_rel_el[k] + 0.02 * lead_corr_np[2 * k + 1]
                kap_k = cfg.kappa_min + 0.5 * (ap_wave_np[k] + 1.0) * (cfg.kappa_max - cfg.kappa_min)
                lobe_az_rel.append(float(np.clip(az_aim, -cfg.az_max_rad, cfg.az_max_rad)))
                lobe_el_rel.append(float(np.clip(el_aim, -cfg.el_max_rad, cfg.el_max_rad)))
                lobe_kappa.append(float(np.clip(kap_k, cfg.kappa_min, cfg.kappa_max)))
                lobe_rho.append(float(pw_splits_np[k]))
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
        prev_frontier_dist = float(np.linalg.norm(wp_target - prev_ego_pos))
        curr_frontier_dist = float(np.linalg.norm(wp_target - env.ego_pos))
        per_obj_snr_db = np.full(n_total, np.nan, dtype=np.float64)

        for k in range(n_total):
            true_dist_k, true_az_rel, true_el_rel, _ = env.relative_spherical_in_ego_frame(
                pos_true_t[k], vel_true_t[k], env.ego_pos, env.ego_vel, env.ego_yaw, env.ego_pitch
            )
            in_fov = (abs(true_az_rel) <= cfg.az_max_rad * 1.12) and (abs(true_el_rel) <= cfg.el_max_rad * 1.12)

            if true_dist_k <= r_sense and in_fov:
                currently_in_scope[k] = True
                last_seen_slot[k] = t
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
                mat_lin = float(env.material_rcs_lin[k])
                echo_snr = snr_lin * mat_lin * p_tot * range_factor * max(gain_k, 0.06)
                per_obj_snr_db[k] = float(10.0 * np.log10(max(echo_snr, 1e-4)))
                last_echo_snr_db[k] = per_obj_snr_db[k]
                det_prob = float(1.0 - np.exp(-echo_snr / 1.8))

                if not ever_recognized[k]:
                    if echo_snr > 2.2 or (env.rng.random() < det_prob):
                        p_exist[k] = min(0.99, p_exist[k] + (0.58 if gain_k > 0.04 else 0.16))
                    if p_exist[k] >= 0.55:
                        ever_recognized[k] = True
                        newly_recognized_count += 1
                        init_std = 1.75 / np.sqrt(max(echo_snr, 0.35))
                        hat_pos[k] = pos_true_t[k] + env.rng.normal(0.0, init_std, size=3)
                        hat_vel[k] = vel_true_t[k] + env.rng.normal(0.0, init_std * 1.20, size=3)
                        pos_hist[k, 2] = hat_pos[k].copy()
                        obs_count[k] = 1
                        unc_pos[k] = 3.2
                        unc_vel[k] = 3.5
                else:
                    obs_count[k] += 1
                    meas_pos_std = 0.90 / np.sqrt(max(echo_snr * (bw_fm / cfg.bw_min_hz), 0.15))
                    meas_vel_std = 1.05 / np.sqrt(max(echo_snr * (t_cf / cfg.t_cf_min_sec), 0.15))
                    z_pos = pos_true_t[k] + env.rng.normal(0.0, meas_pos_std, size=3)
                    z_vel = vel_true_t[k] + env.rng.normal(0.0, meas_vel_std, size=3)

                    kalman_w = float(np.clip(echo_snr / (echo_snr + 2.2), 0.16, 0.84))
                    hat_pos[k] = (1.0 - kalman_w) * hat_pos[k] + kalman_w * z_pos
                    hat_vel[k] = (1.0 - kalman_w) * hat_vel[k] + kalman_w * z_vel

                    pos_hist[k, 0] = pos_hist[k, 1].copy()
                    pos_hist[k, 1] = pos_hist[k, 2].copy()
                    pos_hist[k, 2] = hat_pos[k].copy()
                    if obs_count[k] >= 3:
                        acc_fd = (pos_hist[k, 2] - 2.0 * pos_hist[k, 1] + pos_hist[k, 0]) / (dt ** 2)
                        hat_acc[k] = 0.65 * hat_acc[k] + 0.35 * np.clip(acc_fd, -18.0, 18.0)

                    prev_u = unc_pos[k] + unc_vel[k]
                    unc_pos[k] = max(0.18, (1.0 - 0.55 * kalman_w) * unc_pos[k])
                    unc_vel[k] = max(0.22, (1.0 - 0.50 * kalman_w) * unc_vel[k])
                    info_gain_step += max(0.0, prev_u - (unc_pos[k] + unc_vel[k]))

        n_in_scope_steps.append(int(np.sum(currently_in_scope)))
        n_recognized_steps.append(int(np.sum(ever_recognized)))

        step_reward = (
            4.5 * float(newly_recognized_count)
            + 0.45 * info_gain_step
            + (1.5 * (prev_frontier_dist - curr_frontier_dist) if n_rec_so_far < n_total else 0.0)
            - 0.40 * p_tot
            - 0.25 * step_dist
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
            per_obj_rho = np.zeros(n_total, dtype=np.float64)
            for idx_b, ok in enumerate(lobe_obj_indices):
                if ok >= 0:
                    per_obj_rho[ok] = lobe_rho[idx_b]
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
                    "per_obj_snr_db": per_obj_snr_db.copy(),
                    "per_obj_rho": per_obj_rho.copy(),
                    "lobe_az_rel": list(lobe_az_rel),
                    "lobe_el_rel": list(lobe_el_rel),
                    "lobe_kappa": list(lobe_kappa),
                    "lobe_rho": list(lobe_rho),
                    "lobe_obj_indices": list(lobe_obj_indices),
                }
            )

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
        _, _, _, val_preds_b = net.forward_stage1_traj(ego_b, obj_b, msk_b)
        c_loss = F.mse_loss(val_preds_b, ret_b)
        c_loss.backward()
        nn.utils.clip_grad_norm_(net.critic_net.parameters(), 1.0)
        net.critic_optimizer.step()

        net.actor_optimizer.zero_grad()
        z_attn_b2, _, mu_traj_b2, val_preds_b2 = net.forward_stage1_traj(ego_b, obj_b, msk_b)
        pw_b2, ap_b2, lead_b2 = net.forward_stage2_conditional_beam(z_attn_b2, nego_b, rsum_b, bmsk_b)
        adv_w = torch.clamp(ret_b.detach() - val_preds_b2.detach() + 1.0, 0.25, 2.5).unsqueeze(-1)
        stage1_loss = ((mu_traj_b2 - id_traj_b) ** 2 * adv_w).mean()
        stage2_loss = ((pw_b2 - id_pw_b) ** 2 * adv_w).mean() + ((ap_b2 - id_ap_b) ** 2 * adv_w).mean() + 0.02 * (lead_b2 ** 2).mean()
        (stage1_loss + stage2_loss).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        net.actor_optimizer.step()
        with torch.no_grad():
            net.traj_logstd.data[:] = np.clip(net.traj_logstd.data - 0.010, -1.85, -0.35)

    return {
        "n_recognized_final": int(np.sum(ever_recognized)),
        "ego_traj_len": ego_traj_len,
        "total_power_used": total_power_used,
        "total_reward": total_reward,
        "n_in_scope_steps": n_in_scope_steps,
        "n_recognized_steps": n_recognized_steps,
        "frames": frame_records,
    }


def render_opposite_reversal_gif(
    out_gif_path: str,
    env: ExtendedEgoSensingEnv,
    frames: List[Dict[str, Any]],
) -> str:
    obj_colors = ["#D95F02", "#E7298A", "#0F3E7D", "#1B7837", "#7570B3"]
    ego_path = np.array([f["ego_pos"] for f in frames])
    true_trajs = env.pos_traj
    r_sense = env.r_sense

    fig = plt.figure(figsize=(14.0, 7.6), dpi=105)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.25, 0.85], hspace=0.34, wspace=0.22)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax2d = fig.add_subplot(gs[0, 1])
    ax_tel = fig.add_subplot(gs[1, 1])

    theta_circle = np.linspace(0.0, 2.0 * np.pi, 90)
    slots_all = np.array([f["slot"] for f in frames])
    n_sc_all = np.array([f["n_in_scope"] for f in frames])
    p_tot_all = np.array([f["p_tot"] for f in frames])
    ego_vx_all = np.array([f["ego_vel"][0] for f in frames])

    def _update(idx: int) -> None:
        ax3d.cla()
        ax2d.cla()
        ax_tel.cla()

        f = frames[idx]
        t_slot = f["slot"]
        ego_p = f["ego_pos"]
        ego_v = f["ego_vel"]
        in_sc = f["currently_in_scope"]
        rec = f["ever_recognized"]

        _draw_wireframe_sphere(ax3d, ego_p, r_sense, color="#00838F", alpha=0.16)

        ax3d.plot(
            ego_path[: idx + 1, 0],
            ego_path[: idx + 1, 1],
            ego_path[: idx + 1, 2],
            color="#000000",
            linewidth=2.8,
            marker="s",
            markersize=4.5,
            label=f"Bat/UAV Path (Len={f['cum_traj_len']:.1f}m)",
        )
        # Creative 3D heading/velocity arrow on the bat/UAV
        if np.linalg.norm(ego_v) > 0.4:
            ax3d.quiver(
                ego_p[0], ego_p[1], ego_p[2],
                ego_v[0] * 0.45, ego_v[1] * 0.45, ego_v[2] * 0.45,
                color="#000000", linewidth=2.4,
            )

        for k in range(env.n_total):
            ax3d.plot(
                true_trajs[:, k, 0], true_trajs[:, k, 1], true_trajs[:, k, 2],
                color=obj_colors[k], linestyle=":", alpha=0.22, linewidth=1.1,
            )
            ax3d.plot(
                true_trajs[: idx + 1, k, 0], true_trajs[: idx + 1, k, 1], true_trajs[: idx + 1, k, 2],
                color=obj_colors[k], linewidth=2.2 if in_sc[k] else 1.2, alpha=0.95 if in_sc[k] else 0.45,
            )
            pk = f["pos_true_all"][k]
            st_lbl = "IN" if in_sc[k] else "OUT"
            ax3d.scatter(
                [pk[0]], [pk[1]], [pk[2]],
                color=obj_colors[k], marker="o" if in_sc[k] else "x",
                s=72 if in_sc[k] else 42,
                label=f"Obj{k+1} {env.order_names[k]} [{st_lbl}]",
            )
            if rec[k] and in_sc[k]:
                hk = f["pos_hat_all"][k]
                ax3d.scatter([hk[0]], [hk[1]], [hk[2]], color=obj_colors[k], marker="^", s=65, edgecolors="black")

        surfaces = _build_ego_centered_multi_lobe_surfaces(f, env.manifold, obj_colors, r_sense)
        for Xl, Yl, Zl, col_l, alp_l in surfaces:
            ax3d.plot_surface(Xl, Yl, Zl, color=col_l, alpha=alp_l * (0.5 + 0.5 * f["p_tot"]), linewidth=0)

        ax3d.set_xlim(-38, 42)
        ax3d.set_ylim(-22, 22)
        ax3d.set_zlim(-12, 12)
        ax3d.set_xlabel("X Range (m)")
        ax3d.set_ylabel("Y Cross-Range (m)")
        ax3d.set_zlabel("Z Elev (m)")
        phase_str = "ALL OUT! Reversing -> -X" if (f["n_in_scope"] == 0 and t_slot >= 6) else (
            "Locking Opposite Objects (Low Power)" if (ego_p[0] < -2.0 and f["n_in_scope"] > 0) else "Tracking Initial +X Targets"
        )
        ax3d.set_title(
            f"Opposite-Direction Reversal | Slot t={t_slot}/{len(frames)} | {phase_str}\n"
            f"In-Scope Now: {f['n_in_scope']}/5 | Recognized: {f['n_recognized']}/5 | Power P_t={f['p_tot']:.2f}",
            fontsize=9.2,
        )
        ax3d.view_init(elev=25, azim=-62 + 1.4 * idx)
        ax3d.legend(loc="upper left", fontsize=5.8, ncol=2)

        # Top-Right 2D Scope View
        cx = ego_p[0] + r_sense * np.cos(theta_circle)
        cy = ego_p[1] + r_sense * np.sin(theta_circle)
        ax2d.fill(cx, cy, color="#FFF3E0" if f["n_in_scope"] == 0 else "#E0F7FA", alpha=0.45)
        ax2d.plot(cx, cy, color="#E65100" if f["n_in_scope"] == 0 else "#00838F", linestyle="--", linewidth=1.8)

        for az_l, kap_l, rho_l, obj_k in zip(
            f["lobe_az_rel"], f["lobe_kappa"], f["lobe_rho"], f["lobe_obj_indices"]
        ):
            if rho_l <= 0.05:
                continue
            az_glob = az_l + f["ego_yaw"]
            bw_half = np.deg2rad(env.manifold.beamwidth_3db_deg(kap_l, env.cfg.n_y)) * 0.85
            ray_len = r_sense * min(0.95, 0.35 + 0.65 * rho_l * f["p_tot"])
            ang_fan = np.linspace(az_glob - bw_half, az_glob + bw_half, 18)
            poly_x = np.concatenate([[ego_p[0]], ego_p[0] + ray_len * np.cos(ang_fan), [ego_p[0]]])
            poly_y = np.concatenate([[ego_p[1]], ego_p[1] + ray_len * np.sin(ang_fan), [ego_p[1]]])
            b_col = obj_colors[obj_k] if obj_k >= 0 else "#00ACC1"
            ax2d.fill(poly_x, poly_y, color=b_col, alpha=0.28)

        ax2d.plot(ego_path[: idx + 1, 0], ego_path[: idx + 1, 1], color="black", linewidth=2.5, marker="s", markersize=4.5)
        ax2d.arrow(
            ego_p[0], ego_p[1], 4.5 * np.cos(f["ego_yaw"]), 4.5 * np.sin(f["ego_yaw"]),
            head_width=1.8, head_length=2.0, fc="black", ec="black", zorder=6,
        )

        for k in range(env.n_total):
            ax2d.plot(true_trajs[: idx + 1, k, 0], true_trajs[: idx + 1, k, 1], color=obj_colors[k], linewidth=1.9)
            pk = f["pos_true_all"][k]
            if in_sc[k]:
                ax2d.scatter([pk[0]], [pk[1]], color=obj_colors[k], edgecolors="black", marker="o", s=75, zorder=5)
                # Pulsing echo ring for creative visual feedback
                ring_r = 2.0 + 0.8 * ((idx + k) % 3)
                ax2d.plot(pk[0] + ring_r * np.cos(theta_circle), pk[1] + ring_r * np.sin(theta_circle),
                          color=obj_colors[k], alpha=0.45, linewidth=1.1)
            else:
                ax2d.scatter([pk[0]], [pk[1]], color=obj_colors[k], marker="x", s=50, linewidth=1.8)

        ax2d.set_xlim(-42, 42)
        ax2d.set_ylim(-24, 24)
        ax2d.set_aspect("equal", adjustable="box")
        ax2d.set_xlabel("Global X (m)")
        ax2d.set_ylabel("Global Y (m)")
        ax2d.set_title("Top-Down Scope: Front Objects Exit -> Opposite (-X) Objects Enter", fontsize=8.8)
        ax2d.grid(True, alpha=0.3)

        # Bottom-Right Live Telemetry Strip
        ax_tel.step(slots_all[: idx + 1], n_sc_all[: idx + 1], where="mid", color="#00838F", linewidth=2.2, label="In-Scope Count $N_{\\mathrm{scope}}(t)$")
        ax_tel.plot(slots_all[: idx + 1], p_tot_all[: idx + 1] * 4.0, color="#B94B19", linewidth=2.0, linestyle="-.", label="Transmit Power $P_t \\times 4$")
        ax_tel_r = ax_tel.twinx()
        ax_tel_r.plot(slots_all[: idx + 1], ego_vx_all[: idx + 1], color="#1B7837", linewidth=2.0, linestyle="--", label="Ego Velocity $v_x$ (m/s)")
        ax_tel_r.axhline(0.0, color="gray", linewidth=0.8, alpha=0.6)
        ax_tel_r.set_ylabel("Ego $v_x$ (m/s)", color="#1B7837", fontsize=8.2)
        ax_tel_r.set_ylim(-14, 10)
        ax_tel.set_xlim(1, len(frames))
        ax_tel.set_ylim(-0.2, 4.6)
        ax_tel.set_xlabel("Probing Slot $t$", fontsize=8.5)
        ax_tel.set_ylabel("Count / Scaled Power", fontsize=8.2)
        ax_tel.set_title("Live Telemetry: Scope Drop to 0 -> 180° Reversal -> Low-Power Lock", fontsize=8.8)
        ax_tel.grid(True, alpha=0.3)
        l1, lb1 = ax_tel.get_legend_handles_labels()
        l2, lb2 = ax_tel_r.get_legend_handles_labels()
        ax_tel.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=6.6)

    anim = FuncAnimation(fig, _update, frames=len(frames), interval=480)
    os.makedirs(os.path.dirname(os.path.abspath(out_gif_path)), exist_ok=True)
    anim.save(out_gif_path, writer=PillowWriter(fps=2))
    plt.close(fig)
    return out_gif_path


def render_material_snr_gif(
    out_gif_path: str,
    env: ExtendedEgoSensingEnv,
    frames: List[Dict[str, Any]],
) -> str:
    mat_colors = ["#37474F", "#795548", "#D95F02", "#1B7837", "#8E24AA"]
    mat_short = ["Steel (+6dB)", "Concrete (+1.5dB)", "Hardwood (-1.5dB)", "Foliage (-5.5dB)", "Foam (-9.5dB)"]
    ego_path = np.array([f["ego_pos"] for f in frames])
    true_trajs = env.pos_traj
    r_sense = env.r_sense

    fig = plt.figure(figsize=(14.0, 7.6), dpi=105)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.15, 0.95], hspace=0.34, wspace=0.25)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax2d = fig.add_subplot(gs[0, 1])
    ax_bar = fig.add_subplot(gs[1, 1])

    theta_circle = np.linspace(0.0, 2.0 * np.pi, 90)

    def _update(idx: int) -> None:
        ax3d.cla()
        ax2d.cla()
        ax_bar.cla()

        f = frames[idx]
        t_slot = f["slot"]
        ego_p = f["ego_pos"]
        in_sc = f["currently_in_scope"]
        snrs = f["per_obj_snr_db"]
        rhos = f["per_obj_rho"]

        _draw_wireframe_sphere(ax3d, ego_p, r_sense, color="#00838F", alpha=0.14)
        ax3d.plot(
            ego_path[: idx + 1, 0], ego_path[: idx + 1, 1], ego_path[: idx + 1, 2],
            color="#000000", linewidth=2.6, marker="s", markersize=4.5,
            label=f"Bat/UAV Path (P_t={f['p_tot']:.2f})",
        )

        for k in range(env.n_total):
            ax3d.plot(true_trajs[: idx + 1, k, 0], true_trajs[: idx + 1, k, 1], true_trajs[: idx + 1, k, 2],
                      color=mat_colors[k], linewidth=2.1)
            pk = f["pos_true_all"][k]
            snr_str = f"{snrs[k]:.1f}dB" if not np.isnan(snrs[k]) else "OUT"
            ax3d.scatter(
                [pk[0]], [pk[1]], [pk[2]],
                color=mat_colors[k], marker="o", s=78, edgecolors="black",
                label=f"{mat_short[k]} | SNR={snr_str}",
            )

        surfaces = _build_ego_centered_multi_lobe_surfaces(f, env.manifold, mat_colors, r_sense)
        for Xl, Yl, Zl, col_l, alp_l in surfaces:
            ax3d.plot_surface(Xl, Yl, Zl, color=col_l, alpha=alp_l, linewidth=0)

        ax3d.set_xlim(-2, 30)
        ax3d.set_ylim(-16, 16)
        ax3d.set_zlim(-10, 10)
        ax3d.set_xlabel("X Range (m)")
        ax3d.set_ylabel("Y Cross-Range (m)")
        ax3d.set_zlabel("Z Elev (m)")
        ax3d.set_title(
            f"Material-Dependent Returning Echo SNR & Adaptive Beam Bending | Slot t={t_slot}/{len(frames)}\n"
            f"Recognized: {f['n_recognized']}/5 | Total Power P_t={f['p_tot']:.2f} | Path={f['cum_traj_len']:.1f}m",
            fontsize=9.2,
        )
        ax3d.view_init(elev=25, azim=-55 + 1.5 * idx)
        ax3d.legend(loc="upper left", fontsize=6.0, ncol=2)

        # Top-Right 2D Scope with Echo Wavefront Rings proportional to returning SNR
        cx = ego_p[0] + r_sense * np.cos(theta_circle)
        cy = ego_p[1] + r_sense * np.sin(theta_circle)
        ax2d.fill(cx, cy, color="#E0F7FA", alpha=0.40)
        ax2d.plot(cx, cy, color="#00838F", linestyle="--", linewidth=1.6)

        for az_l, kap_l, rho_l, obj_k in zip(
            f["lobe_az_rel"], f["lobe_kappa"], f["lobe_rho"], f["lobe_obj_indices"]
        ):
            if rho_l <= 0.04:
                continue
            az_glob = az_l + f["ego_yaw"]
            bw_half = np.deg2rad(env.manifold.beamwidth_3db_deg(kap_l, env.cfg.n_y)) * 0.85
            ray_len = r_sense * min(0.95, 0.35 + 0.70 * rho_l)
            ang_fan = np.linspace(az_glob - bw_half, az_glob + bw_half, 18)
            poly_x = np.concatenate([[ego_p[0]], ego_p[0] + ray_len * np.cos(ang_fan), [ego_p[0]]])
            poly_y = np.concatenate([[ego_p[1]], ego_p[1] + ray_len * np.sin(ang_fan), [ego_p[1]]])
            b_col = mat_colors[obj_k] if obj_k >= 0 else "#00ACC1"
            ax2d.fill(poly_x, poly_y, color=b_col, alpha=0.30)

        ax2d.plot(ego_path[: idx + 1, 0], ego_path[: idx + 1, 1], color="black", linewidth=2.4, marker="s", markersize=4.5)
        for k in range(env.n_total):
            pk = f["pos_true_all"][k]
            ax2d.scatter([pk[0]], [pk[1]], color=mat_colors[k], edgecolors="black", s=75, zorder=5)
            if in_sc[k] and not np.isnan(snrs[k]):
                # Larger, brighter pulsing wavefront rings for stronger material echo!
                n_rings = 3 if snrs[k] > 12.0 else (2 if snrs[k] > 4.0 else 1)
                for rr in range(1, n_rings + 1):
                    rad = 1.1 * rr + 0.35 * (idx % 3)
                    ax2d.plot(pk[0] + rad * np.cos(theta_circle), pk[1] + rad * np.sin(theta_circle),
                              color=mat_colors[k], alpha=0.55 / rr, linewidth=1.4)

        ax2d.set_xlim(-4, 32)
        ax2d.set_ylim(-18, 18)
        ax2d.set_aspect("equal", adjustable="box")
        ax2d.set_xlabel("Global X (m)")
        ax2d.set_ylabel("Global Y (m)")
        ax2d.set_title("2D Scope: Echo Wavefront Rings Scaled by Material Returning SNR", fontsize=8.8)
        ax2d.grid(True, alpha=0.3)

        # Bottom-Right Live Material SNR (dB) vs Allocated Beam Power Share (%)
        y_idx = np.arange(env.n_total)
        snr_vals = [float(snrs[k]) if not np.isnan(snrs[k]) else 0.0 for k in range(env.n_total)]
        rho_pct = [float(rhos[k] * 100.0) for k in range(env.n_total)]

        h_b = 0.36
        ax_bar.barh(y_idx + h_b / 2, snr_vals, height=h_b, color=mat_colors, alpha=0.88, label="Returning Echo SNR (dB)")
        ax_bar.barh(y_idx - h_b / 2, rho_pct, height=h_b, color="#00ACC1", alpha=0.68, hatch="//", edgecolor="black", label="Allocated Beam Power (%)")
        ax_bar.set_yticks(y_idx)
        ax_bar.set_yticklabels(mat_short, fontsize=8.0)
        ax_bar.set_xlim(-4, 48)
        ax_bar.set_xlabel("Returning SNR (dB)  |  Allocated Beam Share (%)")
        ax_bar.set_title("Adaptive Power Allocation: More Power -> Low-SNR Absorptive Materials", fontsize=8.8)
        ax_bar.grid(True, alpha=0.3, axis="x")
        ax_bar.legend(loc="lower right", fontsize=7.0)

    anim = FuncAnimation(fig, _update, frames=len(frames), interval=500)
    os.makedirs(os.path.dirname(os.path.abspath(out_gif_path)), exist_ok=True)
    anim.save(out_gif_path, writer=PillowWriter(fps=2))
    plt.close(fig)
    return out_gif_path


def run_extended_scenarios_suite(out_dir: str, seed: int = 2026) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = Kinematic3DConfig(ref_snr_db=15.0)

    net = AutoregressiveTrajectoryBeamNet(n_max=5, d_model=48, lr_actor=8.0e-3, lr_critic=8.0e-3)
    env_tr = ExtendedEgoSensingEnv(cfg, scenario_mode="opposite_reversal", r_sense=26.0, rng=rng)

    # Train one unified PyTorch model across both new scenarios + original mixed-order scenes
    modes = ["opposite_reversal", "material_rcs", "mixed_default"]
    for ep in range(180):
        mode_ep = modes[ep % len(modes)]
        snr_ep = 12.0 if mode_ep == "material_rcs" else 14.5
        env_tr.reset(snr_db=snr_ep, fixed_showcase=False, scenario_mode=mode_ep)
        run_extended_episode(env_tr, cfg, net, train_mode=True, record_frames=False)

    # Evaluate Scenario A: Opposite-Direction Reversal
    env_rev = ExtendedEgoSensingEnv(cfg, scenario_mode="opposite_reversal", r_sense=26.0, rng=np.random.default_rng(seed + 101))
    env_rev.reset(snr_db=15.0, fixed_showcase=True, scenario_mode="opposite_reversal")
    res_rev = run_extended_episode(env_rev, cfg, net, train_mode=False, record_frames=True)
    gif5_path = os.path.join(out_dir, "gif5_opposite_direction_reversal.gif")
    render_opposite_reversal_gif(gif5_path, env_rev, res_rev["frames"])

    # Evaluate Scenario B: Material-Dependent Returning SNR
    env_mat = ExtendedEgoSensingEnv(cfg, scenario_mode="material_rcs", r_sense=26.0, rng=np.random.default_rng(seed + 202))
    env_mat.reset(snr_db=12.0, fixed_showcase=True, scenario_mode="material_rcs")
    res_mat = run_extended_episode(env_mat, cfg, net, train_mode=False, record_frames=True)
    gif6_path = os.path.join(out_dir, "gif6_material_rcs_snr_beamforming.gif")
    render_material_snr_gif(gif6_path, env_mat, res_mat["frames"])

    # Diagnostic summary figure fig12
    fig12, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2))
    slots_rev = np.array([f["slot"] for f in res_rev["frames"]])
    n_sc_rev = [f["n_in_scope"] for f in res_rev["frames"]]
    p_rev = [f["p_tot"] for f in res_rev["frames"]]
    vx_rev = [f["ego_vel"][0] for f in res_rev["frames"]]

    ax1.step(slots_rev, n_sc_rev, where="mid", color="#00838F", linewidth=2.3, marker="o", label="In-Scope Count $N_{\\mathrm{scope}}(t)$")
    ax1.plot(slots_rev, [p * 4.0 for p in p_rev], color="#B94B19", linewidth=2.1, linestyle="-.", label="Transmit Power $P_t \\times 4$")
    ax1_r = ax1.twinx()
    ax1_r.plot(slots_rev, vx_rev, color="#1B7837", linewidth=2.1, linestyle="--", label="Ego Velocity $v_x$ (m/s)")
    ax1_r.axhline(0.0, color="gray", linewidth=0.8)
    ax1.set_xlabel("Probing Slot $t$")
    ax1.set_ylabel("Count / Scaled Power")
    ax1_r.set_ylabel("Ego $v_x$ (m/s)", color="#1B7837")
    ax1.set_title("(a) Opposite-Direction Reversal: Scope Drop to 0 -> -X Pursuit -> Power Drop", fontsize=10.0)
    ax1.grid(True, alpha=0.3)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.6)

    mat_labels = ["Steel\n(+6dB)", "Concrete\n(+1.5dB)", "Hardwood\n(-1.5dB)", "Foliage\n(-5.5dB)", "Foam\n(-9.5dB)"]
    mean_snr_mat = np.nanmean(np.array([f["per_obj_snr_db"] for f in res_mat["frames"][2:]]), axis=0)
    mean_rho_mat = np.mean(np.array([f["per_obj_rho"] for f in res_mat["frames"][2:]]), axis=0) * 100.0
    x_m = np.arange(5)
    ax2.bar(x_m - 0.18, mean_snr_mat, width=0.36, color="#0F3E7D", label="Mean Returning Echo SNR (dB)")
    ax2.bar(x_m + 0.18, mean_rho_mat, width=0.36, color="#D95F02", label="Mean Allocated Beam Power (%)")
    ax2.set_xticks(x_m)
    ax2.set_xticklabels(mat_labels, fontsize=8.4)
    ax2.set_ylabel("Returning SNR (dB) / Beam Share (%)")
    ax2.set_title("(b) Material RCS Effect: Returning SNR vs. Adaptive Beam Power Share", fontsize=10.0)
    ax2.grid(True, alpha=0.3, axis="y")
    ax2.legend(loc="upper right", fontsize=8.0)

    plt.tight_layout()
    fig12_png = os.path.join(out_dir, "fig12_reversal_and_material_snr_analysis.png")
    fig12_pdf = os.path.join(out_dir, "fig12_reversal_and_material_snr_analysis.pdf")
    plt.savefig(fig12_png, bbox_inches="tight", dpi=220)
    plt.savefig(fig12_pdf, bbox_inches="tight")
    plt.close(fig12)

    return {
        "gif5_path": gif5_path,
        "gif6_path": gif6_path,
        "fig12_png": fig12_png,
        "fig12_pdf": fig12_pdf,
        "rev_summary": {
            "n_rec_final": res_rev["n_recognized_final"],
            "n_in_scope_steps": res_rev["n_in_scope_steps"],
            "ego_vx_steps": [round(float(f["ego_vel"][0]), 2) for f in res_rev["frames"]],
            "p_tot_steps": [round(float(f["p_tot"]), 2) for f in res_rev["frames"]],
            "ego_traj_len": round(float(res_rev["ego_traj_len"]), 2),
            "total_power": round(float(res_rev["total_power_used"]), 2),
        },
        "mat_summary": {
            "n_rec_final": res_mat["n_recognized_final"],
            "mean_snr_db": [round(float(x), 2) for x in mean_snr_mat],
            "mean_beam_share_pct": [round(float(x), 1) for x in mean_rho_mat],
            "final_pos_err": [round(float(x), 2) for x in res_mat["frames"][-1]["per_all_pos_err"]],
        },
    }


if __name__ == "__main__":
    out_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "output"))
    res = run_extended_scenarios_suite(out_dir, seed=2026)
    print("Extended Scenarios Completed!")
    print("GIF 5:", res["gif5_path"])
    print("GIF 6:", res["gif6_path"])
    print("Fig 12:", res["fig12_png"])
    print("Reversal Summary:", res["rev_summary"])
    print("Material RCS Summary:", res["mat_summary"])
