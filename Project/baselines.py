#!/usr/bin/env python3
"""
================================================================================
SECTION 4: CLASSICAL & MYOPIC SIGNAL PROCESSING BASELINES (baselines.py)
================================================================================
Implements the 3 non-RL baselines from Table 2 and Section 5.1 of the specification:
  1. `UniformCodebookSweepBaseline`: Uniformly scans the angular FoV [-Phi_max, +Phi_max]
     with T narrow codebook beams and constant pulse bandwidth/power.
  2. `HierarchicalBisectionBaseline`: Multi-resolution binary tree search that divides
     the angular sector in half at each step based on maximum echo energy.
  3. `GreedyOneStepCRBBaseline`: Myopic cognitive radar controller that greedily
     minimizes the one-step conditional Position Cramér-Rao Bound (CRB) at the
     current MAP point estimate (demonstrating vulnerability to multipath clutter ghosts).
================================================================================
"""

from typing import Dict, Any
import numpy as np
from config import SystemConfig, RLConfig
from environment import BiomimeticEcholocationEnv
from belief_models import VariationalGMMBeliefNet


class UniformCodebookSweepBaseline:
    """
    Classical Non-Adaptive Codebook Sweep:
    Sequentially sweeps T fixed-width beams uniformly across [-Phi_max, +Phi_max]
    with fixed power P_0 = E_total / T and medium bandwidth.
    """

    def __init__(self, sys_cfg: SystemConfig, rl_cfg: RLConfig):
        self.sys_cfg = sys_cfg
        self.rl_cfg = rl_cfg
        self.sweep_angles = np.linspace(
            -0.82 * sys_cfg.phi_max_rad, 0.82 * sys_cfg.phi_max_rad, sys_cfg.horizon_t
        )

    def run_episode(self, env: BiomimeticEcholocationEnv, rng: np.random.Generator) -> Dict[str, Any]:
        belief = VariationalGMMBeliefNet(self.sys_cfg, self.rl_cfg, rng)
        belief.reset()
        _, prev_logdet, pos_est = belief.get_total_covariance_and_logdet()

        for t in range(self.sys_cfg.horizon_t):
            psi_norm = float(self.sweep_angles[t] / self.sys_cfg.phi_max_rad)
            # Fixed medium beam (kappa ~ 0.45), fixed medium bandwidth, uniform power
            norm_action = np.array([psi_norm, -0.25, -0.20, 0.0], dtype=np.float64)
            _, _, _, info = env.step(
                norm_action, prev_logdet, prev_logdet, 0.5, 0.5, pos_est
            )
            belief.update(
                info["psi_t"],
                info["kappa_t"],
                info["bw_t"],
                info["p_t"],
                info["y_t"],
                info["sigma_z2"],
                t + 1,
            )
            _, prev_logdet, pos_est = belief.get_total_covariance_and_logdet()

        r_final, phi_final = pos_est
        x_err = r_final * np.cos(phi_final) - env.target_r * np.cos(env.target_phi)
        y_err = r_final * np.sin(phi_final) - env.target_r * np.sin(env.target_phi)
        cart_rmse = float(np.sqrt(x_err ** 2 + y_err ** 2))
        return {"cart_rmse": cart_rmse, "r_hat": r_final, "phi_hat": phi_final}


class HierarchicalBisectionBaseline:
    """
    Classical Multi-Resolution Hierarchical Beam Search (Chiu et al., IEEE JSAC 2019):
    Divides the angular uncertainty interval in half every pair of probing steps,
    locking onto the sub-sector with the larger received echo energy.
    Vulnerability: A single noise spike or clutter reflection in an early wide-beam
    step permanently sends the binary tree down the wrong branch!
    """

    def __init__(self, sys_cfg: SystemConfig, rl_cfg: RLConfig):
        self.sys_cfg = sys_cfg
        self.rl_cfg = rl_cfg

    def run_episode(self, env: BiomimeticEcholocationEnv, rng: np.random.Generator) -> Dict[str, Any]:
        phi_low = -0.85 * self.sys_cfg.phi_max_rad
        phi_high = 0.85 * self.sys_cfg.phi_max_rad
        r_est = 0.5 * (self.sys_cfg.r_min + self.sys_cfg.r_max)
        phi_est = 0.0

        t = 0
        level = 0
        while t < self.sys_cfg.horizon_t:
            mid = 0.5 * (phi_low + phi_high)
            quarter = 0.25 * (phi_high - phi_low)
            left_angle = mid - quarter
            right_angle = mid + quarter
            kappa_norm = min(0.85, -0.75 + 0.38 * level)
            bw_norm = min(0.85, -0.60 + 0.35 * level)

            # Probe left sub-sector with path-loss-compensated energy detector
            a_left = np.array([left_angle / self.sys_cfg.phi_max_rad, kappa_norm, bw_norm, 0.0])
            _, _, _, info_l = env.step(a_left, 0.0, 0.0, 0.5, 0.5, (r_est, phi_est))
            comp_l = info_l["power_profile"] * ((self.sys_cfg.range_grid / self.sys_cfg.r_ref) ** 2.8)
            e_left = float(np.max(comp_l))
            r_left = float(self.sys_cfg.range_grid[int(np.argmax(comp_l))])
            t += 1
            if t >= self.sys_cfg.horizon_t:
                break

            # Probe right sub-sector
            a_right = np.array([right_angle / self.sys_cfg.phi_max_rad, kappa_norm, bw_norm, 0.0])
            _, _, _, info_r = env.step(a_right, 0.0, 0.0, 0.5, 0.5, (r_est, phi_est))
            comp_r = info_r["power_profile"] * ((self.sys_cfg.range_grid / self.sys_cfg.r_ref) ** 2.8)
            e_right = float(np.max(comp_r))
            r_right = float(self.sys_cfg.range_grid[int(np.argmax(comp_r))])
            t += 1

            if e_left >= e_right:
                phi_high = mid
                phi_est = left_angle
                r_est = r_left
            else:
                phi_low = mid
                phi_est = right_angle
                r_est = r_right
            level += 1

        x_err = r_est * np.cos(phi_est) - env.target_r * np.cos(env.target_phi)
        y_err = r_est * np.sin(phi_est) - env.target_r * np.sin(env.target_phi)
        cart_rmse = float(np.sqrt(x_err ** 2 + y_err ** 2))
        return {"cart_rmse": cart_rmse, "r_hat": r_est, "phi_hat": phi_est}


class GreedyOneStepCRBBaseline:
    """
    Myopic One-Step Fisher / CRB Optimization Baseline (Section 1.1, Item 2):
    At each slot t, greedily selects a narrow high-gain pencil beam pointed directly
    at the current highest posterior peak hat{theta}_{t-1} to minimize the conditional
    one-step Position Error Bound CRB(hat{theta}_{t-1}).
    Demonstrates why non-myopic RL is necessary: when an early observation picks up
    a clutter ghost or side-lobe peak, Greedy CRB locks a narrow pencil beam onto
    the ghost and fails to discover the true target.
    """

    def __init__(self, sys_cfg: SystemConfig, rl_cfg: RLConfig):
        self.sys_cfg = sys_cfg
        self.rl_cfg = rl_cfg

    def run_episode(self, env: BiomimeticEcholocationEnv, rng: np.random.Generator) -> Dict[str, Any]:
        belief = VariationalGMMBeliefNet(self.sys_cfg, self.rl_cfg, rng)
        belief.reset()
        _, prev_logdet, pos_est = belief.get_total_covariance_and_logdet()

        greedy_phi = 0.0
        greedy_r = 0.5 * (self.sys_cfg.r_min + self.sys_cfg.r_max)

        for t in range(self.sys_cfg.horizon_t):
            if t == 0:
                norm_action = np.array([-0.25, -0.75, -0.65, 0.1], dtype=np.float64)
            elif t == 1:
                norm_action = np.array([0.25, -0.75, -0.65, 0.1], dtype=np.float64)
            else:
                # Myopically select narrow pencil beam (kappa -> 0.9) at current greedy peak
                norm_action = np.array(
                    [greedy_phi / self.sys_cfg.phi_max_rad, 0.80, 0.70, 0.05], dtype=np.float64
                )

            _, _, _, info = env.step(
                norm_action, prev_logdet, prev_logdet, 0.5, 0.5, (greedy_r, greedy_phi)
            )
            belief.update(
                info["psi_t"],
                info["kappa_t"],
                info["bw_t"],
                info["p_t"],
                info["y_t"],
                info["sigma_z2"],
                t + 1,
            )
            _, prev_logdet, (greedy_r, greedy_phi) = belief.get_total_covariance_and_logdet()

        x_err = greedy_r * np.cos(greedy_phi) - env.target_r * np.cos(env.target_phi)
        y_err = greedy_r * np.sin(greedy_phi) - env.target_r * np.sin(env.target_phi)
        cart_rmse = float(np.sqrt(x_err ** 2 + y_err ** 2))
        return {"cart_rmse": cart_rmse, "r_hat": greedy_r, "phi_hat": greedy_phi}
