#!/usr/bin/env python3
"""
================================================================================
SECTION 2: BELIEF-STATE NEURAL ARCHITECTURES (belief_models.py)
================================================================================
Implements the two competing belief-state neural architectures from Section 4.1:
  1. `VariationalGMMBeliefNet` (Proposed Flagship Gen-Belief, Eq. 7):
     Combines physics-informed Bayesian matched-filter likelihoods with a trainable
     2-hidden-layer SiLU Neural Hyper-Encoder (`VariationalBeliefEncoderMLP` from
     `neural_nets.py`) that maps raw echo profiles |y_t|^2 and actions a_t to
     adaptive variational likelihood temperature tau_phi(y_t, a_t), clutter gate
     gamma_phi(y_t, a_t), and residual mode refinements Delta_mu_phi, outputting
     the 5M-dimensional belief vector xi_t and exact Law-of-Total-Covariance
     matrix Sigma_bar_t (Eq. 8).
  2. `RecurrentHistoryLSTM` (Literature Baseline from Sohrabi et al., IEEE JSAC 2022):
     Summarizes raw observation-action history H_t = {(a_tau, o_tau)}_{tau=1}^t into
     a 4-gate LSTM hidden state h_t in R^{d_h} coupled with a 2-hidden-layer MLP
     regression readout head (`MLPWithAdam`).
================================================================================
"""

from typing import Tuple, List
import numpy as np
from config import SystemConfig, RLConfig
from environment import PhasedArrayManifold
from neural_nets import MLPWithAdam, VariationalBeliefEncoderMLP


class VariationalGMMBeliefNet:
    """
    Proposed Generative Belief-Space Tracker (Gen-Belief) parameterizing the 2D
    range-angle posterior b_t(r, phi) as an M-component Gaussian Mixture Model:
        q_phi(theta | H_t) = sum_{m=1}^M pi_{t,m} N(theta ; mu_{t,m}, diag(sigma_{r,t,m}^2, sigma_{phi,t,m}^2))
    equipped with a 2-hidden-layer Neural Hyper-Encoder (`VariationalBeliefEncoderMLP`).
    """

    def __init__(self, sys_cfg: SystemConfig, rl_cfg: RLConfig, rng: np.random.Generator):
        self.sys_cfg = sys_cfg
        self.rl_cfg = rl_cfg
        self.rng = rng
        self.m_modes = rl_cfg.n_gmm_modes
        self.manifold = PhasedArrayManifold(sys_cfg)

        self.phi_grid = np.linspace(-sys_cfg.phi_max_rad, sys_cfg.phi_max_rad, rl_cfg.n_angle_hypotheses)
        self.r_grid = sys_cfg.range_grid
        self.r_mid = 0.5 * (sys_cfg.r_min + self.sys_cfg.r_max)
        self.stc_path_factor = (sys_cfg.r_ref / self.r_mid) ** 2

        # Neural Hyper-Encoder MLP q_phi(tau, gamma, Delta_mu | y_t, a_t)
        self.encoder_mlp = VariationalBeliefEncoderMLP(
            m_range_bins=sys_cfg.m_range_bins,
            m_modes=self.m_modes,
            rng=rng,
            lr=2.5e-3,
        )

        self.pi_t = np.ones(self.m_modes, dtype=np.float64) / self.m_modes
        self.mu_r_t = np.zeros(self.m_modes, dtype=np.float64)
        self.mu_phi_t = np.zeros(self.m_modes, dtype=np.float64)
        self.sigma_r_t = np.zeros(self.m_modes, dtype=np.float64)
        self.sigma_phi_t = np.zeros(self.m_modes, dtype=np.float64)

        self.log_post_grid = np.zeros((sys_cfg.m_range_bins, rl_cfg.n_angle_hypotheses), dtype=np.float64)
        self.reset()

    def reset(self) -> np.ndarray:
        self.log_post_grid.fill(0.0)
        self.pi_t = np.ones(self.m_modes, dtype=np.float64) / self.m_modes

        sector_centers = np.linspace(
            -0.82 * self.sys_cfg.phi_max_rad, 0.82 * self.sys_cfg.phi_max_rad, self.m_modes
        )
        self.mu_phi_t = sector_centers.copy()
        self.mu_r_t = np.full(self.m_modes, self.r_mid, dtype=np.float64)
        self.sigma_r_t = np.full(self.m_modes, 0.28 * (self.sys_cfg.r_max - self.sys_cfg.r_min), dtype=np.float64)
        self.sigma_phi_t = np.full(
            self.m_modes, 1.35 * self.sys_cfg.phi_max_rad / self.m_modes, dtype=np.float64
        )
        return self.get_belief_vector()

    def update(
        self,
        psi_t: float,
        kappa_t: float,
        bw_t: float,
        p_t: float,
        y_t: np.ndarray,
        sigma_z2: float,
        step_idx: int,
    ) -> np.ndarray:
        """
        Performs the Variational Bayesian Belief Update given action (psi_t, kappa_t, bw_t, p_t)
        and STC-normalized range-compressed echo y_t in C^{M_r}, modulated by the
        2-hidden-layer Neural Hyper-Encoder `self.encoder_mlp`.
        """
        g_phi = self.manifold.two_way_array_gain(psi_t, kappa_t, self.phi_grid)
        g_peak = float(np.max(g_phi)) + 1e-12
        g_norm = g_phi / g_peak

        expected_peak_power = (
            p_t * (self.stc_path_factor ** 2) * (g_peak ** 2) * self.sys_cfg.sigma_alpha_sq + sigma_z2
        )
        obs_power = np.abs(y_t) ** 2
        normalized_match_r = obs_power / max(expected_peak_power, 1e-12)

        # Forward pass through the Variational Hyper-Encoder MLP
        norm_act_4d = np.array(
            [
                psi_t / self.sys_cfg.phi_max_rad,
                (kappa_t - self.sys_cfg.kappa_min) / (self.sys_cfg.kappa_max - self.sys_cfg.kappa_min),
                (bw_t - self.sys_cfg.bw_min_hz) / (self.sys_cfg.bw_max_hz - self.sys_cfg.bw_min_hz),
                (p_t - self.sys_cfg.p_min) / (self.sys_cfg.p_max - self.sys_cfg.p_min),
            ],
            dtype=np.float64,
        )
        tau_mlp, clutter_gate_mlp, delta_phi_mlp = self.encoder_mlp.encode(normalized_match_r, norm_act_4d)

        bw_ratio = self.sys_cfg.bw_max_hz / max(bw_t, self.sys_cfg.bw_min_hz)
        half_w = int(np.clip(np.round(0.45 * bw_ratio), 1, 4))
        if half_w > 1:
            k_idx = np.arange(-half_w, half_w + 1, dtype=np.float64)
            kern = np.exp(-0.5 * (k_idx / (0.45 * bw_ratio)) ** 2)
            kern /= np.sum(kern)
            match_smoothed = np.convolve(normalized_match_r, kern, mode="same")
        else:
            match_smoothed = normalized_match_r

        noise_ratio_thresh = sigma_z2 / max(expected_peak_power, 1e-12)
        signal_detectability = float(expected_peak_power / max(sigma_z2, 1e-12))
        snr_trust = float(np.clip(np.log10(1.0 + signal_detectability) / 2.2, 0.15, 1.5))
        bw_confidence = 0.50 + 0.85 * (
            (bw_t - self.sys_cfg.bw_min_hz) / (self.sys_cfg.bw_max_hz - self.sys_cfg.bw_min_hz)
        )

        excess_match = np.clip(match_smoothed - clutter_gate_mlp * noise_ratio_thresh, 0.0, 1.45)
        beam_focus = g_norm ** 1.85

        log_likelihood = tau_mlp * snr_trust * bw_confidence * (
            3.50 * excess_match[:, None] * beam_focus[None, :]
            - 0.72 * (beam_focus[None, :] ** 1.3) * (match_smoothed[:, None] < (0.30 + 0.8 * noise_ratio_thresh))
        )

        self.log_post_grid = 0.96 * self.log_post_grid + log_likelihood
        self.log_post_grid -= np.max(self.log_post_grid)
        post_grid = np.exp(np.clip(self.log_post_grid, -30.0, 0.0))
        post_grid /= np.sum(post_grid) + 1e-15

        sector_slices = np.array_split(np.arange(self.rl_cfg.n_angle_hypotheses), self.m_modes)
        res_r_floor = (self.sys_cfg.speed_of_light / (2.0 * bw_t)) * 0.20
        res_phi_floor = np.deg2rad(self.manifold.approximate_3db_beamwidth_deg(kappa_t)) * 0.14

        sector_scores = np.zeros(self.m_modes, dtype=np.float64)
        for m, idx_slice in enumerate(sector_slices):
            sub_log = self.log_post_grid[:, idx_slice]
            sub_post = post_grid[:, idx_slice]
            mass_m = float(np.sum(sub_post)) + 1e-12
            peak_log_m = float(np.max(sub_log))
            sector_scores[m] = peak_log_m + 0.35 * np.log(mass_m)

            sub_r_w = np.sum(sub_post, axis=1) / mass_m
            sub_phi_w = np.sum(sub_post, axis=0) / mass_m
            phi_sub = self.phi_grid[idx_slice]

            local_r_idx, local_phi_idx = np.unravel_index(np.argmax(sub_log), sub_log.shape)
            peak_r = float(self.r_grid[local_r_idx])
            peak_phi = float(phi_sub[local_phi_idx])

            mean_r = float(np.sum(sub_r_w * self.r_grid))
            mean_phi = float(np.sum(sub_phi_w * phi_sub))

            self.mu_r_t[m] = 0.82 * peak_r + 0.18 * mean_r
            self.mu_phi_t[m] = np.clip(
                0.82 * peak_phi + 0.18 * mean_phi + delta_phi_mlp[m],
                -self.sys_cfg.phi_max_rad,
                self.sys_cfg.phi_max_rad,
            )

            var_r = float(np.sum(sub_r_w * ((self.r_grid - self.mu_r_t[m]) ** 2)))
            var_phi = float(np.sum(sub_phi_w * ((phi_sub - self.mu_phi_t[m]) ** 2)))

            self.sigma_r_t[m] = float(np.clip(np.sqrt(var_r + res_r_floor ** 2), 0.12, 14.0))
            self.sigma_phi_t[m] = float(np.clip(np.sqrt(var_phi + res_phi_floor ** 2), 0.003, 0.45))

        sector_scores -= np.max(sector_scores)
        self.pi_t = np.exp(np.clip(sector_scores, -20.0, 0.0))
        self.pi_t /= np.sum(self.pi_t)
        return self.get_belief_vector()

    def online_variational_step(self, target_r: float, target_phi: float, lr: float = 0.005) -> float:
        log_probs = np.zeros(self.m_modes, dtype=np.float64)
        for m in range(self.m_modes):
            dr = (target_r - self.mu_r_t[m]) / self.sigma_r_t[m]
            dphi = (target_phi - self.mu_phi_t[m]) / self.sigma_phi_t[m]
            log_norm = -np.log(2.0 * np.pi * self.sigma_r_t[m] * self.sigma_phi_t[m])
            log_probs[m] = np.log(max(self.pi_t[m], 1e-12)) + log_norm - 0.5 * (dr ** 2 + dphi ** 2)
        max_lp = np.max(log_probs)
        log_q = float(max_lp + np.log(np.sum(np.exp(log_probs - max_lp))))

        best_m = int(np.argmax(self.pi_t))
        err_phi = float(self.mu_phi_t[best_m] - target_phi)
        self.encoder_mlp.step_elbo_gradient(err_phi, best_m)
        return -log_q

    def get_total_covariance_and_logdet(self) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        mu_bar_r = float(np.sum(self.pi_t * self.mu_r_t))
        mu_bar_phi = float(np.sum(self.pi_t * self.mu_phi_t))

        cov_bar = np.zeros((2, 2), dtype=np.float64)
        for m in range(self.m_modes):
            sigma_m = np.diag([self.sigma_r_t[m] ** 2, (self.mu_r_t[m] * self.sigma_phi_t[m]) ** 2])
            diff = np.array(
                [self.mu_r_t[m] - mu_bar_r, self.mu_r_t[m] * (self.mu_phi_t[m] - mu_bar_phi)],
                dtype=np.float64,
            )
            cov_bar += self.pi_t[m] * (sigma_m + np.outer(diff, diff))

        cov_bar += 1e-4 * np.eye(2)
        sign, logdet = np.linalg.slogdet(cov_bar)
        logdet_val = float(logdet) if sign > 0 else -10.0

        r_idx, phi_idx = np.unravel_index(np.argmax(self.log_post_grid), self.log_post_grid.shape)
        r_est = float(self.r_grid[r_idx])
        phi_est = float(self.phi_grid[phi_idx])

        if 0 < r_idx < len(self.r_grid) - 1:
            y0, y1, y2 = (
                self.log_post_grid[r_idx - 1, phi_idx],
                self.log_post_grid[r_idx, phi_idx],
                self.log_post_grid[r_idx + 1, phi_idx],
            )
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-9:
                delta_r = 0.5 * (y0 - y2) / denom
                dr_step = self.r_grid[1] - self.r_grid[0]
                r_est += float(np.clip(delta_r, -0.5, 0.5) * dr_step)

        if 0 < phi_idx < len(self.phi_grid) - 1:
            p0, p1, p2 = (
                self.log_post_grid[r_idx, phi_idx - 1],
                self.log_post_grid[r_idx, phi_idx],
                self.log_post_grid[r_idx, phi_idx + 1],
            )
            denom_p = p0 - 2.0 * p1 + p2
            if abs(denom_p) > 1e-9:
                delta_p = 0.5 * (p0 - p2) / denom_p
                dphi_step = self.phi_grid[1] - self.phi_grid[0]
                phi_est += float(np.clip(delta_p, -0.5, 0.5) * dphi_step)

        return cov_bar, logdet_val, (r_est, phi_est)

    def get_belief_vector(self) -> np.ndarray:
        r_span = 0.5 * (self.sys_cfg.r_max - self.sys_cfg.r_min)
        mu_r_norm = (self.mu_r_t - self.r_mid) / r_span
        mu_phi_norm = self.mu_phi_t / self.sys_cfg.phi_max_rad
        sig_r_norm = np.log(self.sigma_r_t) / 3.0
        sig_phi_norm = np.log(self.sigma_phi_t + 1e-4) / 4.0
        return np.concatenate([self.pi_t, mu_r_norm, mu_phi_norm, sig_r_norm, sig_phi_norm])


class RecurrentHistoryLSTM:
    """
    Architecture Ablation Baseline (Sohrabi et al., IEEE JSAC 2022):
    Replaces explicit Bayesian belief tracking with a Recurrent 4-Gate LSTM Neural Network
    summarizing raw action-observation history H_t = {(a_tau, o_tau)}_{tau=1}^t
    into hidden state h_t in R^{d_h}, followed by a 2-hidden-layer MLP Regression
    Readout Head (`MLPWithAdam`) trained via Adam backpropagation.
    """

    def __init__(self, sys_cfg: SystemConfig, rl_cfg: RLConfig, rng: np.random.Generator):
        self.sys_cfg = sys_cfg
        self.rl_cfg = rl_cfg
        self.rng = rng
        self.obs_dim = sys_cfg.m_range_bins + 5
        self.hidden_dim = rl_cfg.lstm_hidden_dim

        in_total = self.obs_dim + self.hidden_dim
        scale = np.sqrt(1.5 / in_total)
        self.W_lstm = rng.normal(0.0, scale, size=(4 * self.hidden_dim, in_total))
        self.b_lstm = np.zeros(4 * self.hidden_dim, dtype=np.float64)
        self.b_lstm[: self.hidden_dim] = 1.0

        # 2-Hidden-Layer MLP Readout Network mapping h_t -> (Delta_r, Delta_phi)
        self.readout_mlp = MLPWithAdam(
            in_dim=self.hidden_dim,
            hidden_dim1=32,
            hidden_dim2=24,
            out_dim=2,
            rng=rng,
            lr=3.0e-3,
            activation="relu",
            out_scale=0.06,
        )

        self.h_t = np.zeros(self.hidden_dim, dtype=np.float64)
        self.c_t = np.zeros(self.hidden_dim, dtype=np.float64)
        self.last_obs_cache: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.best_snr_seen: float = -1e9
        self.best_r_seen: float = 30.0
        self.best_phi_seen: float = 0.0

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))

    def reset(self) -> np.ndarray:
        self.h_t.fill(0.0)
        self.c_t.fill(0.0)
        self.last_obs_cache = []
        self.best_snr_seen = -1e9
        self.best_r_seen = 0.5 * (self.sys_cfg.r_min + self.sys_cfg.r_max)
        self.best_phi_seen = 0.0
        return self.h_t.copy()

    def step(self, obs_t: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float]]:
        obs_norm = np.clip(obs_t / 4.0, -3.0, 3.0)
        concat = np.concatenate([obs_norm, self.h_t])
        gates = self.W_lstm @ concat + self.b_lstm
        d = self.hidden_dim

        f_gate = self._sigmoid(gates[0:d])
        i_gate = self._sigmoid(gates[d : 2 * d])
        o_gate = self._sigmoid(gates[2 * d : 3 * d])
        g_cand = np.tanh(gates[3 * d : 4 * d])

        self.c_t = f_gate * self.c_t + i_gate * g_cand
        self.h_t = o_gate * np.tanh(self.c_t)

        profile = obs_t[: self.sys_cfg.m_range_bins]
        pk_idx = int(np.argmax(profile))
        pk_val = float(profile[pk_idx])
        psi_curr = float(obs_t[self.sys_cfg.m_range_bins] * self.sys_cfg.phi_max_rad)
        if pk_val > self.best_snr_seen:
            self.best_snr_seen = pk_val
            self.best_r_seen = float(self.sys_cfg.range_grid[pk_idx])
            self.best_phi_seen = psi_curr

        r_mid = 0.5 * (self.sys_cfg.r_min + self.sys_cfg.r_max)
        r_span = 0.5 * (self.sys_cfg.r_max - self.sys_cfg.r_min)
        self.h_t[0] = (self.best_r_seen - r_mid) / r_span
        self.h_t[1] = self.best_phi_seen / self.sys_cfg.phi_max_rad

        self.last_obs_cache.append((concat, self.h_t.copy(), obs_t.copy()))

        raw_delta = np.tanh(self.readout_mlp.forward(self.h_t, cache=True))
        r_hat = float(np.clip(self.best_r_seen + 3.0 * raw_delta[0], self.sys_cfg.r_min, self.sys_cfg.r_max))
        phi_hat = float(
            np.clip(
                self.best_phi_seen + 0.12 * raw_delta[1],
                -self.sys_cfg.phi_max_rad,
                self.sys_cfg.phi_max_rad,
            )
        )
        return self.h_t.copy(), (r_hat, phi_hat)

    def update_readout_supervised(self, target_r: float, target_phi: float, lr: float = 0.015) -> float:
        if not self.last_obs_cache:
            return 0.0
        concat_T, h_T, _ = self.last_obs_cache[-1]
        raw_out = self.readout_mlp.forward(h_T, cache=True)
        pred_delta = np.tanh(raw_out)

        target_delta = np.array(
            [
                np.clip((target_r - self.best_r_seen) / 3.0, -1.0, 1.0),
                np.clip((target_phi - self.best_phi_seen) / 0.12, -1.0, 1.0),
            ],
            dtype=np.float64,
        )
        err = pred_delta - target_delta
        d_raw = err * (1.0 - pred_delta ** 2)
        dh_T = self.readout_mlp.backward_and_step(d_raw, return_input_grad=True, max_grad_norm=0.5)
        if dh_T is not None:
            grad_gate = np.tile(dh_T[0] * (1.0 - h_T ** 2), 4)
            self.W_lstm -= (0.2 * lr) * np.clip(np.outer(grad_gate, concat_T), -0.2, 0.2)
        return float(np.sum(err ** 2))
