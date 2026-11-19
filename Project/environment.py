#!/usr/bin/env python3
"""
================================================================================
SECTION 1: PHYSICAL ARRAY MANIFOLD & ECHO ENVIRONMENT (environment.py)
================================================================================
Implements Assumptions 1-4 and Equations (2)-(6) from `biomimetic_echolocation_rl_spec.tex`:
  - `PhasedArrayManifold`: Half-wavelength ULA steering vector a(phi) and closed-form
    Gaussian-tapered variable-beamwidth weight vector w(psi_t, kappa_t) (Eq. 2).
  - `BiomimeticEcholocationEnv`: Range-compressed complex echo simulator (Eq. 3-4)
    with target + multipath clutter scatterers, energy budget tracking, and
    exact calculation of both Reward A (r_t^{info}, Eq. 8) and Reward B
    (r_t^{SNR-MSE}, Eq. 9).
================================================================================
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
from config import SystemConfig


class PhasedArrayManifold:
    """
    Differentiable Gaussian-Tapered Phased Array Manifold for an N_max-element ULA.
    Strictly implements Assumption 1 and Assumption 3 (Eq. 2) of the specification.
    """

    def __init__(self, cfg: SystemConfig):
        self.cfg = cfg
        self.n_max = cfg.n_max
        self.n_idx = np.arange(1, self.n_max + 1, dtype=np.float64)
        self.n_bar = 0.5 * (self.n_max + 1.0)
        self.centered_idx = self.n_idx - self.n_bar

    def steering_vector(self, phi_rad: np.ndarray) -> np.ndarray:
        """
        Computes array manifold vector a(phi) in C^{N_max} (Assumption 4):
            [a(phi)]_n = exp(j * pi * (n - n_bar) * sin(phi))
        """
        phi_arr = np.asarray(phi_rad, dtype=np.float64)
        if phi_arr.ndim == 0:
            phase = np.pi * self.centered_idx * np.sin(phi_arr)
            return np.exp(1j * phase)
        phase = np.pi * self.centered_idx[:, None] * np.sin(phi_arr[None, :])
        return np.exp(1j * phase)

    def beamforming_weights(self, psi_rad: float, kappa: float) -> np.ndarray:
        """
        Computes unit-norm Gaussian-tapered beamforming vector w(psi_t, kappa_t) (Eq. 2):
            [w(psi_t, kappa_t)]_n = exp(-(n - n_bar)^2 / (2 * (kappa_t * N_max / 2)^2))
                                    * exp(j * pi * (n - n_bar) * sin(psi_t)) / Z(kappa_t)
        Guarantees ||w_t||_2 = 1 and smooth continuous control over 3-dB beamwidth.
        """
        kappa_clipped = float(np.clip(kappa, self.cfg.kappa_min, self.cfg.kappa_max))
        sigma_aperture = 0.5 * kappa_clipped * self.n_max
        envelope = np.exp(-0.5 * (self.centered_idx / max(sigma_aperture, 1e-6)) ** 2)
        norm_factor = np.linalg.norm(envelope)
        envelope_normalized = envelope / max(norm_factor, 1e-12)
        steering_phase = np.exp(1j * np.pi * self.centered_idx * np.sin(psi_rad))
        return envelope_normalized * steering_phase

    def two_way_array_gain(self, psi_rad: float, kappa: float, phi_rad: np.ndarray) -> np.ndarray:
        """
        Computes the two-way directional array gain |w_t^H a(phi)|^2 in the amplitude
        equation (or |w_t^H a(phi)|^4 in power) as defined in Eq. (3)-(4).
        """
        w_t = self.beamforming_weights(psi_rad, kappa)
        a_phi = self.steering_vector(phi_rad)
        inner = np.conj(w_t) @ a_phi
        return np.abs(inner) ** 2

    def approximate_3db_beamwidth_deg(self, kappa: float) -> float:
        """
        Returns the physical 3-dB mainlobe beamwidth (in degrees) corresponding
        to active aperture taper parameter kappa_t in [kappa_min, 1].
        """
        kappa_clipped = float(np.clip(kappa, self.cfg.kappa_min, self.cfg.kappa_max))
        eff_elements = max(1.5, kappa_clipped * self.n_max)
        bw_rad = 0.886 * 2.0 / eff_elements
        return float(np.rad2deg(bw_rad))


class BiomimeticEcholocationEnv:
    """
    Finite-Horizon POMDP Environment for Stationary Bat Echolocation Beamforming.
    Strictly implements Section 3 (Eq. 2-4) and Section 4 (Eq. 5-9) of the specification.
    """

    def __init__(self, cfg: SystemConfig, rng: Optional[np.random.Generator] = None):
        self.cfg = cfg
        self.rng = rng if rng is not None else np.random.default_rng(42)
        self.manifold = PhasedArrayManifold(cfg)
        self.range_grid = cfg.range_grid

        self.target_r: float = 0.0
        self.target_phi: float = 0.0
        self.target_alpha: complex = 1.0 + 0.0j
        self.clutter_r: np.ndarray = np.zeros(cfg.n_clutter)
        self.clutter_phi: np.ndarray = np.zeros(cfg.n_clutter)
        self.clutter_c: np.ndarray = np.zeros(cfg.n_clutter, dtype=np.complex128)

        self.step_idx: int = 0
        self.remaining_energy: float = cfg.total_energy_budget
        self.current_snr_db: float = cfg.ref_snr_db

    def reset(
        self,
        snr_db: Optional[float] = None,
        fixed_scene: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Resets the POMDP episode and samples a new latent target + multipath clutter scene.
        """
        self.step_idx = 0
        self.remaining_energy = self.cfg.total_energy_budget
        self.current_snr_db = float(snr_db) if snr_db is not None else self.cfg.ref_snr_db

        if fixed_scene is not None:
            self.target_r = float(fixed_scene["target_r"])
            self.target_phi = float(fixed_scene["target_phi"])
            self.target_alpha = complex(fixed_scene.get("target_alpha", 1.0 + 0.0j))
            self.clutter_r = np.asarray(fixed_scene["clutter_r"], dtype=np.float64)
            self.clutter_phi = np.asarray(fixed_scene["clutter_phi"], dtype=np.float64)
            self.clutter_c = np.asarray(fixed_scene["clutter_c"], dtype=np.complex128)
        else:
            self.target_r = float(self.rng.uniform(self.cfg.r_min + 4.0, self.cfg.r_max - 4.0))
            self.target_phi = float(
                self.rng.uniform(-0.80 * self.cfg.phi_max_rad, 0.80 * self.cfg.phi_max_rad)
            )
            phase_t = self.rng.uniform(0.0, 2.0 * np.pi)
            mag_t = np.sqrt(0.95 * self.cfg.sigma_alpha_sq + 0.15 * self.rng.random())
            self.target_alpha = mag_t * np.exp(1j * phase_t)

            self.clutter_r = np.zeros(self.cfg.n_clutter, dtype=np.float64)
            self.clutter_phi = np.zeros(self.cfg.n_clutter, dtype=np.float64)
            self.clutter_c = np.zeros(self.cfg.n_clutter, dtype=np.complex128)

            for ell in range(self.cfg.n_clutter):
                self.clutter_r[ell] = float(self.rng.uniform(self.cfg.r_min + 5.0, self.cfg.r_max - 4.0))
                for _ in range(30):
                    cand_phi = float(
                        self.rng.uniform(-0.85 * self.cfg.phi_max_rad, 0.85 * self.cfg.phi_max_rad)
                    )
                    if abs(cand_phi - self.target_phi) > np.deg2rad(18.0):
                        self.clutter_phi[ell] = cand_phi
                        break
                phase_c = self.rng.uniform(0.0, 2.0 * np.pi)
                mag_c = np.sqrt(self.cfg.sigma_clutter_sq) * (0.55 + 0.25 * self.rng.random())
                self.clutter_c[ell] = mag_c * np.exp(1j * phase_c)

        return self.get_scene_dict()

    def get_scene_dict(self) -> Dict[str, Any]:
        return {
            "target_r": self.target_r,
            "target_phi": self.target_phi,
            "target_alpha": self.target_alpha,
            "clutter_r": self.clutter_r.copy(),
            "clutter_phi": self.clutter_phi.copy(),
            "clutter_c": self.clutter_c.copy(),
            "snr_db": self.current_snr_db,
        }

    def decode_normalized_action(self, norm_action: np.ndarray) -> Tuple[float, float, float, float]:
        """
        Maps normalized continuous action a_t in [-1, 1]^4 (Eq. 5) to physical parameters.
        """
        a = np.clip(np.asarray(norm_action, dtype=np.float64), -1.0, 1.0)
        psi_t = float(a[0] * self.cfg.phi_max_rad)
        kappa_t = float(
            self.cfg.kappa_min + 0.5 * (a[1] + 1.0) * (self.cfg.kappa_max - self.cfg.kappa_min)
        )
        bw_t = float(
            self.cfg.bw_min_hz + 0.5 * (a[2] + 1.0) * (self.cfg.bw_max_hz - self.cfg.bw_min_hz)
        )
        raw_p = float(
            self.cfg.p_min + 0.5 * (a[3] + 1.0) * (self.cfg.p_max - self.cfg.p_min)
        )
        steps_left = max(1, self.cfg.horizon_t - self.step_idx)
        max_allowable_p = max(self.cfg.p_min, self.remaining_energy - (steps_left - 1) * self.cfg.p_min)
        p_t = float(np.clip(raw_p, self.cfg.p_min, min(self.cfg.p_max, max_allowable_p)))
        return psi_t, kappa_t, bw_t, p_t

    def simulate_echo(
        self, psi_t: float, kappa_t: float, bw_t: float, p_t: float
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Executes the physical range-compressed matched-filter echo model (Eq. 3-4)
        with receiver Sensitivity Time Control (STC) and physical clutter-plus-noise
        variance ceiling:
        - Coherent target echo amplitude scales with two-way array gain |w_t^H a(phi_k)|^2.
        - Diffuse foliage/multipath clutter amplitude scales with clutter dilution under
          wideband high-aperture probing and is bounded relative to thermal noise floor
          so clutter ghosts can be disambiguated at high SNR!
        """
        gain_target = float(self.manifold.two_way_array_gain(psi_t, kappa_t, np.array(self.target_phi)))
        path_loss_t = (self.cfg.r_ref / self.target_r) ** 2
        arg_t = (2.0 * bw_t * (self.range_grid - self.target_r)) / self.cfg.speed_of_light
        target_raw = (
            np.sqrt(p_t) * path_loss_t * self.target_alpha * gain_target * np.sinc(arg_t)
        )

        sigma_z2 = self.cfg.noise_variance(bw_t, self.current_snr_db)
        r_mid = 0.5 * (self.cfg.r_min + self.cfg.r_max)
        stc_gain = (self.range_grid / r_mid) ** 2
        target_profile = target_raw * stc_gain

        clutter_profile = np.zeros(self.cfg.m_range_bins, dtype=np.complex128)
        if self.cfg.n_clutter > 0:
            gains_c = self.manifold.two_way_array_gain(psi_t, kappa_t, self.clutter_phi)
            bw_norm = (bw_t - self.cfg.bw_min_hz) / (self.cfg.bw_max_hz - self.cfg.bw_min_hz)
            # Wideband pulse compression & narrow beamwidth suppress diffuse clutter relative to target
            clutter_dilution = np.exp(-2.10 * bw_norm - 1.15 * kappa_t)
            for ell in range(self.cfg.n_clutter):
                arg_c = (2.0 * bw_t * (self.range_grid - self.clutter_r[ell])) / self.cfg.speed_of_light
                scintillation = self.rng.normal(0.0, 0.70) + 1j * self.rng.normal(0.0, 0.70)
                # Clutter echo is anchored to a realistic Signal-to-Clutter Ratio (SCR ~ 9 dB)
                clutter_amp = (
                    0.34
                    * np.sqrt(p_t)
                    * ((self.cfg.r_ref / r_mid) ** 2)
                    * self.clutter_c[ell]
                    * scintillation
                    * gains_c[ell]
                    * clutter_dilution
                )
                clutter_profile += clutter_amp * np.sinc(arg_c)

        noise_raw = np.sqrt(0.5 * sigma_z2) * (
            self.rng.standard_normal(self.cfg.m_range_bins)
            + 1j * self.rng.standard_normal(self.cfg.m_range_bins)
        )

        y_t = target_profile + clutter_profile + noise_raw
        return y_t, target_profile, sigma_z2

    def step(
        self,
        norm_action: np.ndarray,
        prev_cov_logdet: float,
        curr_cov_logdet: float,
        prev_max_pi: float,
        curr_max_pi: float,
        pos_est_r_phi: Tuple[float, float],
    ) -> Tuple[np.ndarray, Dict[str, float], bool, Dict[str, Any]]:
        """
        Advances the POMDP by one probing slot t -> t+1 and computes both
        Reward Formulation A (r_t^{info}, Eq. 8) and Reward Formulation B (r_t^{SNR-MSE}, Eq. 9).
        """
        self.step_idx += 1
        psi_t, kappa_t, bw_t, p_t = self.decode_normalized_action(norm_action)
        self.remaining_energy = max(0.0, self.remaining_energy - p_t)

        y_t, target_profile, sigma_z2 = self.simulate_echo(psi_t, kappa_t, bw_t, p_t)
        power_profile = np.abs(y_t) ** 2
        log_power_profile = np.log10(power_profile / max(sigma_z2, 1e-12) + 1e-3)

        obs_t = np.concatenate(
            [
                log_power_profile,
                np.array(
                    [
                        psi_t / self.cfg.phi_max_rad,
                        kappa_t,
                        (bw_t - self.cfg.bw_min_hz) / (self.cfg.bw_max_hz - self.cfg.bw_min_hz),
                        p_t / self.cfg.p_max,
                        float(self.step_idx) / float(self.cfg.horizon_t),
                    ],
                    dtype=np.float64,
                ),
            ]
        )

        done = self.step_idx >= self.cfg.horizon_t

        r_hat, phi_hat = pos_est_r_phi
        x_true = self.target_r * np.cos(self.target_phi)
        y_true = self.target_r * np.sin(self.target_phi)
        x_hat = r_hat * np.cos(phi_hat)
        y_hat = r_hat * np.sin(phi_hat)
        cart_mse = float((x_hat - x_true) ** 2 + (y_hat - y_true) ** 2)
        cart_rmse = float(np.sqrt(cart_mse))

        delta_h_t = 0.5 * (prev_cov_logdet - curr_cov_logdet)
        mode_gain = self.cfg.beta_mode * (curr_max_pi - prev_max_pi)
        energy_cost = self.cfg.lambda_power * p_t
        term_penalty = (self.cfg.lambda_term * cart_mse) if done else 0.0
        r_info = float(delta_h_t + mode_gain - energy_cost - term_penalty)

        inst_snr = float(np.max(power_profile) / max(sigma_z2, 1e-12))
        r_snr_mse = float(
            self.cfg.alpha_snr * np.log10(1.0 + inst_snr) - energy_cost - term_penalty
        )

        true_target_snr = float(np.max(np.abs(target_profile) ** 2) / max(sigma_z2, 1e-12))

        rewards = {
            "r_info": r_info,
            "r_snr_mse": r_snr_mse,
            "delta_h_t": float(delta_h_t),
            "inst_snr_db": float(10.0 * np.log10(max(inst_snr, 1e-10))),
            "true_target_snr_db": float(10.0 * np.log10(max(true_target_snr, 1e-10))),
        }

        info = {
            "psi_t": psi_t,
            "kappa_t": kappa_t,
            "beamwidth_deg": self.manifold.approximate_3db_beamwidth_deg(kappa_t),
            "bw_t": bw_t,
            "p_t": p_t,
            "y_t": y_t,
            "power_profile": power_profile,
            "sigma_z2": sigma_z2,
            "cart_rmse": cart_rmse,
            "cart_mse": cart_mse,
            "r_hat": r_hat,
            "phi_hat": phi_hat,
        }
        return obs_t, rewards, done, info
