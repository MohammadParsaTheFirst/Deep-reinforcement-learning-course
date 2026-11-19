#!/usr/bin/env python3
"""
================================================================================
SECTION 0: LIBRARIES TO INSTALL & SYSTEM CONFIGURATION (config.py)
================================================================================
Project: Biomimetic Active Echolocation Beamforming via Generative Belief-Space RL
         (Phase 1 Stationary 2D ULA + Phase 2/3 Single & Multi-Target 3D UPA)
Author:  Mohammadparsa Dini (Department of ECE, HKUST)

Required Libraries (pip install command):
    pip install numpy>=1.24.0 scipy>=1.10.0 matplotlib>=3.7.0 pillow>=10.0.0

Optional GPU Acceleration (for scaling to large UPA batches on HKUST HPC4 cluster):
    pip install torch>=2.1.0 gymnasium>=0.29.0
================================================================================
"""

from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class SystemConfig:
    """
    Phase 1 Physical Phased-Array & Multipath Clutter Channel Parameters (2D ULA).
    """
    n_max: int = 32                        # N_max = 32 half-wavelength ULA elements
    carrier_freq_hz: float = 60.0e9        # f_c = 60 GHz mmWave / ultrasonic equivalent
    speed_of_light: float = 3.0e8          # c = 3e8 m/s

    n_targets: int = 1                     # K = 1 primary target
    n_clutter: int = 2                     # L_c = 2 static multipath clutter ghosts
    r_min: float = 10.0                    # R_min = 10.0 m
    r_max: float = 50.0                    # R_max = 50.0 m
    r_ref: float = 10.0                    # Reference distance r_0 = 10.0 m for path-loss
    phi_max_deg: float = 60.0              # Field of view [-60 deg, +60 deg]
    sigma_alpha_sq: float = 1.0            # Target RCS average power sigma_alpha^2
    sigma_clutter_sq: float = 0.65         # Clutter reflector average RCS power sigma_c^2

    horizon_t: int = 10                    # T = 10 probing pulses per episode
    kappa_min: float = 0.07                # Minimum active aperture fraction (~45 deg search beam)
    kappa_max: float = 1.00                # Maximum active aperture fraction (~3.2 deg pencil beam)
    bw_min_hz: float = 15.0e6              # Minimum chirp bandwidth B_min = 15 MHz
    bw_max_hz: float = 150.0e6             # Maximum chirp bandwidth B_max = 150 MHz
    p_min: float = 0.25                    # Minimum normalized pulse power P_min
    p_max: float = 2.00                    # Maximum normalized pulse power P_max
    total_energy_budget: float = 10.0      # Total episode energy budget E_total = 10.0

    m_range_bins: int = 64                 # M_r = 64 matched-filter range bins
    ref_snr_db: float = 10.0               # Default reference SNR (dB) at mid-range r_mid = 30 m

    beta_mode: float = 1.8                 # Weight on mode confidence increase (pi_{t,m})
    lambda_power: float = 0.06             # Energy expenditure penalty weight lambda_P
    lambda_term: float = 0.25              # Terminal Cartesian MSE penalty weight lambda_term
    alpha_snr: float = 0.50                # Instantaneous log-SNR weight in r_t^{SNR-MSE}

    @property
    def phi_max_rad(self) -> float:
        return float(np.deg2rad(self.phi_max_deg))

    @property
    def range_grid(self) -> np.ndarray:
        return np.linspace(self.r_min, self.r_max, self.m_range_bins)

    def noise_variance(self, bw_hz: float, snr_db: float = None) -> float:
        if snr_db is None:
            snr_db = self.ref_snr_db
        snr_lin = 10.0 ** (snr_db / 10.0)
        r_mid = 0.5 * (self.r_min + self.r_max)
        mid_path_power = (self.r_ref / r_mid) ** 4
        n0_base = mid_path_power / max(snr_lin, 1e-12)
        return float(n0_base * (bw_hz / self.bw_min_hz))


@dataclass
class RLConfig:
    """
    Hyperparameters for Variational GMM Belief Network, History-LSTM, SAC, and PPO.
    """
    n_gmm_modes: int = 8                   # M = 8 Gaussian Mixture components
    n_angle_hypotheses: int = 121          # Angular quadrature grid for likelihood evaluation
    lstm_hidden_dim: int = 48              # Hidden state dimension d_h for History-LSTM ablation

    hidden_dim: int = 64                   # MLP hidden layer width
    learning_rate_actor: float = 4.5e-3    # Actor learning rate
    learning_rate_critic: float = 6.0e-3   # Critic learning rate
    gamma: float = 0.98                    # Discount factor gamma

    sac_tau: float = 0.06                  # Polyak target smoothing coefficient
    sac_alpha_ent: float = 0.05            # Entropy temperature alpha
    replay_capacity: int = 10000           # Experience replay buffer capacity
    batch_size: int = 64                   # Mini-batch size for updates

    ppo_clip_eps: float = 0.20             # Clipped surrogate ratio epsilon
    ppo_epochs: int = 4                    # Optimization epochs per rollout batch
    gae_lambda: float = 0.95               # Generalized Advantage Estimation lambda

    n_train_episodes: int = 320            # Training episodes per agent variant
    n_eval_episodes: int = 100             # Monte Carlo evaluation episodes per SNR point
    snr_sweep_db: Tuple[float, ...] = (-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0)
    random_seed: int = 42


@dataclass
class Kinematic3DConfig:
    """
    Phase 2 & Phase 3 Configuration: 3D Moving-Target Position & Velocity Estimation
    for Single & N Simultaneously Moving Objects using a 2D Uniform Planar Array (UPA),
    Biomimetic CF-FM Waveforms, and Deep Actor-Critic Neural Networks.
    """
    # 2D Uniform Planar Array (UPA) Geometry at Origin (N_y x N_z elements)
    n_y: int = 16                          # Horizontal UPA elements
    n_z: int = 16                          # Vertical UPA elements (Total N_UPA = 256)
    carrier_freq_hz: float = 60.0e9        # f_c = 60 GHz (wavelength lambda_c = 5 mm)
    speed_of_light: float = 3.0e8          # c = 3e8 m/s

    # 3D Moving Target & Multipath Clutter Kinematics (6-DoF State: [x, y, z, vx, vy, vz]^T)
    horizon_t: int = 12                    # T = 12 probing slots per single-target episode
    n_moving_targets: int = 3              # N = 3 simultaneously moving 3D targets in multi-target mode
    multi_target_horizon_t: int = 18       # T_multi = 18 probing slots for N=3 moving objects
    dt_slot_sec: float = 0.08              # Inter-pulse interval Delta_t = 80 ms
    r_min: float = 12.0                    # Minimum 3D range (m)
    r_max: float = 48.0                    # Maximum 3D range (m)
    r_ref: float = 12.0                    # Reference path-loss distance r_0 (m)
    az_max_deg: float = 55.0               # Azimuth FoV [-55 deg, +55 deg]
    el_max_deg: float = 40.0               # Elevation FoV [-40 deg, +40 deg]
    v_max_mps: float = 25.0                # Maximum 3D velocity component (m/s)
    accel_noise_std: float = 1.25          # Singer/Gauss-Markov maneuver acceleration std (m/s^2)
    n_clutter_3d: int = 3                  # L_c = 3 static/slow-swaying 3D clutter ghosts

    # Biomimetic 6D Continuous Control Space:
    # a_t = [psi_az, psi_el, kappa_y, kappa_z, B_FM, T_CF]^T
    kappa_min: float = 0.10                # Minimum UPA aperture taper (~32 deg 3D cone)
    kappa_max: float = 1.00                # Maximum UPA aperture taper (~3.5 deg 3D pencil beam)
    bw_min_hz: float = 15.0e6              # Minimum FM sweep bandwidth (Hz)
    bw_max_hz: float = 150.0e6             # Maximum FM sweep bandwidth (Hz)
    t_cf_min_sec: float = 0.2e-3           # Minimum CF tone duration (0.2 ms -> coarse Doppler)
    t_cf_max_sec: float = 4.0e-3           # Maximum CF tone duration (4.0 ms -> fine 0.3 m/s Doppler)
    pulse_power: float = 1.0               # Normalized per-pulse power

    # Range-Doppler Matched-Filter Observation Grid (M_r x M_d)
    m_range_bins: int = 48                 # Range bins across [r_min, r_max]
    m_doppler_bins: int = 41               # Radial velocity bins across [-v_max, +v_max]
    n_kinematic_modes: int = 8             # M = 8 Kinematic Variational GMM-Kalman modes
    ref_snr_db: float = 12.0               # Default reference SNR (dB)

    # Neural Network & RL Training Parameters for 3D Dynamic Tracking
    mlp_hidden_dim_3d: int = 64            # Hidden layer width for 3D Actor/Critic MLPs
    n_train_episodes_3d: int = 240         # Training episodes for 3D Deep SAC / Deep PPO
    lr_actor_3d: float = 3.5e-3            # Adam learning rate for 3D Actor MLP
    lr_critic_3d: float = 5.0e-3           # Adam learning rate for 3D Twin Q-Critic MLPs

    # Joint Position-Velocity Information-Theoretic Reward Weights
    w_pos_info: float = 1.0                # Weight on 3D position log-det covariance reduction
    w_vel_info: float = 1.15               # Weight on 3D velocity log-det covariance reduction
    beta_mode_3d: float = 1.8              # Weight on dominant kinematic mode confidence gain
    lambda_term_pos: float = 0.20          # Terminal 3D position MSE weight
    lambda_term_vel: float = 0.25          # Terminal 3D velocity MSE weight

    @property
    def wavelength_m(self) -> float:
        return self.speed_of_light / self.carrier_freq_hz

    @property
    def az_max_rad(self) -> float:
        return float(np.deg2rad(self.az_max_deg))

    @property
    def el_max_rad(self) -> float:
        return float(np.deg2rad(self.el_max_deg))

    @property
    def range_grid(self) -> np.ndarray:
        return np.linspace(self.r_min, self.r_max, self.m_range_bins)

    @property
    def vel_grid(self) -> np.ndarray:
        return np.linspace(-self.v_max_mps, self.v_max_mps, self.m_doppler_bins)
