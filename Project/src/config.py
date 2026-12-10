"""Configuration dataclasses for 60 GHz UAV radar physics and TD3PG hyperparameters."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class RadarConfig:
    """Physical parameters for the 60 GHz 4x4 UPA delay-Doppler radar."""

    carrier_freq_hz: float = 60.0e9    # f_c = 60 GHz
    c: float = 3.0e8                   # Speed of light (m/s)
    r_sense: float = 24.0              # Fixed spherical sensing radius (m)
    r_min: float = 2.0                 # Minimum matched-filter range (m)
    r_ref: float = 16.0                # Reference path-loss range (m)
    az_max_deg: float = 180.0          # Full 360-deg yaw-steered azimuth FoV
    el_max_deg: float = 75.0           # Wide elevation FoV
    v_rad_max: float = 24.0            # Max radial velocity in Doppler grid (m/s)
    m_range_bins: int = 48             # Delay (range) matched-filter bins
    m_doppler_bins: int = 41           # Doppler (radial velocity) bins

    kappa_min: float = 0.18            # Minimum UPA taper (wide beam)
    kappa_max: float = 0.92            # Maximum UPA taper (pencil beam)
    bw_min_hz: float = 20.0e6          # Min chirp bandwidth (Hz)
    bw_max_hz: float = 150.0e6         # Max chirp bandwidth (Hz)
    t_cf_min_sec: float = 0.3e-3       # Min CF tone duration (s)
    t_cf_max_sec: float = 4.0e-3       # Max CF tone duration (s)
    p_min: float = 0.30                # Min transmit power
    p_max: float = 2.00                # Max transmit power (||w_t||^2 <= P_max)

    @property
    def wavelength(self) -> float:
        return self.c / self.carrier_freq_hz

    @property
    def az_max_rad(self) -> float:
        return float(np.deg2rad(self.az_max_deg))

    @property
    def el_max_rad(self) -> float:
        return float(np.deg2rad(self.el_max_deg))

    @property
    def range_grid(self) -> np.ndarray:
        return np.linspace(self.r_min, self.r_sense, self.m_range_bins)

    @property
    def doppler_vel_grid(self) -> np.ndarray:
        return np.linspace(-self.v_rad_max, self.v_rad_max, self.m_doppler_bins)


@dataclass
class TD3PGConfig:
    """Scene, reward, network architecture, and TD3PG optimization hyperparameters."""

    # Scene & Episode Parameters
    n_max_objects: int = 10            # Max simultaneous object slots in state
    min_objects_ep: int = 4            # Min objects in scene per episode
    max_objects_ep: int = 10           # Max objects in scene per episode
    horizon_t: int = 24                # Pulses per episode
    dt: float = 0.15                   # Inter-pulse interval (s)
    v_uav_max: float = 10.0            # Max UAV speed ||v_uav|| <= v_max (m/s)
    snr_range_db: Tuple[float, float] = (-5.0, 20.0)

    # Reward Parameters
    alpha_vel: float = 0.65            # Weight on velocity tracking error
    lambda_energy: float = 0.05        # Weight on transmit + flight energy
    beta_flight: float = 0.03          # Relative weight of UAV propulsion vs TX power
    count_err_weight: float = 1.5      # Cardinality mismatch penalty |N_hat - N_in_scope|
    reward_scale: float = 0.015        # Constant scaling for well-conditioned Q-values

    # Neural Network Architecture
    hidden_dims: Tuple[int, int] = (160, 160)

    # TD3PG Optimization Hyperparameters
    n_train_episodes: int = 5000       # Online training episodes (from scratch)
    warmup_episodes: int = 30          # Exploratory warmup episodes
    batch_size: int = 128              # Replay mini-batch size
    replay_capacity: int = 50000       # Replay buffer capacity
    gamma: float = 0.96                # Discount factor
    tau: float = 0.005                 # Polyak averaging rate
    policy_delay: int = 2              # Delayed actor update frequency
    lr_movenet: float = 3.0e-4         # MoveNet Adam LR
    lr_beamnet: float = 3.0e-4         # BeamNet Adam LR
    lr_critic: float = 5.0e-4          # Twin Critic Adam LR
    grad_clip: float = 1.0             # Global gradient norm clipping
    huber_delta: float = 2.0           # Huber loss threshold for critic stability

    # Exploration & Target Smoothing
    expl_noise_start: float = 0.35
    expl_noise_end: float = 0.05
    target_noise_std: float = 0.12
    target_noise_clip: float = 0.25
    hard_mix_ratio: float = 0.10       # Max fraction of hard-episode samples per batch
    seed: int = 2026
