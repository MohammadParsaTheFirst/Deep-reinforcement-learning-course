"""3D 4x4 UPA Beamforming, 6-DoF Kalman Filter, and Mixed-Order Bezier POMDP Environment."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment

from .config import RadarConfig, TD3PGConfig
from .models import TrackerRefinerNet


class PlanarArray3D:
    """4x4 Uniform Planar Array (UPA) with cosine-tapered multi-lobe beamforming."""

    def __init__(self, cfg: RadarConfig, n_az: int = 4, n_el: int = 4):
        self.cfg = cfg
        self.idx_az = np.arange(n_az, dtype=np.float64) - 0.5 * (n_az - 1)
        self.idx_el = np.arange(n_el, dtype=np.float64) - 0.5 * (n_el - 1)

    @staticmethod
    def _axis_weights(idx: np.ndarray, n_elem: int, steer_sin: float, kappa: float) -> np.ndarray:
        taper = (1.0 - kappa) + kappa * np.cos(np.pi * idx / max(n_elem - 1, 1))
        w = taper * np.exp(-1j * np.pi * idx * steer_sin)
        norm = np.linalg.norm(w)
        return w / max(norm, 1e-12)

    def single_lobe_gain(
        self,
        az_steer: float,
        el_steer: float,
        kappa: float,
        az_grid: np.ndarray,
        el_grid: np.ndarray,
    ) -> np.ndarray:
        w_az = self._axis_weights(self.idx_az, len(self.idx_az), np.cos(el_steer) * np.sin(az_steer), kappa)
        w_el = self._axis_weights(self.idx_el, len(self.idx_el), np.sin(el_steer), kappa)

        sin_az_u = np.cos(el_grid) * np.sin(az_grid)
        sin_el_u = np.sin(el_grid)

        a_az = np.exp(-1j * np.pi * np.outer(self.idx_az, np.atleast_1d(sin_az_u)))
        a_el = np.exp(-1j * np.pi * np.outer(self.idx_el, np.atleast_1d(sin_el_u)))

        af_az = np.abs(np.conj(w_az) @ a_az) ** 2
        af_el = np.abs(np.conj(w_el) @ a_el) ** 2
        g_norm = (af_az * af_el) / (len(self.idx_az) * len(self.idx_el))
        return np.reshape(g_norm, np.shape(az_grid))

    def multi_lobe_gain(
        self,
        lobe_az: List[float],
        lobe_el: List[float],
        lobe_rho: List[float],
        kappa: float,
        az_grid: np.ndarray,
        el_grid: np.ndarray,
    ) -> np.ndarray:
        total = np.zeros_like(az_grid, dtype=np.float64)
        for az_l, el_l, rho_l in zip(lobe_az, lobe_el, lobe_rho):
            if rho_l > 1e-4:
                total = total + rho_l * self.single_lobe_gain(az_l, el_l, kappa, az_grid, el_grid)
        return np.clip(total, 0.0, 1.0)


class KalmanTrack:
    """6-DoF Linear/Extended Kalman Filter for a single 3D object [x, y, z, vx, vy, vz]."""

    def __init__(self, init_pos: np.ndarray, init_vel: np.ndarray, dt: float):
        self.x = np.concatenate([init_pos, init_vel]).astype(np.float64)
        self.P = np.diag([2.5, 2.5, 2.5, 4.0, 4.0, 4.0]).astype(np.float64)
        self.dt = dt
        self.age = 0
        self.missed = 0
        self.hits = 1

    def predict(self) -> None:
        dt = self.dt
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        Q = np.diag([0.15, 0.15, 0.15, 1.80, 1.80, 1.80]).astype(np.float64)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.age += 1
        self.missed += 1

    def update(
        self,
        z_pos: np.ndarray,
        v_rad_meas: float,
        uav_pos: np.ndarray,
        uav_vel: np.ndarray,
        r_pos_std: float,
        r_vel_std: float,
    ) -> None:
        H_pos = np.zeros((3, 6), dtype=np.float64)
        H_pos[:, :3] = np.eye(3)
        R_pos = (r_pos_std ** 2) * np.eye(3)
        y_pos = z_pos - H_pos @ self.x
        S_pos = H_pos @ self.P @ H_pos.T + R_pos
        K_pos = self.P @ H_pos.T @ np.linalg.inv(S_pos)
        self.x = self.x + K_pos @ y_pos
        self.P = (np.eye(6) - K_pos @ H_pos) @ self.P

        dp = self.x[:3] - uav_pos
        dist = max(float(np.linalg.norm(dp)), 1.0)
        u_los = dp / dist
        H_vel = np.zeros((1, 6), dtype=np.float64)
        H_vel[0, 3:] = u_los
        v_rad_pred = float(np.dot(u_los, self.x[3:] - uav_vel))
        y_vel = v_rad_meas - v_rad_pred
        S_vel = float((H_vel @ self.P @ H_vel.T)[0, 0]) + r_vel_std ** 2
        K_vel = (self.P @ H_vel.T) / max(S_vel, 1e-6)
        self.x = self.x + (K_vel[:, 0] * y_vel)
        self.P = (np.eye(6) - K_vel @ H_vel) @ self.P
        self.missed = 0
        self.hits += 1


class UAVRadarBezierEnv:
    """
    3D POMDP Environment with:
      - Variable number of objects N_ep in [4, 10]
      - Mixed-order Bezier curves (orders 0, 1, 2, 3) so objects enter & exit R_sense
      - Heterogeneous RCS, velocities, and variable episode SNRs [-5, +20 dB]
      - Persistent KF track slots + explicit object-count features & 1-to-1 Hungarian reward
    """

    def __init__(self, radar_cfg: RadarConfig, rl_cfg: TD3PGConfig, rng: np.random.Generator):
        self.rcfg = radar_cfg
        self.cfg = rl_cfg
        self.rng = rng
        self.array = PlanarArray3D(radar_cfg)
        self.r_grid = radar_cfg.range_grid
        self.v_grid = radar_cfg.doppler_vel_grid

        self.step_idx = 0
        self.uav_pos = np.zeros(3, dtype=np.float64)
        self.uav_vel = np.zeros(3, dtype=np.float64)
        self.snr_db = 10.0
        self.n_objects = 6
        self.scenario_name = "dense_swarm"
        self.last_n_detections = 0
        self.orders = np.zeros(self.n_objects, dtype=int)
        self.rcs_amp = np.ones(self.n_objects, dtype=np.complex128)
        self.pos_traj = np.zeros((1, 1, 3), dtype=np.float64)
        self.vel_traj = np.zeros((1, 1, 3), dtype=np.float64)
        self.track_slots: List[Optional[KalmanTrack]] = [None] * self.cfg.n_max_objects

    @staticmethod
    def _eval_bezier(ctrl: np.ndarray, tau: float, dur: float) -> Tuple[np.ndarray, np.ndarray]:
        deg = len(ctrl) - 1
        if deg == 0:
            return ctrl[0].copy(), np.zeros(3, dtype=np.float64)
        if deg == 1:
            pos = (1.0 - tau) * ctrl[0] + tau * ctrl[1]
            vel = (ctrl[1] - ctrl[0]) / dur
            return pos, vel
        if deg == 2:
            pos = ((1.0 - tau) ** 2) * ctrl[0] + 2.0 * (1.0 - tau) * tau * ctrl[1] + (tau ** 2) * ctrl[2]
            vel = (2.0 * (1.0 - tau) * (ctrl[1] - ctrl[0]) + 2.0 * tau * (ctrl[2] - ctrl[1])) / dur
            return pos, vel
        pos = (
            ((1.0 - tau) ** 3) * ctrl[0]
            + 3.0 * ((1.0 - tau) ** 2) * tau * ctrl[1]
            + 3.0 * (1.0 - tau) * (tau ** 2) * ctrl[2]
            + (tau ** 3) * ctrl[3]
        )
        vel = 3.0 * (
            ((1.0 - tau) ** 2) * (ctrl[1] - ctrl[0])
            + 2.0 * (1.0 - tau) * tau * (ctrl[2] - ctrl[1])
            + (tau ** 2) * (ctrl[3] - ctrl[2])
        ) / dur
        return pos, vel

    def _sample_scene(self, fixed_n: Optional[int] = None, scenario: Optional[str] = None) -> None:
        scenarios = ["asymmetric_clusters", "cross_ingress_egress", "dense_swarm", "sweeping_drift"]
        if scenario is None:
            scenario = str(self.rng.choice(scenarios, p=[0.28, 0.28, 0.24, 0.20]))
        self.scenario_name = scenario

        if fixed_n is not None:
            self.n_objects = int(fixed_n)
        elif scenario == "dense_swarm":
            self.n_objects = int(self.rng.integers(max(7, self.cfg.min_objects_ep), self.cfg.max_objects_ep + 1))
        else:
            self.n_objects = int(self.rng.integers(self.cfg.min_objects_ep, self.cfg.max_objects_ep + 1))

        T = self.cfg.horizon_t
        dur = T * self.cfg.dt
        self.orders = self.rng.choice([0, 1, 2, 3], size=self.n_objects, p=[0.15, 0.25, 0.30, 0.30])
        rcs_pow = self.rng.uniform(0.75, 1.95, size=self.n_objects)
        phases = self.rng.uniform(0.0, 2.0 * np.pi, size=self.n_objects)
        self.rcs_amp = np.sqrt(rcs_pow) * np.exp(1j * phases)

        self.pos_traj = np.zeros((T + 1, self.n_objects, 3), dtype=np.float64)
        self.vel_traj = np.zeros((T + 1, self.n_objects, 3), dtype=np.float64)

        major_side = 1.0 if self.rng.random() < 0.5 else -1.0
        drift_dir = np.array([
            self.rng.uniform(0.4, 1.0),
            major_side * self.rng.uniform(0.4, 1.0),
            self.rng.uniform(-0.2, 0.2),
        ])
        drift_dir = drift_dir / max(float(np.linalg.norm(drift_dir)), 1e-6)

        for i in range(self.n_objects):
            deg = int(self.orders[i])
            if scenario == "asymmetric_clusters":
                on_major = i < max(2, int(0.75 * self.n_objects))
                az0 = float((major_side if on_major else -major_side) * self.rng.uniform(0.35, 1.65))
                el0 = float(self.rng.uniform(-0.45, 0.45))
                r0 = float(self.rng.uniform(13.0, 22.0)) if on_major else float(self.rng.uniform(17.0, 25.5))
                r_end = float(self.rng.uniform(22.0, 31.0)) if (i % 3 == 0) else float(self.rng.uniform(15.0, 24.0))
                az_end = az0 + float(self.rng.uniform(-0.35, 0.35))
                el_end = float(np.clip(el0 + self.rng.uniform(-0.25, 0.25), -0.65, 0.65))
            elif scenario == "cross_ingress_egress":
                ang_base = float((i % 4) * (0.5 * np.pi) + self.rng.uniform(-0.35, 0.35))
                el0 = float(self.rng.uniform(-0.45, 0.45))
                if i % 2 == 0:
                    r0 = float(self.rng.uniform(11.0, 19.0))
                    r_end = float(self.rng.uniform(26.0, 33.5))
                else:
                    r0 = float(self.rng.uniform(25.5, 32.0))
                    r_end = float(self.rng.uniform(11.0, 19.5))
                az0 = ang_base
                az_end = ang_base + float(self.rng.uniform(-0.45, 0.45))
                el_end = float(np.clip(el0 + self.rng.uniform(-0.35, 0.35), -0.75, 0.75))
            elif scenario == "sweeping_drift":
                az0 = float(self.rng.uniform(-np.pi, np.pi))
                el0 = float(self.rng.uniform(-0.40, 0.40))
                r0 = float(self.rng.uniform(10.0, 20.0))
                p0 = np.array([r0 * np.cos(el0) * np.cos(az0), r0 * np.cos(el0) * np.sin(az0), r0 * np.sin(el0)])
                p_end = p0 + drift_dir * float(self.rng.uniform(12.0, 20.0)) + self.rng.uniform(-3.0, 3.0, size=3)
                az_end, el_end, r_end = az0, el0, r0
            else:
                az0 = float(self.rng.uniform(-np.pi, np.pi))
                el0 = float(self.rng.uniform(-0.55, 0.55))
                r0 = float(self.rng.uniform(11.0, 27.0))
                r_end = float(self.rng.uniform(11.0, 27.0))
                az_end = az0 + float(self.rng.uniform(-0.65, 0.65))
                el_end = float(np.clip(el0 + self.rng.uniform(-0.35, 0.35), -0.75, 0.75))

            if scenario != "sweeping_drift":
                p0 = np.array([r0 * np.cos(el0) * np.cos(az0), r0 * np.cos(el0) * np.sin(az0), r0 * np.sin(el0)])
                p_end = np.array([
                    r_end * np.cos(el_end) * np.cos(az_end),
                    r_end * np.cos(el_end) * np.sin(az_end),
                    r_end * np.sin(el_end),
                ])

            if deg == 0:
                ctrl = np.array([p0])
            elif deg == 1:
                ctrl = np.array([p0, p_end])
            elif deg == 2:
                mid = 0.5 * (p0 + p_end) + self.rng.uniform(-5.5, 5.5, size=3)
                ctrl = np.array([p0, mid, p_end])
            else:
                chord = p_end - p0
                perp = np.array([-chord[1], chord[0], 0.5 * chord[2]])
                perp = perp / max(np.linalg.norm(perp), 1e-6)
                c1 = p0 + 0.33 * chord + self.rng.uniform(3.5, 7.5) * perp * (1 if i % 2 == 0 else -1)
                c2 = p0 + 0.67 * chord + self.rng.uniform(-7.0, 7.0) * perp
                ctrl = np.array([p0, c1, c2, p_end])

            for t in range(T + 1):
                tau = float(t) / float(T)
                self.pos_traj[t, i], self.vel_traj[t, i] = self._eval_bezier(ctrl, tau, dur)

    def reset(self, snr_db: Optional[float] = None, fixed_n: Optional[int] = None, scenario: Optional[str] = None) -> np.ndarray:
        self.step_idx = 0
        self.uav_pos = np.zeros(3, dtype=np.float64)
        self.uav_vel = np.zeros(3, dtype=np.float64)
        if snr_db is None:
            self.snr_db = float(self.rng.uniform(self.cfg.snr_range_db[0], self.cfg.snr_range_db[1]))
        else:
            self.snr_db = float(snr_db)
        self._sample_scene(fixed_n=fixed_n, scenario=scenario)
        self.track_slots = [None] * self.cfg.n_max_objects
        self.last_n_detections = 0

        init_w = np.zeros(self.cfg.n_max_objects + 5, dtype=np.float64)
        init_w[self.cfg.n_max_objects] = 2.0
        self._sense_and_kf_update(init_w, t_idx=0)
        return self.get_state_vector()

    @staticmethod
    def _rel_spherical(target_pos: np.ndarray, target_vel: np.ndarray, uav_pos: np.ndarray, uav_vel: np.ndarray) -> Tuple[float, float, float, float]:
        dp = target_pos - uav_pos
        d = max(float(np.linalg.norm(dp)), 1e-6)
        horiz = max(float(np.hypot(dp[0], dp[1])), 1e-6)
        az = float(np.arctan2(dp[1], dp[0]))
        el = float(np.arctan2(dp[2], horiz))
        u_los = dp / d
        v_rad = float(np.dot(u_los, target_vel - uav_vel))
        return d, az, el, v_rad

    def decode_beam_action(self, w_vec: np.ndarray, ref_uav_pos: np.ndarray) -> Tuple[List[float], List[float], List[float], float, float, float, float]:
        n_slots = self.cfg.n_max_objects
        lobe_az, lobe_el, raw_weights = [], [], []
        for k in range(n_slots):
            trk = self.track_slots[k]
            if trk is not None:
                dp = trk.x[:3] - ref_uav_pos
                horiz = max(float(np.hypot(dp[0], dp[1])), 1e-6)
                lobe_az.append(float(np.clip(np.arctan2(dp[1], dp[0]), -self.rcfg.az_max_rad, self.rcfg.az_max_rad)))
                lobe_el.append(float(np.clip(np.arctan2(dp[2], horiz), -self.rcfg.el_max_rad, self.rcfg.el_max_rad)))
                raw_weights.append(float(np.exp(np.clip(1.2 * w_vec[k], -2.0, 2.0))))

        p_tot = self.rcfg.p_min + 0.5 * (w_vec[n_slots] + 1.0) * (self.rcfg.p_max - self.rcfg.p_min)
        kappa = self.rcfg.kappa_min + 0.5 * (w_vec[n_slots + 1] + 1.0) * (self.rcfg.kappa_max - self.rcfg.kappa_min)
        bw_fm = self.rcfg.bw_min_hz + 0.5 * (w_vec[n_slots + 2] + 1.0) * (self.rcfg.bw_max_hz - self.rcfg.bw_min_hz)
        t_cf = self.rcfg.t_cf_min_sec + 0.5 * (w_vec[n_slots + 3] + 1.0) * (self.rcfg.t_cf_max_sec - self.rcfg.t_cf_min_sec)

        search_az = [-2.4, -0.8, 0.8, 2.4][self.step_idx % 4]
        lobe_az.append(float(search_az))
        lobe_el.append(float([-0.25, 0.25, -0.25, 0.0][self.step_idx % 4]))
        if raw_weights:
            n_act = len(raw_weights)
            s_act = max(sum(raw_weights), 1e-8)
            track_share = 0.82
            lobe_rho = [track_share * (0.35 / n_act + 0.65 * (r_i / s_act)) for r_i in raw_weights]
            lobe_rho.append(1.0 - track_share)
        else:
            lobe_rho = [1.0]
        return lobe_az, lobe_el, lobe_rho, float(p_tot), float(kappa), float(bw_fm), float(t_cf)

    def _sense_and_kf_update(self, w_vec: np.ndarray, t_idx: int) -> Dict[str, Any]:
        for trk in self.track_slots:
            if trk is not None:
                trk.predict()

        lobe_az, lobe_el, lobe_rho, p_tot, kappa, bw_fm, t_cf = self.decode_beam_action(w_vec, self.uav_pos)

        dr_bin = self.r_grid[1] - self.r_grid[0]
        dv_bin = self.v_grid[1] - self.v_grid[0]
        res_r = max(0.80 * dr_bin, (self.rcfg.c / (2.0 * bw_fm)) * 0.90)
        res_v = max(0.80 * dv_bin, (self.rcfg.wavelength / (2.0 * t_cf)) * 1.10)

        rd_map = np.zeros((self.rcfg.m_range_bins, self.rcfg.m_doppler_bins), dtype=np.complex128)
        visible_truths = []

        for i in range(self.n_objects):
            p_i = self.pos_traj[t_idx, i]
            v_i = self.vel_traj[t_idx, i]
            d_i, az_i, el_i, vr_i = self._rel_spherical(p_i, v_i, self.uav_pos, self.uav_vel)
            if d_i <= self.rcfg.r_sense:
                g_i = float(self.array.multi_lobe_gain(lobe_az, lobe_el, lobe_rho, kappa, np.array(az_i), np.array(el_i)))
                path_loss = (self.rcfg.r_ref / max(d_i, 4.0)) ** 2
                amp_i = np.sqrt(p_tot) * path_loss * self.rcs_amp[i] * max(g_i, 0.18)
                arg_r = (self.r_grid - d_i) / res_r
                arg_v = (self.v_grid - vr_i) / res_v
                rd_map += amp_i * np.outer(np.exp(-0.5 * arg_r ** 2), np.exp(-0.5 * arg_v ** 2))
                visible_truths.append((i, d_i, az_i, el_i, vr_i, g_i))

        snr_lin = 10.0 ** (self.snr_db / 10.0)
        bw_norm = (bw_fm - self.rcfg.bw_min_hz) / (self.rcfg.bw_max_hz - self.rcfg.bw_min_hz)
        sigma_z2 = float((0.25 / max(snr_lin, 1e-12)) * (0.7 + 0.3 * bw_norm))
        noise = np.sqrt(0.5 * sigma_z2) * (
            self.rng.standard_normal(rd_map.shape) + 1j * self.rng.standard_normal(rd_map.shape)
        )
        rd_obs = rd_map + noise
        rd_pow = np.abs(rd_obs) ** 2

        med_noise = float(np.median(rd_pow)) + 1e-12
        local_max = maximum_filter(rd_pow, size=(5, 5))
        peaks_mask = (rd_pow == local_max) & (rd_pow > 5.0 * med_noise)
        peak_rc, peak_vc = np.where(peaks_mask)

        detections = []
        for r_idx, v_idx in zip(peak_rc, peak_vc):
            d_meas = float(self.r_grid[r_idx])
            vr_meas = float(self.v_grid[v_idx])
            pk_snr = float(rd_pow[r_idx, v_idx] / med_noise)

            if visible_truths:
                dists_rd = [np.hypot((d_meas - vt[1]) / 1.5, (vr_meas - vt[4]) / 2.0) for vt in visible_truths]
                best_vt = visible_truths[int(np.argmin(dists_rd))]
                if min(dists_rd) < 3.5:
                    ang_std = float(np.deg2rad(1.6) / np.sqrt(max(pk_snr / 8.0, 0.20) * max(best_vt[5], 0.15)))
                    az_meas = best_vt[2] + self.rng.normal(0.0, ang_std)
                    el_meas = best_vt[3] + self.rng.normal(0.0, ang_std)
                    u_dir = np.array([np.cos(el_meas) * np.cos(az_meas), np.cos(el_meas) * np.sin(az_meas), np.sin(el_meas)])
                    z_pos = self.uav_pos + d_meas * u_dir
                    pos_std = max(0.30, res_r * 0.45 / np.sqrt(max(pk_snr / 10.0, 0.25)))
                    vel_std = max(0.40, res_v * 0.55 / np.sqrt(max(pk_snr / 10.0, 0.25)))
                    detections.append((z_pos, vr_meas, pos_std, vel_std))

        self.last_n_detections = len(detections)
        used_slots = set()
        for z_pos, vr_meas, pos_std, vel_std in detections:
            best_slot = -1
            best_dist = 7.0
            for idx_trk, trk in enumerate(self.track_slots):
                if trk is None or idx_trk in used_slots:
                    continue
                d_assoc = float(np.linalg.norm(trk.x[:3] - z_pos))
                if d_assoc < best_dist:
                    best_dist = d_assoc
                    best_slot = idx_trk
            if best_slot >= 0:
                self.track_slots[best_slot].update(z_pos, vr_meas, self.uav_pos, self.uav_vel, pos_std, vel_std)
                used_slots.add(best_slot)
            else:
                is_dup = any(
                    float(np.linalg.norm(self.track_slots[u].x[:3] - z_pos)) < 5.5
                    for u in used_slots
                    if self.track_slots[u] is not None
                )
                if not is_dup:
                    for idx_trk in range(self.cfg.n_max_objects):
                        if self.track_slots[idx_trk] is None:
                            dp_z = z_pos - self.uav_pos
                            u_z = dp_z / max(float(np.linalg.norm(dp_z)), 1.0)
                            init_vel = self.uav_vel + vr_meas * u_z
                            self.track_slots[idx_trk] = KalmanTrack(z_pos, init_vel, self.cfg.dt)
                            used_slots.add(idx_trk)
                            break

        # Post-update duplicate track merging (suppresses 2-for-1 sidelobe splits)
        n_slots = self.cfg.n_max_objects
        for i_t in range(n_slots):
            ti = self.track_slots[i_t]
            if ti is None:
                continue
            for j_t in range(i_t + 1, n_slots):
                tj = self.track_slots[j_t]
                if tj is None:
                    continue
                dp_ij = float(np.linalg.norm(ti.x[:3] - tj.x[:3]))
                dv_ij = float(np.linalg.norm(ti.x[3:] - tj.x[3:]))
                if dp_ij < 4.5 and dv_ij < 4.0:
                    if (ti.hits, -ti.missed) >= (tj.hits, -tj.missed):
                        self.track_slots[j_t] = None
                    else:
                        self.track_slots[i_t] = None
                        break

        for idx_trk, trk in enumerate(self.track_slots):
            if trk is not None:
                if trk.missed > 4 or np.linalg.norm(trk.x[:3] - self.uav_pos) > self.rcfg.r_sense * 1.25:
                    self.track_slots[idx_trk] = None

        return {
            "p_tot": p_tot,
            "kappa": kappa,
            "bw_fm_mhz": bw_fm / 1e6,
            "t_cf_ms": t_cf * 1e3,
            "lobe_az": lobe_az,
            "lobe_el": lobe_el,
            "lobe_rho": lobe_rho,
            "n_visible_true": len(visible_truths),
            "n_detections": len(detections),
        }

    def get_state_vector(self) -> np.ndarray:
        s = np.zeros(10 + 11 * self.cfg.n_max_objects, dtype=np.float64)
        n_active = sum(1 for trk in self.track_slots if trk is not None)
        s[0:3] = self.uav_pos / self.rcfg.r_sense
        s[3:6] = self.uav_vel / self.cfg.v_uav_max
        s[6] = float(self.step_idx) / float(self.cfg.horizon_t)
        s[7] = np.clip((self.snr_db + 5.0) / 25.0, 0.0, 1.0)
        s[8] = float(n_active) / float(self.cfg.n_max_objects)
        s[9] = min(float(self.last_n_detections) / float(self.cfg.n_max_objects), 1.0)

        for k, trk in enumerate(self.track_slots):
            if trk is not None:
                base = 10 + 11 * k
                rel_p = trk.x[:3] - self.uav_pos
                s[base] = 1.0
                s[base + 1 : base + 4] = rel_p / self.rcfg.r_sense
                s[base + 4 : base + 7] = trk.x[3:] / self.cfg.v_uav_max
                s[base + 7] = np.clip(np.trace(trk.P[:3, :3]) / 15.0, 0.0, 1.0)
                s[base + 8] = np.clip(np.trace(trk.P[3:, 3:]) / 15.0, 0.0, 1.0)
                s[base + 9] = trk.missed / 5.0
                s[base + 10] = min(float(trk.hits) / 10.0, 1.0)
        return s

    def get_slot_features_for_refiner(self) -> Tuple[np.ndarray, np.ndarray]:
        n_s = self.cfg.n_max_objects
        feat = np.zeros((n_s, 15), dtype=np.float64)
        mask = np.zeros(n_s, dtype=np.float64)
        glob = np.array([
            float(self.step_idx) / float(self.cfg.horizon_t),
            np.clip((self.snr_db + 5.0) / 25.0, 0.0, 1.0),
            float(sum(1 for t in self.track_slots if t is not None)) / float(n_s),
            min(float(self.last_n_detections) / float(n_s), 1.0),
        ])
        for k, trk in enumerate(self.track_slots):
            if trk is not None:
                mask[k] = 1.0
                rel_p = (trk.x[:3] - self.uav_pos) / self.rcfg.r_sense
                vel_n = trk.x[3:] / self.cfg.v_uav_max
                feat[k, 0:3] = rel_p
                feat[k, 3:6] = vel_n
                feat[k, 6] = np.clip(np.trace(trk.P[:3, :3]) / 15.0, 0.0, 1.0)
                feat[k, 7] = np.clip(np.trace(trk.P[3:, 3:]) / 15.0, 0.0, 1.0)
                feat[k, 8] = trk.missed / 5.0
                feat[k, 9] = min(float(trk.hits) / 10.0, 1.0)
                feat[k, 10] = float(np.linalg.norm(rel_p))
                feat[k, 11:15] = glob
        return feat, mask

    def compute_tracking_metrics_and_reward(
        self,
        t_idx: int,
        v_uav_next: np.ndarray,
        p_tot: float,
        refiner: Optional[TrackerRefinerNet] = None,
    ) -> Tuple[float, float, float, float, int, float, float, Dict[str, np.ndarray]]:
        n_s = self.cfg.n_max_objects
        slot_feat, slot_mask = self.get_slot_features_for_refiner()
        if refiner is not None:
            p_exist_slot, dp_corr_slot, dv_corr_slot = refiner.predict_slots(slot_feat)
        else:
            p_exist_slot = slot_mask.copy()
            dp_corr_slot = np.zeros((n_s, 3), dtype=np.float64)
            dv_corr_slot = np.zeros((n_s, 3), dtype=np.float64)

        active_indices = [k for k, trk in enumerate(self.track_slots) if trk is not None]
        all_pos_sq = [100.0] * self.n_objects
        all_vel_sq = [64.0] * self.n_objects
        in_scope_flags = []
        n_in_scope = 0

        for i in range(self.n_objects):
            p_true = self.pos_traj[t_idx, i]
            in_scope = float(np.linalg.norm(p_true - self.uav_pos)) <= self.rcfg.r_sense
            in_scope_flags.append(in_scope)
            if in_scope:
                n_in_scope += 1

        targ_exist = np.zeros(n_s, dtype=np.float64)
        targ_dp = np.zeros((n_s, 3), dtype=np.float64)
        targ_dv = np.zeros((n_s, 3), dtype=np.float64)

        n_ghosts = len(active_indices)
        if active_indices:
            cost_mat = np.zeros((self.n_objects, len(active_indices)), dtype=np.float64)
            for i in range(self.n_objects):
                p_true = self.pos_traj[t_idx, i]
                for j, k in enumerate(active_indices):
                    cost_mat[i, j] = float(np.linalg.norm(self.track_slots[k].x[:3] - p_true))
            row_ind, col_ind = linear_sum_assignment(cost_mat)
            matched_tracks = 0
            for i, j in zip(row_ind, col_ind):
                if cost_mat[i, j] < 12.0:
                    k = active_indices[j]
                    p_true = self.pos_traj[t_idx, i]
                    v_true = self.vel_traj[t_idx, i]
                    trk = self.track_slots[k]
                    p_est = trk.x[:3] + dp_corr_slot[k]
                    v_est = trk.x[3:] + dv_corr_slot[k]
                    all_pos_sq[i] = min(float(np.sum((p_est - p_true) ** 2)), 100.0)
                    all_vel_sq[i] = min(float(np.sum((v_est - v_true) ** 2)), 64.0)
                    matched_tracks += 1
                    if in_scope_flags[i]:
                        targ_exist[k] = 1.0
                    targ_dp[k] = np.clip(p_true - trk.x[:3], -2.5, 2.5)
                    targ_dv[k] = np.clip(v_true - trk.x[3:], -2.0, 2.0)
            n_ghosts = len(active_indices) - matched_tracks

        in_pos_sq = [p for p, flg in zip(all_pos_sq, in_scope_flags) if flg]
        in_vel_sq = [v for v, flg in zip(all_vel_sq, in_scope_flags) if flg]

        if refiner is not None:
            est_count = float(refiner.estimate_count(p_exist_slot, slot_mask))
        else:
            est_count = float(np.sum((slot_mask > 0.5) & (p_exist_slot >= 0.5)))

        count_mae = float(abs(est_count - n_in_scope))

        # 1) Discovery & coverage bonus
        n_matched_in = sum(1 for i, flg in enumerate(in_scope_flags) if flg and all_pos_sq[i] < 99.0)
        coverage_bonus = 1.60 * (float(n_matched_in) / max(self.n_objects, 1))

        # 2) Smooth log-RMSE accuracy on tracked objects
        log_err_sum = 0.0
        n_matched_tot = 0
        for p_sq, v_sq in zip(all_pos_sq, all_vel_sq):
            if p_sq < 99.0:
                log_err_sum += np.log1p(p_sq) + self.cfg.alpha_vel * np.log1p(v_sq)
                n_matched_tot += 1
        acc_cost = 0.28 * (log_err_sum / max(self.n_objects, 1))
        miss_cost = 0.35 * (float(self.n_objects - n_matched_tot) / max(self.n_objects, 1))

        # 3) KF uncertainty reduction term
        active_cov = [np.trace(self.track_slots[k].P[:3, :3]) for k in active_indices]
        cov_cost = 0.12 * (float(np.mean(np.log1p(active_cov))) if active_cov else 2.5)

        # 4) Cardinality + ghost + energy penalty
        card_cost = 0.30 * (count_mae / max(self.n_objects, 1)) + 0.25 * (float(n_ghosts) / max(self.n_objects, 1))
        energy_cost = 0.02 * (p_tot + self.cfg.beta_flight * float(np.sum(v_uav_next ** 2)))

        reward = float(coverage_bonus - acc_cost - miss_cost - cov_cost - card_cost - energy_cost)

        all_pos_rmse = float(np.sqrt(np.mean(all_pos_sq)))
        in_pos_rmse = float(np.sqrt(np.mean(in_pos_sq))) if in_pos_sq else all_pos_rmse
        in_vel_rmse = float(np.sqrt(np.mean(in_vel_sq))) if in_vel_sq else float(np.sqrt(np.mean(all_vel_sq)))
        ref_data = {
            "feat": slot_feat,
            "mask": slot_mask,
            "targ_exist": targ_exist,
            "targ_dp": targ_dp,
            "targ_dv": targ_dv,
        }
        return float(reward), in_pos_rmse, in_vel_rmse, all_pos_rmse, n_in_scope, count_mae, est_count, ref_data

    def step(self, v_uav_next: np.ndarray, w_vec: np.ndarray, refiner: Optional[TrackerRefinerNet] = None) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        self.step_idx += 1
        speed = float(np.linalg.norm(v_uav_next))
        if speed > self.cfg.v_uav_max:
            v_uav_next = v_uav_next * (self.cfg.v_uav_max / speed)

        self.uav_vel = v_uav_next.copy()
        self.uav_pos = self.uav_pos + self.uav_vel * self.cfg.dt

        sense_info = self._sense_and_kf_update(w_vec, t_idx=self.step_idx)
        reward, in_pos_rmse, in_vel_rmse, all_pos_rmse, n_in_scope, count_mae, est_count, ref_data = self.compute_tracking_metrics_and_reward(
            self.step_idx, v_uav_next, sense_info["p_tot"], refiner=refiner
        )
        done = self.step_idx >= self.cfg.horizon_t
        next_state = self.get_state_vector()

        n_tracks = sum(1 for trk in self.track_slots if trk is not None)
        info = {
            **sense_info,
            "pos_rmse": in_pos_rmse,
            "vel_rmse": in_vel_rmse,
            "all_pos_rmse": all_pos_rmse,
            "n_in_scope": n_in_scope,
            "n_tracks": n_tracks,
            "count_mae": count_mae,
            "est_count": est_count,
            "ref_data": ref_data,
            "uav_pos": self.uav_pos.copy(),
            "uav_vel": self.uav_vel.copy(),
        }
        return next_state, reward, done, info
