"""Online Off-Policy Sequential Chained Actor-Critic (TD3PG) agent and replay buffers."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import RadarConfig, TD3PGConfig
from .models import MLPNetwork, SetObjectEncoder, TrackerRefinerNet


class ReplayBuffer:
    """Uniform off-policy experience replay buffer."""

    def __init__(self, state_dim: int, v_dim: int, w_dim: int, capacity: int):
        self.cap = capacity
        self.ptr = 0
        self.size = 0
        self.s = np.zeros((capacity, state_dim), dtype=np.float32)
        self.v = np.zeros((capacity, v_dim), dtype=np.float32)
        self.w = np.zeros((capacity, w_dim), dtype=np.float32)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.ns = np.zeros((capacity, state_dim), dtype=np.float32)
        self.d = np.zeros(capacity, dtype=np.float32)

    def add(self, s: np.ndarray, v: np.ndarray, w: np.ndarray, r: float, ns: np.ndarray, d: bool) -> None:
        self.s[self.ptr] = s
        self.v[self.ptr] = v
        self.w[self.ptr] = w
        self.r[self.ptr] = r
        self.ns[self.ptr] = ns
        self.d[self.ptr] = float(d)
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size: int, rng: np.random.Generator, device: torch.device) -> Tuple[torch.Tensor, ...]:
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.s[idx], device=device),
            torch.as_tensor(self.v[idx], device=device),
            torch.as_tensor(self.w[idx], device=device),
            torch.as_tensor(self.r[idx], device=device),
            torch.as_tensor(self.ns[idx], device=device),
            torch.as_tensor(self.d[idx], device=device),
        )


class HardEpisodeBuffer:
    """Stores transitions from hard episodes (low return / high CountMAE) for prioritized replay."""

    def __init__(self, state_dim: int, v_dim: int, w_dim: int, capacity: int = 15000):
        self.buf = ReplayBuffer(state_dim, v_dim, w_dim, capacity)

    def add_episode(self, transitions: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, bool]]) -> None:
        for tr in transitions:
            self.buf.add(*tr)


class TD3PGAgent:
    """
    PyTorch Sequential Chained Actor-Critic (TD3PG):
      - MoveNet pi_theta(s_t) -> v_uav_{t+1}
      - BeamNet pi_phi(s_t shifted to p_uav_{t+1}, p_uav_{t+1}, v_uav_{t+1}) -> w_t
      - Twin Critics Q_psi1, Q_psi2(s_t, v_uav_{t+1}, w_t)
      - Exact PyTorch autograd chain-rule gradient flow through BeamNet into MoveNet
    """

    def __init__(self, rcfg: RadarConfig, cfg: TD3PGConfig, rng: np.random.Generator, device: Optional[torch.device] = None):
        self.rcfg = rcfg
        self.cfg = cfg
        self.rng = rng
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.state_dim = 10 + 11 * cfg.n_max_objects  # 120
        self.v_dim = 3
        self.w_dim = cfg.n_max_objects + 5            # 15

        self.set_emb = 32
        self.set_enc = SetObjectEncoder(11, self.set_emb, cfg.n_max_objects).to(self.device)
        self.set_enc_targ = SetObjectEncoder(11, self.set_emb, cfg.n_max_objects).to(self.device)
        self.set_enc_targ.soft_update_from(self.set_enc, 1.0)
        self.opt_set = torch.optim.Adam(self.set_enc.parameters(), lr=cfg.lr_movenet)
        self.refiner = TrackerRefinerNet(15, 64, self.device)

        self.movenet = MLPNetwork(self.state_dim + 2 * self.set_emb, cfg.hidden_dims, self.v_dim).to(self.device)
        self.movenet_targ = MLPNetwork(self.state_dim + 2 * self.set_emb, cfg.hidden_dims, self.v_dim).to(self.device)
        self.movenet_targ.soft_update_from(self.movenet, 1.0)

        self.beam_in_dim = self.state_dim + 6
        self.beamnet = MLPNetwork(self.beam_in_dim, cfg.hidden_dims, self.w_dim).to(self.device)
        self.beamnet_targ = MLPNetwork(self.beam_in_dim, cfg.hidden_dims, self.w_dim).to(self.device)
        self.beamnet_targ.soft_update_from(self.beamnet, 1.0)

        self.critic_in_dim = self.state_dim + self.v_dim + self.w_dim
        self.q1 = MLPNetwork(self.critic_in_dim, cfg.hidden_dims, 1, out_scale=0.05).to(self.device)
        self.q2 = MLPNetwork(self.critic_in_dim, cfg.hidden_dims, 1, out_scale=0.05).to(self.device)
        self.q1_targ = MLPNetwork(self.critic_in_dim, cfg.hidden_dims, 1, out_scale=0.05).to(self.device)
        self.q2_targ = MLPNetwork(self.critic_in_dim, cfg.hidden_dims, 1, out_scale=0.05).to(self.device)
        self.q1_targ.soft_update_from(self.q1, 1.0)
        self.q2_targ.soft_update_from(self.q2, 1.0)

        self.opt_move = torch.optim.Adam(self.movenet.parameters(), lr=cfg.lr_movenet)
        self.opt_beam = torch.optim.Adam(self.beamnet.parameters(), lr=cfg.lr_beamnet)
        self.opt_q1 = torch.optim.Adam(self.q1.parameters(), lr=cfg.lr_critic)
        self.opt_q2 = torch.optim.Adam(self.q2.parameters(), lr=cfg.lr_critic)

        self.buffer = ReplayBuffer(self.state_dim, self.v_dim, self.w_dim, cfg.replay_capacity)
        self.hard_buffer = HardEpisodeBuffer(self.state_dim, self.v_dim, self.w_dim, 15000)
        self.total_updates = 0

    def save_checkpoint(self, path: str) -> None:
        torch.save(
            {
                "set_enc": self.set_enc.state_dict(),
                "refiner": self.refiner.state_dict(),
                "movenet": self.movenet.state_dict(),
                "beamnet": self.beamnet.state_dict(),
                "q1": self.q1.state_dict(),
                "q2": self.q2.state_dict(),
                "tau_exist": float(self.refiner.tau_exist),
            },
            path,
        )

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.set_enc.load_state_dict(ckpt["set_enc"])
        self.refiner.load_state_dict(ckpt["refiner"])
        self.movenet.load_state_dict(ckpt["movenet"])
        self.beamnet.load_state_dict(ckpt["beamnet"])
        self.q1.load_state_dict(ckpt["q1"])
        self.q2.load_state_dict(ckpt["q2"])
        self.refiner.tau_exist = float(ckpt.get("tau_exist", self.refiner.tau_exist))
        self.set_enc_targ.soft_update_from(self.set_enc, 1.0)
        self.movenet_targ.soft_update_from(self.movenet, 1.0)
        self.beamnet_targ.soft_update_from(self.beamnet, 1.0)
        self.q1_targ.soft_update_from(self.q1, 1.0)
        self.q2_targ.soft_update_from(self.q2, 1.0)

    def _encode_with_set(self, s_batch: torch.Tensor, enc: SetObjectEncoder) -> torch.Tensor:
        bsz = s_batch.shape[0]
        n_obj = self.cfg.n_max_objects
        slots = s_batch[:, 10:].reshape(bsz, n_obj, 11)
        mask = slots[:, :, 0:1]
        h_set = enc(slots, mask)
        return torch.cat([s_batch, h_set], dim=-1)

    def _build_beam_input(self, s_batch: torch.Tensor, v_norm_batch: torch.Tensor) -> torch.Tensor:
        """Out-of-place differentiable spatial shift so autograd flows cleanly through BeamNet into MoveNet."""
        dv_norm = (v_norm_batch * self.cfg.v_uav_max * self.cfg.dt) / self.rcfg.r_sense
        parts = [s_batch[:, :10]]
        for k in range(self.cfg.n_max_objects):
            base = 10 + 11 * k
            active = s_batch[:, base : base + 1]
            rel_p_shifted = s_batch[:, base + 1 : base + 4] - active * dv_norm
            parts.append(active)
            parts.append(rel_p_shifted)
            parts.append(s_batch[:, base + 4 : base + 11])
        s_shifted = torch.cat(parts, dim=-1)
        p_next_norm = s_batch[:, 0:3] + dv_norm
        return torch.cat([s_shifted, p_next_norm, v_norm_batch], dim=-1)

    @torch.no_grad()
    def select_action(self, state: np.ndarray, expl_noise: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        s_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        m_in = self._encode_with_set(s_t, self.set_enc)
        raw_v = torch.tanh(self.movenet(m_in)).squeeze(0).cpu().numpy().astype(np.float64)
        if expl_noise > 0.0:
            raw_v = np.clip(raw_v + expl_noise * self.rng.standard_normal(self.v_dim), -1.0, 1.0)
        v_uav = raw_v * self.cfg.v_uav_max
        speed = float(np.linalg.norm(v_uav))
        if speed > self.cfg.v_uav_max:
            v_uav = v_uav * (self.cfg.v_uav_max / speed)
            raw_v = v_uav / self.cfg.v_uav_max

        v_t = torch.as_tensor(raw_v, dtype=torch.float32, device=self.device).unsqueeze(0)
        beam_in = self._build_beam_input(s_t, v_t)
        raw_w = torch.tanh(self.beamnet(beam_in)).squeeze(0).cpu().numpy().astype(np.float64)
        if expl_noise > 0.0:
            raw_w = np.clip(raw_w + expl_noise * self.rng.standard_normal(self.w_dim), -1.0, 1.0)
        return raw_v, v_uav, raw_w

    def train_step(self) -> Dict[str, float]:
        if self.buffer.size < self.cfg.batch_size:
            return {"q1_loss": 0.0, "q2_loss": 0.0, "actor_loss": 0.0}

        self.total_updates += 1
        n_hard = int(round(self.cfg.batch_size * self.cfg.hard_mix_ratio))
        if n_hard > 0 and self.hard_buffer.buf.size >= max(n_hard, self.cfg.batch_size // 2):
            n_reg = self.cfg.batch_size - n_hard
            s1, v1, w1, r1, ns1, d1 = self.buffer.sample(n_reg, self.rng, self.device)
            s2, v2, w2, r2, ns2, d2 = self.hard_buffer.buf.sample(n_hard, self.rng, self.device)
            s = torch.cat([s1, s2], dim=0)
            v_norm = torch.cat([v1, v2], dim=0)
            w = torch.cat([w1, w2], dim=0)
            r = torch.cat([r1, r2], dim=0)
            ns = torch.cat([ns1, ns2], dim=0)
            d = torch.cat([d1, d2], dim=0)
        else:
            s, v_norm, w, r, ns, d = self.buffer.sample(self.cfg.batch_size, self.rng, self.device)

        with torch.no_grad():
            nv_raw = torch.tanh(self.movenet_targ(self._encode_with_set(ns, self.set_enc_targ)))
            nv_noise = (torch.randn_like(nv_raw) * self.cfg.target_noise_std).clamp(
                -self.cfg.target_noise_clip, self.cfg.target_noise_clip
            )
            nv_smooth = (nv_raw + nv_noise).clamp(-1.0, 1.0)

            nbeam_in = self._build_beam_input(ns, nv_smooth)
            nw_raw = torch.tanh(self.beamnet_targ(nbeam_in))
            nw_noise = (torch.randn_like(nw_raw) * self.cfg.target_noise_std).clamp(
                -self.cfg.target_noise_clip, self.cfg.target_noise_clip
            )
            nw_smooth = (nw_raw + nw_noise).clamp(-1.0, 1.0)

            nsa = torch.cat([ns, nv_smooth, nw_smooth], dim=-1)
            q1_next = self.q1_targ(nsa).squeeze(-1)
            q2_next = self.q2_targ(nsa).squeeze(-1)
            y_targ = r + self.cfg.gamma * (1.0 - d) * torch.minimum(q1_next, q2_next)

        sa = torch.cat([s, v_norm, w], dim=-1)
        q1_pred = self.q1(sa).squeeze(-1)
        q1_loss = F.smooth_l1_loss(q1_pred, y_targ, beta=self.cfg.huber_delta)
        self.opt_q1.zero_grad()
        q1_loss.backward()
        nn.utils.clip_grad_norm_(self.q1.parameters(), self.cfg.grad_clip)
        self.opt_q1.step()

        q2_pred = self.q2(sa).squeeze(-1)
        q2_loss = F.smooth_l1_loss(q2_pred, y_targ, beta=self.cfg.huber_delta)
        self.opt_q2.zero_grad()
        q2_loss.backward()
        nn.utils.clip_grad_norm_(self.q2.parameters(), self.cfg.grad_clip)
        self.opt_q2.step()

        actor_loss_val = 0.0
        if self.total_updates % self.cfg.policy_delay == 0:
            for p in self.q1.parameters():
                p.requires_grad_(False)

            m_in = self._encode_with_set(s, self.set_enc)
            v_tilde = torch.tanh(self.movenet(m_in))
            beam_in = self._build_beam_input(s, v_tilde)
            w_tilde = torch.tanh(self.beamnet(beam_in))
            sa_pi = torch.cat([s, v_tilde, w_tilde], dim=-1)
            actor_loss = -self.q1(sa_pi).mean()

            self.opt_move.zero_grad()
            self.opt_set.zero_grad()
            self.opt_beam.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.beamnet.parameters(), self.cfg.grad_clip)
            nn.utils.clip_grad_norm_(self.movenet.parameters(), self.cfg.grad_clip)
            nn.utils.clip_grad_norm_(self.set_enc.parameters(), self.cfg.grad_clip)
            self.opt_beam.step()
            self.opt_move.step()
            self.opt_set.step()

            for p in self.q1.parameters():
                p.requires_grad_(True)

            actor_loss_val = float(actor_loss.item())
            self.q1_targ.soft_update_from(self.q1, self.cfg.tau)
            self.q2_targ.soft_update_from(self.q2, self.cfg.tau)
            self.movenet_targ.soft_update_from(self.movenet, self.cfg.tau)
            self.beamnet_targ.soft_update_from(self.beamnet, self.cfg.tau)
            self.set_enc_targ.soft_update_from(self.set_enc, self.cfg.tau)

        return {
            "q1_loss": float(q1_loss.item()),
            "q2_loss": float(q2_loss.item()),
            "actor_loss": actor_loss_val,
        }
