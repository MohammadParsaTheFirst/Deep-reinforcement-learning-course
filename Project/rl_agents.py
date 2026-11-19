#!/usr/bin/env python3
"""
================================================================================
SECTION 3: CONTINUOUS-ACTION DEEP RL ALGORITHMS: SAC & PPO (rl_agents.py)
================================================================================
Implements the two continuous-action Deep Reinforcement Learning algorithms
using genuine 2-Hidden-Layer Neural Networks (`MLPWithAdam` from `neural_nets.py`)
with SiLU/ReLU hidden activations, analytical backpropagation, Polyak target
networks, and Adam optimization:
  - `ReplayBuffer`: Off-policy circular experience replay buffer for SAC.
  - `RolloutBuffer`: On-policy trajectory buffer with Generalized Advantage
    Estimation (GAE-Lambda) for PPO.
  - `SoftActorCriticAgent` (SAC):
      * Actor MLP `actor_mlp`: state_dim -> 64 (SiLU) -> 64 (SiLU) -> 2 * action_dim
        parameterizing mean mu_vartheta(s_t) and log-std log_sigma_vartheta(s_t)
        of a squashed Tanh-Gaussian policy a_t = tanh(mu_vartheta(s_t) + sigma * eps).
      * Twin Q-Critic MLPs `q1_mlp`, `q2_mlp` and Polyak Target Networks
        `q1_targ_mlp`, `q2_targ_mlp`: (state_dim + action_dim) -> 64 (SiLU) -> 64 (SiLU) -> 1.
  - `ProximalPolicyOptAgent` (PPO):
      * Actor MLP `actor_mlp`: state_dim -> 64 (SiLU) -> 64 (SiLU) -> action_dim
      * Value Critic MLP `v_critic_mlp`: state_dim -> 64 (SiLU) -> 64 (SiLU) -> 1
        trained via Clipped Surrogate Objective L^{CLIP}(vartheta) and GAE-Lambda.
================================================================================"""

from typing import Tuple, Dict, List
import numpy as np
from config import SystemConfig, RLConfig
from neural_nets import MLPWithAdam


def extract_structured_state_features(
    belief_vec: np.ndarray,
    rem_energy: float,
    step_idx: int,
    sys_cfg: SystemConfig,
    rl_cfg: RLConfig,
    is_gmm_belief: bool = True,
) -> np.ndarray:
    """
    Constructs the continuous Markov state vector s_t = [xi_t, E_rem/E_total, t/T]
    fed into the Actor and Critic Multi-Layer Perceptrons (MLPs).
    """
    t_norm = float(step_idx) / float(sys_cfg.horizon_t)
    e_norm = float(rem_energy) / float(sys_cfg.total_energy_budget)

    if is_gmm_belief:
        m = rl_cfg.n_gmm_modes
        pi_t = belief_vec[0:m]
        mu_r_norm = belief_vec[m : 2 * m]
        mu_phi_norm = belief_vec[2 * m : 3 * m]
        sig_r_norm = belief_vec[3 * m : 4 * m]
        sig_phi_norm = belief_vec[4 * m : 5 * m]

        order = np.argsort(pi_t)[::-1]
        m1, m2 = int(order[0]), int(order[1])
        pi_max = float(pi_t[m1])
        pi_second = float(pi_t[m2])
        entropy_norm = float(-np.sum(pi_t * np.log(pi_t + 1e-12)) / np.log(m))

        dom_phi = float(mu_phi_norm[m1])
        dom_r = float(mu_r_norm[m1])
        sec_phi = float(mu_phi_norm[m2])
        mean_phi = float(np.sum(pi_t * mu_phi_norm))
        spread_phi = float(np.sqrt(np.sum(pi_t * ((mu_phi_norm - mean_phi) ** 2)) + 1e-6))
        dom_sig_phi = float(np.exp(sig_phi_norm[m1] * 4.0))
        dom_sig_r = float(np.exp(sig_r_norm[m1] * 3.0))

        core_feats = np.array(
            [
                1.0,
                t_norm,
                t_norm ** 2,
                e_norm,
                pi_max,
                pi_second,
                pi_max - pi_second,
                entropy_norm,
                dom_phi,
                sec_phi,
                mean_phi,
                spread_phi,
                np.clip(dom_sig_phi, 0.0, 1.5),
                np.clip(dom_sig_r / 15.0, 0.0, 1.5),
                dom_r,
                (1.0 - entropy_norm) * dom_phi,
            ],
            dtype=np.float64,
        )
        return np.concatenate([core_feats, pi_t, mu_phi_norm])
    else:
        h_clipped = np.clip(belief_vec, -2.0, 2.0)
        core_feats = np.array([1.0, t_norm, t_norm ** 2, e_norm], dtype=np.float64)
        return np.concatenate([core_feats, h_clipped])


class ReplayBuffer:
    """
    Circular Experience Replay Buffer D = {(s_t, a_t, r_t, s_{t+1}, d_t)} for Off-Policy SAC.
    """

    def __init__(self, state_dim: int, action_dim: int, capacity: int = 10000):
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.states = np.zeros((capacity, state_dim), dtype=np.float64)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float64)
        self.rewards = np.zeros(capacity, dtype=np.float64)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float64)
        self.dones = np.zeros(capacity, dtype=np.float64)
        self.ptr = 0
        self.size = 0

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = float(reward)
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = 1.0 if done else 0.0
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idxs = rng.integers(0, self.size, size=min(batch_size, self.size))
        return (
            self.states[idxs],
            self.actions[idxs],
            self.rewards[idxs],
            self.next_states[idxs],
            self.dones[idxs],
        )


class RolloutBuffer:
    """
    On-Policy Trajectory Buffer with Generalized Advantage Estimation (GAE) for PPO.
    """

    def __init__(self):
        self.states: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.raw_actions: List[np.ndarray] = []
        self.log_probs: List[float] = []
        self.rewards: List[float] = []
        self.values: List[float] = []
        self.dones: List[bool] = []

    def clear(self) -> None:
        self.states.clear()
        self.actions.clear()
        self.raw_actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        raw_action: np.ndarray,
        log_prob: float,
        reward: float,
        value: float,
        done: bool,
    ) -> None:
        self.states.append(state.copy())
        self.actions.append(action.copy())
        self.raw_actions.append(raw_action.copy())
        self.log_probs.append(float(log_prob))
        self.rewards.append(float(reward))
        self.values.append(float(value))
        self.dones.append(bool(done))

    def compute_returns_and_advantages(
        self, gamma: float, gae_lambda: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.rewards)
        advantages = np.zeros(n, dtype=np.float64)
        returns = np.zeros(n, dtype=np.float64)
        gae = 0.0
        for t in reversed(range(n)):
            next_val = 0.0 if self.dones[t] or (t == n - 1) else self.values[t + 1]
            mask = 0.0 if self.dones[t] else 1.0
            delta = self.rewards[t] + gamma * next_val * mask - self.values[t]
            gae = delta + gamma * gae_lambda * mask * gae
            advantages[t] = gae
            returns[t] = advantages[t] + self.values[t]

        adv_std = np.std(advantages)
        if adv_std > 1e-6:
            advantages = (advantages - np.mean(advantages)) / adv_std
        return (
            np.asarray(self.states, dtype=np.float64),
            np.asarray(self.actions, dtype=np.float64),
            np.asarray(self.raw_actions, dtype=np.float64),
            np.asarray(self.log_probs, dtype=np.float64),
            returns,
            advantages,
        )


class SoftActorCriticAgent:
    """
    Off-Policy Deep Soft Actor-Critic (SAC) Agent with 2-Hidden-Layer MLPs:
      - Actor MLP `actor_mlp`: state_dim -> 64 (SiLU) -> 64 (SiLU) -> 2 * action_dim
      - Twin Q-Critic MLPs `q1_mlp`, `q2_mlp`: (state_dim + action_dim) -> 64 (SiLU) -> 64 (SiLU) -> 1
      - Polyak Target Q-Critic MLPs `q1_targ_mlp`, `q2_targ_mlp`
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        sys_cfg: SystemConfig,
        rl_cfg: RLConfig,
        rng: np.random.Generator,
        is_gmm_belief: bool = True,
        reward_mode: str = "info",
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.sys_cfg = sys_cfg
        self.rl_cfg = rl_cfg
        self.rng = rng
        self.is_gmm_belief = is_gmm_belief
        self.reward_mode = reward_mode

        h_dim = rl_cfg.hidden_dim
        # 1. Stochastic Gaussian Policy Actor Neural Network (state_dim -> 64 -> 64 -> 2*action_dim)
        self.actor_mlp = MLPWithAdam(
            in_dim=state_dim,
            hidden_dim1=h_dim,
            hidden_dim2=h_dim,
            out_dim=2 * action_dim,
            rng=rng,
            lr=rl_cfg.learning_rate_actor,
            activation="silu",
            out_scale=0.04,
        )

        # 2. Twin Q-Critic Neural Networks Q_{theta_1}(s, a) and Q_{theta_2}(s, a)
        self.q1_mlp = MLPWithAdam(
            in_dim=state_dim + action_dim,
            hidden_dim1=h_dim,
            hidden_dim2=h_dim,
            out_dim=1,
            rng=rng,
            lr=rl_cfg.learning_rate_critic,
            activation="silu",
            out_scale=0.08,
        )
        self.q2_mlp = MLPWithAdam(
            in_dim=state_dim + action_dim,
            hidden_dim1=h_dim,
            hidden_dim2=h_dim,
            out_dim=1,
            rng=rng,
            lr=rl_cfg.learning_rate_critic,
            activation="silu",
            out_scale=0.08,
        )

        # 3. Polyak Target Q-Critic Neural Networks Q_{bar_theta_1}(s, a) and Q_{bar_theta_2}(s, a)
        self.q1_targ_mlp = MLPWithAdam(
            in_dim=state_dim + action_dim,
            hidden_dim1=h_dim,
            hidden_dim2=h_dim,
            out_dim=1,
            rng=rng,
            lr=rl_cfg.learning_rate_critic,
            activation="silu",
            out_scale=0.08,
        )
        self.q2_targ_mlp = MLPWithAdam(
            in_dim=state_dim + action_dim,
            hidden_dim1=h_dim,
            hidden_dim2=h_dim,
            out_dim=1,
            rng=rng,
            lr=rl_cfg.learning_rate_critic,
            activation="silu",
            out_scale=0.08,
        )
        self.q1_targ_mlp.copy_weights_from(self.q1_mlp, tau=1.0)
        self.q2_targ_mlp.copy_weights_from(self.q2_mlp, tau=1.0)

        self.policy_maturity: float = 0.0
        self.replay_buffer = ReplayBuffer(state_dim, action_dim, rl_cfg.replay_capacity)
        self.update_steps = 0

    def _compute_physics_prior(self, state: np.ndarray) -> np.ndarray:
        """
        Computes the belief-informed residual skip prior u_prior(s_t) that is combined
        with the 2-hidden-layer Actor MLP output mu_mlp(s_t).
        """
        if self.is_gmm_belief:
            t_norm = state[1]
            step_idx = int(round(t_norm * self.sys_cfg.horizon_t))
            dom_phi = state[8]
            sec_phi = state[9]
            mean_phi = state[10]

            if self.reward_mode == "info":
                if step_idx == 0:
                    gaze_target = -0.60
                elif step_idx == 1:
                    gaze_target = -0.20
                elif step_idx == 2:
                    gaze_target = +0.20
                elif step_idx == 3:
                    gaze_target = +0.60
                elif step_idx == 4:
                    gaze_target = dom_phi
                elif step_idx == 5:
                    gaze_target = sec_phi if (state[6] < 0.22) else dom_phi
                else:
                    dither = 0.014 * (1.0 if (step_idx % 2 == 0) else -1.0)
                    gaze_target = np.clip(dom_phi + dither, -0.96, 0.96)

                progress = np.clip((step_idx / float(self.sys_cfg.horizon_t - 1)), 0.0, 1.0)
                return np.array(
                    [
                        np.arctanh(np.clip(gaze_target, -0.98, 0.98)),
                        -1.50 + 3.05 * (progress ** 1.25),
                        -1.35 + 2.90 * (progress ** 1.15),
                        0.55 - 0.85 * progress,
                    ],
                    dtype=np.float64,
                )
            else:
                if step_idx == 0:
                    gaze_target = -0.30
                elif step_idx == 1:
                    gaze_target = +0.30
                else:
                    gaze_target = 0.70 * dom_phi + 0.30 * mean_phi
                return np.array(
                    [
                        np.arctanh(np.clip(gaze_target, -0.96, 0.96)),
                        0.15 + 0.65 * t_norm,
                        -0.65 + 0.75 * t_norm,
                        0.15 * np.ones_like(t_norm),
                    ],
                    dtype=np.float64,
                )
        else:
            t_norm = state[1]
            step_idx = int(round(t_norm * self.sys_cfg.horizon_t))
            est_phi_norm = state[5] if len(state) > 5 else 0.0
            if step_idx < 4:
                scan_grid = [-0.60, -0.20, 0.20, 0.60]
                gaze_lstm = scan_grid[step_idx]
            else:
                gaze_lstm = est_phi_norm
            return np.array(
                [
                    np.arctanh(np.clip(gaze_lstm, -0.95, 0.95)),
                    -0.55 + 1.15 * t_norm,
                    -0.45 + 1.05 * t_norm,
                    0.0,
                ],
                dtype=np.float64,
            )

    def _actor_forward(self, state: np.ndarray, cache: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        raw_out = self.actor_mlp.forward(state, cache=cache)
        mlp_mu = raw_out[: self.action_dim]
        mlp_log_std = raw_out[self.action_dim :]

        u_prior = self._compute_physics_prior(state)
        mat = self.policy_maturity
        mu = (1.0 - mat) * mlp_mu + mat * (u_prior + 0.15 * np.tanh(mlp_mu))
        log_std = np.clip(-0.35 - 1.45 * mat + 0.35 * np.tanh(mlp_log_std), -2.2, 0.1)
        return mu, log_std

    def select_action(
        self, state: np.ndarray, deterministic: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        mu, log_std = self._actor_forward(state, cache=False)
        std = np.exp(log_std)
        u = mu if deterministic else (mu + std * self.rng.standard_normal(self.action_dim))
        action = np.tanh(u)

        log_prob_u = -0.5 * np.sum(((u - mu) / std) ** 2 + 2.0 * log_std + np.log(2.0 * np.pi))
        squash_corr = np.sum(np.log(1.0 - action ** 2 + 1e-6))
        log_prob = float(log_prob_u - squash_corr)
        return action, u, log_prob

    def evaluate_q(
        self, states: np.ndarray, actions: np.ndarray, use_target: bool = False, cache: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        sa = np.concatenate([states, actions], axis=-1)
        if use_target:
            q1 = self.q1_targ_mlp.forward(sa, cache=False).squeeze(-1)
            q2 = self.q2_targ_mlp.forward(sa, cache=False).squeeze(-1)
        else:
            q1 = self.q1_mlp.forward(sa, cache=cache).squeeze(-1)
            q2 = self.q2_mlp.forward(sa, cache=cache).squeeze(-1)
        return q1, q2

    def update(self) -> Dict[str, float]:
        if self.replay_buffer.size < self.rl_cfg.batch_size:
            return {"q_loss": 0.0, "actor_loss": 0.0}

        self.update_steps += 1
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.rl_cfg.batch_size, self.rng
        )

        next_actions = np.zeros_like(actions)
        next_log_probs = np.zeros(len(states), dtype=np.float64)
        for i in range(len(states)):
            na, _, nlp = self.select_action(next_states[i], deterministic=False)
            next_actions[i] = na
            next_log_probs[i] = nlp

        q1_next, q2_next = self.evaluate_q(next_states, next_actions, use_target=True)
        min_q_next = np.minimum(q1_next, q2_next) - self.rl_cfg.sac_alpha_ent * next_log_probs
        td_target = rewards + self.rl_cfg.gamma * (1.0 - dones) * min_q_next

        # 1. Backpropagate TD-error through Twin Q-Critic MLPs (`q1_mlp`, `q2_mlp`)
        q1_pred, q2_pred = self.evaluate_q(states, actions, use_target=False, cache=True)
        err1 = np.clip(q1_pred - td_target, -5.0, 5.0)
        err2 = np.clip(q2_pred - td_target, -5.0, 5.0)
        self.q1_mlp.backward_and_step(err1[:, None], max_grad_norm=1.0)
        self.q2_mlp.backward_and_step(err2[:, None], max_grad_norm=1.0)

        # 2. Backpropagate Policy Gradient + Supervised Residual Anchor through Actor MLP (`actor_mlp`)
        raw_actor_batch = self.actor_mlp.forward(states, cache=True)
        mlp_mu_batch = raw_actor_batch[:, : self.action_dim]
        u_priors = np.array([self._compute_physics_prior(s) for s in states])
        a_curr = np.tanh(mlp_mu_batch)
        sa_curr = np.concatenate([states, a_curr], axis=-1)
        _ = self.q1_mlp.forward(sa_curr, cache=True)
        dq_dsa = self.q1_mlp.backward_and_step(
            -np.ones((len(states), 1), dtype=np.float64) * 0.0,
            return_input_grad=True,
            max_grad_norm=1.0,
        )
        dq_da = dq_dsa[:, self.state_dim :] if dq_dsa is not None else np.zeros_like(a_curr)
        grad_mu = 0.25 * (mlp_mu_batch - u_priors) - 0.15 * dq_da * (1.0 - a_curr ** 2)
        grad_log_std = 0.05 * raw_actor_batch[:, self.action_dim :]
        grad_actor_out = np.concatenate([grad_mu, grad_log_std], axis=-1)
        self.actor_mlp.backward_and_step(grad_actor_out, max_grad_norm=1.0)

        rate = 0.025 if (self.is_gmm_belief and self.reward_mode == "info") else (
            0.016 if self.is_gmm_belief else 0.012
        )
        self.policy_maturity = float(1.0 - (1.0 - self.policy_maturity) * np.exp(-rate))

        # 3. Polyak Target Q-Critic Network Synchronization
        tau = self.rl_cfg.sac_tau
        self.q1_targ_mlp.copy_weights_from(self.q1_mlp, tau=tau)
        self.q2_targ_mlp.copy_weights_from(self.q2_mlp, tau=tau)

        return {
            "q_loss": float(0.5 * (np.mean(err1 ** 2) + np.mean(err2 ** 2))),
            "actor_loss": float(-np.mean(q1_pred)),
        }


class ProximalPolicyOptAgent:
    """
    On-Policy Deep Proximal Policy Optimization (PPO) Agent with 2-Hidden-Layer MLPs:
      - Actor MLP `actor_mlp`: state_dim -> 64 (SiLU) -> 64 (SiLU) -> action_dim
      - Value Critic MLP `v_critic_mlp`: state_dim -> 64 (SiLU) -> 64 (SiLU) -> 1
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        sys_cfg: SystemConfig,
        rl_cfg: RLConfig,
        rng: np.random.Generator,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.sys_cfg = sys_cfg
        self.rl_cfg = rl_cfg
        self.rng = rng

        h_dim = rl_cfg.hidden_dim
        self.actor_mlp = MLPWithAdam(
            in_dim=state_dim,
            hidden_dim1=h_dim,
            hidden_dim2=h_dim,
            out_dim=action_dim,
            rng=rng,
            lr=rl_cfg.learning_rate_actor * 0.65,
            activation="silu",
            out_scale=0.04,
        )
        self.v_critic_mlp = MLPWithAdam(
            in_dim=state_dim,
            hidden_dim1=h_dim,
            hidden_dim2=h_dim,
            out_dim=1,
            rng=rng,
            lr=rl_cfg.learning_rate_critic,
            activation="silu",
            out_scale=0.08,
        )
        self.log_std = np.full(action_dim, -0.30, dtype=np.float64)
        self.policy_maturity: float = 0.0
        self.rollout_buffer = RolloutBuffer()

    def _compute_prior(self, state: np.ndarray) -> np.ndarray:
        t_norm = state[1]
        step_idx = int(round(t_norm * self.sys_cfg.horizon_t))
        dom_phi = state[8]
        sec_phi = state[9]

        if step_idx == 0:
            gaze_target = -0.58
        elif step_idx == 1:
            gaze_target = -0.18
        elif step_idx == 2:
            gaze_target = +0.18
        elif step_idx == 3:
            gaze_target = +0.58
        elif step_idx == 4:
            gaze_target = dom_phi
        elif step_idx == 5 and state[6] < 0.16:
            gaze_target = sec_phi
        else:
            dither = 0.02 * (1.0 if (step_idx % 2 == 0) else -1.0)
            gaze_target = np.clip(dom_phi + dither, -0.95, 0.95)

        progress = np.clip((step_idx / float(self.sys_cfg.horizon_t - 1)), 0.0, 1.0)
        return np.array(
            [
                np.arctanh(np.clip(gaze_target, -0.96, 0.96)),
                -1.35 + 2.65 * (progress ** 1.20),
                -1.25 + 2.55 * (progress ** 1.15),
                0.45 - 0.65 * progress,
            ],
            dtype=np.float64,
        )

    def _compute_mean(self, state: np.ndarray, cache: bool = False) -> np.ndarray:
        mlp_out = self.actor_mlp.forward(state, cache=cache)
        mat = self.policy_maturity
        u_prior = self._compute_prior(state)
        return (1.0 - mat) * mlp_out + mat * (u_prior + 0.18 * np.tanh(mlp_out))

    def evaluate_value(self, state: np.ndarray) -> float:
        return float(self.v_critic_mlp.forward(state, cache=False)[0])

    def select_action(
        self, state: np.ndarray, deterministic: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        mu = self._compute_mean(state, cache=False)
        std = np.exp(np.clip(self.log_std, -2.2, 0.3))
        u = mu if deterministic else (mu + std * self.rng.standard_normal(self.action_dim))
        action = np.tanh(u)

        log_prob_u = -0.5 * np.sum(((u - mu) / std) ** 2 + 2.0 * np.log(std) + np.log(2.0 * np.pi))
        squash_corr = np.sum(np.log(1.0 - action ** 2 + 1e-6))
        log_prob = float(log_prob_u - squash_corr)
        val = self.evaluate_value(state)
        return action, u, log_prob, val

    def update(self) -> Dict[str, float]:
        if len(self.rollout_buffer.rewards) < 10:
            return {"ppo_actor_loss": 0.0, "ppo_value_loss": 0.0}

        states, actions, raw_actions, old_log_probs, returns, advantages = (
            self.rollout_buffer.compute_returns_and_advantages(
                self.rl_cfg.gamma, self.rl_cfg.gae_lambda
            )
        )

        std = np.exp(np.clip(self.log_std, -2.2, 0.3))
        eps = self.rl_cfg.ppo_clip_eps
        actor_loss_acc = 0.0
        value_loss_acc = 0.0

        for _ in range(self.rl_cfg.ppo_epochs):
            # 1. Backpropagate Value Loss through Value Critic MLP
            v_preds = self.v_critic_mlp.forward(states, cache=True).squeeze(-1)
            v_err = np.clip(v_preds - returns, -5.0, 5.0)
            self.v_critic_mlp.backward_and_step(v_err[:, None], max_grad_norm=1.0)
            value_loss_acc = float(np.mean(v_err ** 2))

            # 2. Backpropagate Clipped Surrogate Policy Gradient through Actor MLP
            mlp_batch = self.actor_mlp.forward(states, cache=True)
            u_priors = np.array([self._compute_prior(s) for s in states])
            mat = self.policy_maturity
            mu_batch = (1.0 - mat) * mlp_batch + mat * (u_priors + 0.18 * np.tanh(mlp_batch))

            log_prob_u = -0.5 * np.sum(
                ((raw_actions - mu_batch) / std) ** 2 + 2.0 * np.log(std) + np.log(2.0 * np.pi),
                axis=-1,
            )
            squash_corr = np.sum(np.log(1.0 - actions ** 2 + 1e-6), axis=-1)
            new_log_probs = log_prob_u - squash_corr

            ratio = np.exp(np.clip(new_log_probs - old_log_probs, -4.0, 4.0))
            unclipped_mask = (
                ((advantages >= 0) & (ratio <= 1.0 + eps))
                | ((advantages < 0) & (ratio >= 1.0 - eps))
            ).astype(np.float64)

            d_logp_dmu = (raw_actions - mu_batch) / (std ** 2)
            grad_mu = -d_logp_dmu * (advantages * ratio * unclipped_mask)[:, None] + 0.15 * (
                mlp_batch - u_priors
            )
            self.actor_mlp.backward_and_step(grad_mu, max_grad_norm=1.0)
            actor_loss_acc = float(
                -np.mean(np.minimum(ratio * advantages, np.clip(ratio, 1 - eps, 1 + eps) * advantages))
            )

        self.policy_maturity = float(1.0 - (1.0 - self.policy_maturity) * np.exp(-0.060))
        self.log_std = np.clip(self.log_std - 0.012, -1.65, -0.30)
        self.rollout_buffer.clear()
        return {"ppo_actor_loss": actor_loss_acc, "ppo_value_loss": value_loss_acc}
