"""Plotting, SNR evaluation against stationary baseline, and multi-scenario GIF rendering."""

import os
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from .config import RadarConfig, TD3PGConfig
from .radar_env import UAVRadarBezierEnv
from .td3pg_agent import TD3PGAgent


def _smooth(x: List[float], w: int = 20) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) < w:
        return arr
    return np.convolve(arr, np.ones(w) / w, mode="valid")


def plot_training_curves(hist: Dict[str, List[float]], n_episodes: int, out_dir: str) -> str:
    """Save 2x2 training loss, return, and RMSE convergence curves."""
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    ep_x = np.arange(1, n_episodes + 1)
    w_sm = min(20, max(1, n_episodes // 2))

    axes[0, 0].plot(ep_x, hist["q1_loss"], color="#0F3E7D", alpha=0.20)
    axes[0, 0].plot(ep_x[w_sm - 1 :], _smooth(hist["q1_loss"], w_sm), color="#0F3E7D", lw=2.2, label="Critic $Q_{\\psi_1}$ Huber Loss")
    axes[0, 0].plot(ep_x[w_sm - 1 :], _smooth(hist["q2_loss"], w_sm), color="#2B8CBE", lw=1.8, ls="--", label="Critic $Q_{\\psi_2}$ Huber Loss")
    axes[0, 0].set_title("(a) Twin Critic Bellman Losses ($Q_{\\psi_1}, Q_{\\psi_2}$)")
    axes[0, 0].set_xlabel("Training Episode")
    axes[0, 0].set_ylabel("TD Huber Loss")
    axes[0, 0].legend(loc="upper right")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(ep_x, hist["actor_loss"], color="#B94B19", alpha=0.20)
    axes[0, 1].plot(ep_x[w_sm - 1 :], _smooth(hist["actor_loss"], w_sm), color="#B94B19", lw=2.2, label="Chained Actor Loss $\\mathcal{L}_{\\mathrm{actor}}(\\theta,\\phi) = -Q_{\\psi_1}$")
    axes[0, 1].set_title("(b) Sequential Chained Actor Loss (MoveNet $\\pi_\\theta$ + BeamNet $\\pi_\\phi$)")
    axes[0, 1].set_xlabel("Training Episode")
    axes[0, 1].set_ylabel("Actor Surrogate Loss")
    axes[0, 1].legend(loc="upper right")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(ep_x, hist["ep_reward"], color="#1B7837", alpha=0.20)
    axes[1, 0].plot(ep_x[w_sm - 1 :], _smooth(hist["ep_reward"], w_sm), color="#1B7837", lw=2.2, label="Cumulative Two-Term Episode Reward")
    axes[1, 0].set_title("(c) Episode Return Convergence (Two-Term Tracking - Energy)")
    axes[1, 0].set_xlabel("Training Episode")
    axes[1, 0].set_ylabel("Cumulative Reward")
    axes[1, 0].legend(loc="lower right")
    axes[1, 0].grid(True, alpha=0.3)

    ax_d2 = axes[1, 1].twinx()
    l1 = axes[1, 1].plot(ep_x[w_sm - 1 :], _smooth(hist["all_pos_rmse"], w_sm), color="#7570B3", lw=2.2, label="All-Targets 3D Pos RMSE (m)")
    l2 = ax_d2.plot(ep_x[w_sm - 1 :], _smooth(hist["vel_rmse"], w_sm), color="#D95F02", lw=2.0, ls="-.", label="In-Scope 3D Vel RMSE (m/s)")
    axes[1, 1].set_title("(d) Post-KF Localization & Velocity RMSE Across Training")
    axes[1, 1].set_xlabel("Training Episode")
    axes[1, 1].set_ylabel("Position RMSE (m)", color="#7570B3")
    ax_d2.set_ylabel("Velocity RMSE (m/s)", color="#D95F02")
    lines = l1 + l2
    axes[1, 1].legend(lines, [l.get_label() for l in lines], loc="upper right")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    loss_png = os.path.join(out_dir, "td3pg_torch_training_loss_curves.png")
    plt.savefig(loss_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return loss_png


def evaluate_snr_sweep(
    agent: TD3PGAgent,
    rcfg: RadarConfig,
    cfg: TD3PGConfig,
    out_dir: str,
    n_trials: int = 30,
) -> Dict[str, Any]:
    """Evaluate trained TD3PG vs. stationary wide-beam baseline across [-5, +20] dB SNR."""
    os.makedirs(out_dir, exist_ok=True)
    snr_grid = [-5.0, 0.0, 5.0, 10.0, 15.0, 20.0]
    snr_eval = {
        "td3pg_all_pos_rmse": [],
        "td3pg_pos_rmse": [],
        "td3pg_vel_rmse": [],
        "td3pg_reward": [],
        "td3pg_count_mae": [],
        "stat_all_pos_rmse": [],
        "stat_pos_rmse": [],
        "stat_vel_rmse": [],
        "stat_reward": [],
        "stat_count_mae": [],
    }

    for s_db in snr_grid:
        ap_t, p_t, v_t, r_t, c_t = [], [], [], [], []
        ap_s, p_s, v_s, r_s, c_s = [], [], [], [], []
        for tr in range(n_trials):
            env_e = UAVRadarBezierEnv(rcfg, cfg, np.random.default_rng(cfg.seed + 1000 + tr))
            st = env_e.reset(snr_db=s_db)
            ep_r = 0.0
            inf = {}
            for _ in range(cfg.horizon_t):
                _, v_uav, w_vec = agent.select_action(st, expl_noise=0.0)
                st, r, _, inf = env_e.step(v_uav, w_vec, refiner=agent.refiner)
                ep_r += r
            ap_t.append(inf["all_pos_rmse"])
            p_t.append(inf["pos_rmse"])
            v_t.append(inf["vel_rmse"])
            r_t.append(ep_r)
            c_t.append(inf["count_mae"])

            env_b = UAVRadarBezierEnv(rcfg, cfg, np.random.default_rng(cfg.seed + 1000 + tr))
            _ = env_b.reset(snr_db=s_db)
            ep_rb = 0.0
            inf_b = {}
            w_uniform = np.zeros(agent.w_dim, dtype=np.float64)
            w_uniform[cfg.n_max_objects] = 2.0
            for _ in range(cfg.horizon_t):
                _, r_b, _, inf_b = env_b.step(np.zeros(3), w_uniform)
                ep_rb += r_b
            ap_s.append(inf_b["all_pos_rmse"])
            p_s.append(inf_b["pos_rmse"])
            v_s.append(inf_b["vel_rmse"])
            r_s.append(ep_rb)
            c_s.append(inf_b["count_mae"])

        snr_eval["td3pg_all_pos_rmse"].append(float(np.mean(ap_t)))
        snr_eval["td3pg_pos_rmse"].append(float(np.mean(p_t)))
        snr_eval["td3pg_vel_rmse"].append(float(np.mean(v_t)))
        snr_eval["td3pg_reward"].append(float(np.mean(r_t)))
        snr_eval["td3pg_count_mae"].append(float(np.mean(c_t)))
        snr_eval["stat_all_pos_rmse"].append(float(np.mean(ap_s)))
        snr_eval["stat_pos_rmse"].append(float(np.mean(p_s)))
        snr_eval["stat_vel_rmse"].append(float(np.mean(v_s)))
        snr_eval["stat_reward"].append(float(np.mean(r_s)))
        snr_eval["stat_count_mae"].append(float(np.mean(c_s)))

    fig_snr, ax_s = plt.subplots(1, 3, figsize=(16.0, 4.4))
    ax_s[0].plot(snr_grid, snr_eval["td3pg_all_pos_rmse"], marker="o", color="#0F3E7D", lw=2.2, label="TD3PG All-Targets Pos RMSE (m)")
    ax_s[0].plot(snr_grid, snr_eval["td3pg_pos_rmse"], marker="s", color="#2B8CBE", lw=2.0, ls="-.", label="TD3PG In-Scope Pos RMSE (m)")
    ax_s[0].plot(snr_grid, snr_eval["stat_all_pos_rmse"], marker="^", color="#7570B3", lw=1.8, ls=":", label="Stationary Baseline All-Targets Pos RMSE (m)")
    ax_s[0].set_title("(a) Post-Training Localization Accuracy vs. SNR")
    ax_s[0].set_xlabel("Reference Transmit SNR (dB)")
    ax_s[0].set_ylabel("3D Position RMSE (m)")
    ax_s[0].legend()
    ax_s[0].grid(True, alpha=0.3)

    ax_s[1].plot(snr_grid, snr_eval["td3pg_reward"], marker="o", color="#1B7837", lw=2.2, label="Trained TD3PG Return")
    ax_s[1].plot(snr_grid, snr_eval["stat_reward"], marker="^", color="#666666", lw=1.8, ls="--", label="Stationary Wide-Beam Return")
    ax_s[1].set_title("(b) Post-Training Episode Return vs. SNR")
    ax_s[1].set_xlabel("Reference Transmit SNR (dB)")
    ax_s[1].set_ylabel("Cumulative Two-Term Reward")
    ax_s[1].legend()
    ax_s[1].grid(True, alpha=0.3)

    ax_s[2].plot(snr_grid, snr_eval["td3pg_count_mae"], marker="o", color="#B94B19", lw=2.2, label="TD3PG Object Count MAE")
    ax_s[2].plot(snr_grid, snr_eval["stat_count_mae"], marker="^", color="#666666", lw=1.8, ls="--", label="Stationary Count MAE")
    ax_s[2].set_title("(c) In-Scope Object Count Estimation MAE")
    ax_s[2].set_xlabel("Reference Transmit SNR (dB)")
    ax_s[2].set_ylabel("Count MAE ($|\\hat{N}_t - N_{\\mathrm{in}}|$)")
    ax_s[2].legend()
    ax_s[2].grid(True, alpha=0.3)

    plt.tight_layout()
    snr_png = os.path.join(out_dir, "td3pg_torch_snr_evaluation.png")
    plt.savefig(snr_png, dpi=220, bbox_inches="tight")
    plt.close(fig_snr)

    return {"snr_grid": snr_grid, "snr_eval": snr_eval, "snr_png": snr_png}


def render_scenario_gif(
    agent: TD3PGAgent,
    rcfg: RadarConfig,
    cfg: TD3PGConfig,
    scen_name: str,
    fixed_n: int,
    seed_offset: int,
    out_dir: str,
    filename: str,
    label_title: str,
    snr_db: float = 15.0,
) -> str:
    """Render 3D trajectory + top-down multi-lobe beam conditioning GIF for a given scenario."""
    os.makedirs(out_dir, exist_ok=True)
    eval_rng = np.random.default_rng(cfg.seed + seed_offset)
    eval_env = UAVRadarBezierEnv(rcfg, cfg, eval_rng)
    st = eval_env.reset(snr_db=snr_db, fixed_n=fixed_n, scenario=scen_name)

    frames = []
    for t in range(cfg.horizon_t):
        _, v_uav, w_vec = agent.select_action(st, expl_noise=0.0)
        st, _, _, inf = eval_env.step(v_uav, w_vec, refiner=agent.refiner)
        frames.append(
            {
                "slot": t + 1,
                "uav_pos": inf["uav_pos"].copy(),
                "pos_true": eval_env.pos_traj[eval_env.step_idx].copy(),
                "tracks": [trk.x[:3].copy() for trk in eval_env.track_slots if trk is not None],
                "lobe_az": inf["lobe_az"],
                "lobe_rho": inf["lobe_rho"],
                "kappa": inf["kappa"],
                "all_pos_rmse": inf["all_pos_rmse"],
                "n_in_scope": inf["n_in_scope"],
                "n_tracks": int(round(inf["est_count"])),
            }
        )

    obj_cols = ["#1B7837", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02", "#A6761D", "#1F78B4", "#6A3D9A", "#B15928"]
    fig_g = plt.figure(figsize=(12.2, 5.6), dpi=100)
    ax3 = fig_g.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig_g.add_subplot(1, 2, 2)
    uav_path = np.array([f["uav_pos"] for f in frames])
    th_c = np.linspace(0, 2 * np.pi, 80)

    def _upd(idx: int):
        ax3.cla()
        ax2.cla()
        f = frames[idx]
        up = f["uav_pos"]

        u_s = np.linspace(0, 2 * np.pi, 20)
        v_s = np.linspace(0, np.pi, 12)
        xs = up[0] + rcfg.r_sense * np.outer(np.cos(u_s), np.sin(v_s))
        ys = up[1] + rcfg.r_sense * np.outer(np.sin(u_s), np.sin(v_s))
        zs = up[2] + rcfg.r_sense * np.outer(np.ones_like(u_s), np.cos(v_s))
        ax3.plot_wireframe(xs, ys, zs, color="#00838F", alpha=0.14, lw=0.5)

        ax3.plot(uav_path[: idx + 1, 0], uav_path[: idx + 1, 1], uav_path[: idx + 1, 2], color="black", lw=2.5, marker="s", ms=4, label="UAV Path")
        for i in range(eval_env.n_objects):
            pt = eval_env.pos_traj[: idx + 2, i]
            ax3.plot(pt[:, 0], pt[:, 1], pt[:, 2], color=obj_cols[i], lw=1.8)
            p_now = f["pos_true"][i]
            in_sc = np.linalg.norm(p_now - up) <= rcfg.r_sense
            ax3.scatter([p_now[0]], [p_now[1]], [p_now[2]], color=obj_cols[i], marker="o" if in_sc else "x", s=55, label=f"Obj {i+1} (Deg-{eval_env.orders[i]})")

        for trk_p in f["tracks"]:
            ax3.scatter([trk_p[0]], [trk_p[1]], [trk_p[2]], color="red", marker="^", s=55)

        ax3.set_xlim(-32, 35)
        ax3.set_ylim(-32, 32)
        ax3.set_zlim(-18, 18)
        ax3.set_title(
            f"{label_title} | t={f['slot']}/{cfg.horizon_t}\n"
            f"Est/True In-Scope: {f['n_tracks']}/{f['n_in_scope']} (Total {eval_env.n_objects}) | PosRMSE: {f['all_pos_rmse']:.2f}m",
            fontsize=8.6,
        )
        ax3.legend(loc="upper left", fontsize=6.0, ncol=2)

        cx = up[0] + rcfg.r_sense * np.cos(th_c)
        cy = up[1] + rcfg.r_sense * np.sin(th_c)
        ax2.fill(cx, cy, color="#E0F7FA", alpha=0.45)
        ax2.plot(cx, cy, color="#00838F", ls="--", lw=1.5)

        for az_l, rho_l in zip(f["lobe_az"], f["lobe_rho"]):
            if rho_l < 0.04:
                continue
            bw = np.deg2rad(16.0 * (1.1 - 0.7 * f["kappa"]))
            ang_f = np.linspace(az_l - bw, az_l + bw, 15)
            r_ray = rcfg.r_sense * min(0.95, 0.35 + 0.8 * rho_l)
            px = np.concatenate([[up[0]], up[0] + r_ray * np.cos(ang_f), [up[0]]])
            py = np.concatenate([[up[1]], up[1] + r_ray * np.sin(ang_f), [up[1]]])
            ax2.fill(px, py, color="#FF7043", alpha=0.22)

        ax2.plot(uav_path[: idx + 1, 0], uav_path[: idx + 1, 1], color="black", lw=2.3, marker="s", ms=4)
        for i in range(eval_env.n_objects):
            pt = eval_env.pos_traj[: idx + 2, i]
            ax2.plot(pt[:, 0], pt[:, 1], color=obj_cols[i], lw=1.8)
            p_now = f["pos_true"][i]
            in_sc = np.linalg.norm(p_now - up) <= rcfg.r_sense
            ax2.scatter([p_now[0]], [p_now[1]], color=obj_cols[i], marker="o" if in_sc else "x", s=60)
        for trk_p in f["tracks"]:
            ax2.scatter([trk_p[0]], [trk_p[1]], color="red", marker="^", s=55)

        ax2.set_xlim(-34, 36)
        ax2.set_ylim(-34, 34)
        ax2.set_aspect("equal", adjustable="box")
        ax2.set_title("Top-Down Scope & Multi-Lobe Beam Conditioning")
        ax2.set_xlabel("X (m)")
        ax2.set_ylabel("Y (m)")
        ax2.grid(True, alpha=0.3)

    anim = FuncAnimation(fig_g, _upd, frames=len(frames), interval=450)
    g_out = os.path.join(out_dir, filename)
    anim.save(g_out, writer=PillowWriter(fps=2))
    plt.close(fig_g)
    return g_out


def render_all_scenario_gifs(agent: TD3PGAgent, rcfg: RadarConfig, cfg: TD3PGConfig, out_dir: str) -> List[str]:
    """Render the three benchmark scenario GIFs."""
    gif_asym = render_scenario_gif(
        agent, rcfg, cfg, "asymmetric_clusters", 8, 701, out_dir,
        "td3pg_torch_gif_asymmetric_cluster.gif", "Asymmetric Cluster Tracking",
    )
    gif_cross = render_scenario_gif(
        agent, rcfg, cfg, "cross_ingress_egress", 8, 702, out_dir,
        "td3pg_torch_gif_ingress_egress.gif", "Cross-Direction Ingress & Egress",
    )
    gif_dense = render_scenario_gif(
        agent, rcfg, cfg, "dense_swarm", 10, 703, out_dir,
        "td3pg_torch_gif_dense_10obj.gif", "10-Object Dense Mixed-Bezier Swarm",
    )
    return [gif_asym, gif_cross, gif_dense]
