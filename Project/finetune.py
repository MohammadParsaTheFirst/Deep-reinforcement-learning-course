#!/usr/bin/env python3
"""Resume and fine-tune a pretrained TD3PG checkpoint (.pt).

Usage:
    python finetune.py --weights weights/td3pg_torch_weights.pt --episodes 600
    python finetune.py --weights weights/td3pg_torch_weights.pt --episodes 300 --hard-mix 0.10
"""

import argparse
import json
import os
import time
from typing import Any, Dict

import numpy as np
import torch

from src.config import RadarConfig, TD3PGConfig
from src.radar_env import UAVRadarBezierEnv
from src.td3pg_agent import TD3PGAgent
from src.visualize import evaluate_snr_sweep, plot_training_curves, render_all_scenario_gifs


def run_finetune(
    weights_path: str,
    episodes: int,
    out_dir: str,
    weights_dir: str,
    hard_mix: float,
    seed: int,
) -> Dict[str, Any]:
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(weights_dir, exist_ok=True)

    rcfg = RadarConfig()
    cfg = TD3PGConfig(
        n_train_episodes=episodes,
        warmup_episodes=0,
        expl_noise_start=0.08,
        expl_noise_end=0.02,
        lr_movenet=1.0e-4,
        lr_beamnet=1.0e-4,
        lr_critic=2.0e-4,
        hard_mix_ratio=hard_mix,
        seed=seed,
    )

    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    env = UAVRadarBezierEnv(rcfg, cfg, rng)
    agent = TD3PGAgent(rcfg, cfg, rng)
    agent.load_checkpoint(weights_path)
    print(f"Fine-tuning PyTorch TD3PG on device: {agent.device} | loaded: {weights_path} (tau_exist={agent.refiner.tau_exist:.3f})")

    hist = {
        "ep_reward": [],
        "q1_loss": [],
        "q2_loss": [],
        "actor_loss": [],
        "pos_rmse": [],
        "vel_rmse": [],
        "all_pos_rmse": [],
        "count_mae": [],
    }

    t_start = time.time()
    for ep in range(cfg.n_train_episodes):
        prog = min(1.0, ep / max(cfg.n_train_episodes * 0.85, 1.0))
        expl_noise = cfg.expl_noise_start + prog * (cfg.expl_noise_end - cfg.expl_noise_start)
        s = env.reset()

        ep_rew = 0.0
        q1_l, q2_l, a_l = [], [], []
        ep_transitions = []
        ep_ref_data = []
        last_info: Dict[str, Any] = {}

        for _ in range(cfg.horizon_t):
            v_norm, v_uav, w_vec = agent.select_action(s, expl_noise=expl_noise)
            ns, r, done, info = env.step(v_uav, w_vec, refiner=agent.refiner)
            agent.buffer.add(s, v_norm, w_vec, r, ns, done)
            ep_transitions.append((s, v_norm, w_vec, r, ns, done))
            rd = info["ref_data"]
            ep_ref_data.append(rd)
            agent.refiner.train_batch(rd["feat"], rd["mask"], rd["targ_exist"], rd["targ_dp"], rd["targ_dv"])
            ep_rew += r
            last_info = info
            s = ns

            losses = agent.train_step()
            if losses["q1_loss"] > 0:
                q1_l.append(losses["q1_loss"])
                q2_l.append(losses["q2_loss"])
            if losses["actor_loss"] != 0:
                a_l.append(losses["actor_loss"])

        if ep_rew < -5.0 or last_info["count_mae"] > 3.5:
            agent.hard_buffer.add_episode(ep_transitions)
            for rd_bad in ep_ref_data[-6:]:
                agent.refiner.train_batch(rd_bad["feat"], rd_bad["mask"], rd_bad["targ_exist"], rd_bad["targ_dp"], rd_bad["targ_dv"])

        hist["ep_reward"].append(ep_rew)
        hist["q1_loss"].append(float(np.mean(q1_l)) if q1_l else 0.0)
        hist["q2_loss"].append(float(np.mean(q2_l)) if q2_l else 0.0)
        hist["actor_loss"].append(float(np.mean(a_l)) if a_l else 0.0)
        hist["pos_rmse"].append(last_info["pos_rmse"])
        hist["vel_rmse"].append(last_info["vel_rmse"])
        hist["all_pos_rmse"].append(last_info["all_pos_rmse"])
        hist["count_mae"].append(last_info["count_mae"])

        if (ep + 1) % 50 == 0:
            print(
                f"Ep {ep+1:4d}/{cfg.n_train_episodes} | Rew: {np.mean(hist['ep_reward'][-25:]):6.2f} | "
                f"Q1 Loss: {np.mean(hist['q1_loss'][-25:]):6.3f} | "
                f"Actor Loss: {np.mean(hist['actor_loss'][-25:]):6.3f} | "
                f"AllPosRMSE: {np.mean(hist['all_pos_rmse'][-25:]):5.2f}m | "
                f"InScope PosRMSE: {np.mean(hist['pos_rmse'][-25:]):5.2f}m | "
                f"CountMAE: {np.mean(hist['count_mae'][-25:]):4.2f}"
            )

    train_time = time.time() - t_start
    print(f"Fine-tuning completed in {train_time:.1f} s.")

    ckpt_path = os.path.join(weights_dir, "td3pg_torch_weights_finetuned.pt")
    agent.save_checkpoint(ckpt_path)
    print(f"Saved fine-tuned weights to: {ckpt_path}")

    loss_png = plot_training_curves(hist, cfg.n_train_episodes, out_dir)
    snr_res = evaluate_snr_sweep(agent, rcfg, cfg, out_dir)
    gif_paths = render_all_scenario_gifs(agent, rcfg, cfg, out_dir)

    summary = {
        "mode": "finetune",
        "resumed_from": weights_path,
        "train_time_sec": round(train_time, 2),
        "episodes": cfg.n_train_episodes,
        "final_25ep_reward": round(float(np.mean(hist["ep_reward"][-25:])), 3),
        "final_25ep_all_pos_rmse": round(float(np.mean(hist["all_pos_rmse"][-25:])), 3),
        "final_25ep_in_pos_rmse": round(float(np.mean(hist["pos_rmse"][-25:])), 3),
        "final_25ep_vel_rmse": round(float(np.mean(hist["vel_rmse"][-25:])), 3),
        "final_25ep_count_mae": round(float(np.mean(hist["count_mae"][-25:])), 3),
        "snr_grid": snr_res["snr_grid"],
        "snr_eval": snr_res["snr_eval"],
        "ckpt_path": ckpt_path,
        "loss_png": loss_png,
        "snr_png": snr_res["snr_png"],
        "gif_paths": gif_paths,
    }
    results_json = os.path.join(out_dir, "td3pg_torch_results.json")
    with open(results_json, "w", encoding="utf-8") as f_out:
        json.dump(summary, f_out, indent=2)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained PyTorch TD3PG checkpoint")
    parser.add_argument("--weights", type=str, default="weights/td3pg_torch_weights.pt", help="Path to pretrained .pt checkpoint")
    parser.add_argument("--episodes", type=int, default=600, help="Number of fine-tuning episodes (default: 600)")
    parser.add_argument("--out-dir", type=str, default="assets", help="Directory for plots, GIFs, and JSON results")
    parser.add_argument("--weights-dir", type=str, default="weights", help="Directory to save fine-tuned .pt weights")
    parser.add_argument("--hard-mix", type=float, default=0.0, help="Hard-episode replay mixing ratio (default: 0.0)")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed (default: 2026)")
    args = parser.parse_args()

    res = run_finetune(
        weights_path=args.weights,
        episodes=args.episodes,
        out_dir=args.out_dir,
        weights_dir=args.weights_dir,
        hard_mix=args.hard_mix,
        seed=args.seed,
    )
    print("Results:", json.dumps(res, indent=2))
