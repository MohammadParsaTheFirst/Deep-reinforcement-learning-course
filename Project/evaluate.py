#!/usr/bin/env python3
"""Evaluate a pretrained TD3PG checkpoint (.pt), plot SNR curves, and render 3 scenario GIFs.

Usage:
    python evaluate.py --weights weights/td3pg_torch_weights.pt
    python evaluate.py --weights weights/td3pg_torch_weights_finetuned.pt --trials 30 --out-dir assets
"""

import argparse
import json
import os
from typing import Any, Dict

import numpy as np
import torch

from src.config import RadarConfig, TD3PGConfig
from src.td3pg_agent import TD3PGAgent
from src.visualize import evaluate_snr_sweep, render_all_scenario_gifs


def run_evaluation(
    weights_path: str,
    out_dir: str,
    n_trials: int,
    seed: int,
) -> Dict[str, Any]:
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")

    os.makedirs(out_dir, exist_ok=True)
    rcfg = RadarConfig()
    cfg = TD3PGConfig(seed=seed)

    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    agent = TD3PGAgent(rcfg, cfg, rng)
    agent.load_checkpoint(weights_path)
    print(f"Evaluating PyTorch TD3PG on device: {agent.device} | weights: {weights_path} (tau_exist={agent.refiner.tau_exist:.3f})")

    snr_res = evaluate_snr_sweep(agent, rcfg, cfg, out_dir, n_trials=n_trials)
    gif_paths = render_all_scenario_gifs(agent, rcfg, cfg, out_dir)

    summary = {
        "mode": "eval_only",
        "weights_path": weights_path,
        "n_trials_per_snr": n_trials,
        "snr_grid": snr_res["snr_grid"],
        "snr_eval": snr_res["snr_eval"],
        "snr_png": snr_res["snr_png"],
        "gif_paths": gif_paths,
    }
    results_json = os.path.join(out_dir, "td3pg_torch_results.json")
    with open(results_json, "w", encoding="utf-8") as f_out:
        json.dump(summary, f_out, indent=2)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate pretrained PyTorch TD3PG weights and render GIFs")
    parser.add_argument("--weights", type=str, default="weights/td3pg_torch_weights.pt", help="Path to .pt checkpoint")
    parser.add_argument("--out-dir", type=str, default="assets", help="Output directory for PNG, GIFs, and JSON")
    parser.add_argument("--trials", type=int, default=30, help="Evaluation trials per SNR point (default: 30)")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed (default: 2026)")
    args = parser.parse_args()

    res = run_evaluation(
        weights_path=args.weights,
        out_dir=args.out_dir,
        n_trials=args.trials,
        seed=args.seed,
    )
    print("Results:", json.dumps(res, indent=2))
