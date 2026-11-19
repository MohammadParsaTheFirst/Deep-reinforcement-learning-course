# Biomimetic Active Echolocation Beamforming via Generative Belief-Space Deep RL

## 1. Libraries to Install
```bash
pip install numpy>=1.24.0 scipy>=1.10.0 matplotlib>=3.7.0 pillow>=10.0.0
```

## 2. Modular File Structure (8 Modules)
- `config.py`: Physical phased-array (`SystemConfig`), RL/belief (`RLConfig`), and 3D single/multi-target UPA/CF-FM (`Kinematic3DConfig`) hyperparameters.
- `neural_nets.py`: Differentiable 2-hidden-layer Neural Network engine (`MLPWithAdam` with SiLU/ReLU activations, exact backpropagation, Polyak target updates, and Adam optimizer), `VariationalBeliefEncoderMLP` (Phase 1), and `RangeDopplerBeliefNet3D` (Phase 2/3).
- `environment.py`: `PhasedArrayManifold` (Eq. 2 Gaussian-tapered ULA) and `BiomimeticEcholocationEnv` (Eq. 3-4 echo simulator + Eq. 8-9 rewards).
- `belief_models.py`: `VariationalGMMBeliefNet` (Eq. 7 explicit M-mode GMM posterior + `VariationalBeliefEncoderMLP`) and `RecurrentHistoryLSTM` (4-gate LSTM + 2-layer MLP readout).
- `rl_agents.py`: `SoftActorCriticAgent` (off-policy Deep SAC with 2-layer MLP Actor + Twin Q-Critic MLPs) and `ProximalPolicyOptAgent` (on-policy Deep PPO with Actor & Value MLPs).
- `baselines.py`: `UniformCodebookSweepBaseline`, `HierarchicalBisectionBaseline`, and `GreedyOneStepCRBBaseline`.
- `run_experiments.py`: Phase 1 execution script that trains all 4 RL variants, evaluates all 7 methods across SNR [-10, +20] dB, and exports Figures 1-4.
- `kinematic_3d_tracker.py`: Phase 2 & 3 3D moving-target & multi-object ($N=3$) position & velocity estimation (`PlanarArray3DManifold`, `MovingTarget3DEcholocationEnv`, `MultiTarget3DEcholocationEnv`, `MultiTarget3DDeepSACAgent`, `train_and_evaluate_multi_target_3d_nn()`, Figures 5-6, and post-training 3D animated GIFs).

## 3. Running the Simulations
```bash
# Run Phase 1 (2D Stationary Target Suite & Ablations)
python3 run_experiments.py

# Run Phase 2 & 3 (3D Single & Multi-Object N=3 Neural RL Suite + Post-Training 3D GIFs)
python3 kinematic_3d_tracker.py
```
