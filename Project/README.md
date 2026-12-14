# Sequential UAV Trajectory & Beamforming Control (TD3PG)

PyTorch implementation of **Online Off-Policy Sequential Chained Actor-Critic (TD3PG)** for joint 3D UAV trajectory planning and 60 GHz multi-lobe radar beamforming under a Partially Observable Markov Decision Process (POMDP).

Instead of predicting UAV motion and transmit beamforming in parallel, this framework decouples control into a **causal sequence** ($\mathbf{v}_{t+1}^{\mathrm{UAV}} \to \mathbf{w}_t$) so the beamformer conditions on the *next* UAV pose 
```math
\mathbf{p}_{t+1}^{\mathrm{UAV}} = \mathbf{p}_t^{\mathrm{UAV}} + \mathbf{v}_{t+1}^{\mathrm{UAV}} \Delta t
```
, aligning radar sensing with platform motion.

---

## Core Architecture & Causal Pipeline

```mermaid
flowchart LR
    A["1. Signal to Peaks (Delay-Doppler)"] --> B["2. Geometry + 6-DoF KF + Refiner"]
    B --> C["3. MoveNet pi_theta (SetObjectEncoder)"]
    C -->|"v_uav_{t+1}, p_uav_{t+1}"| D["4. BeamNet pi_phi (Shifted Frame)"]
    C --> E["Twin Critics Q_psi1, Q_psi2"]
    D -->|"w_t"| E
```

1. **Delay–Doppler Matched Filtering (`src/radar_env.py`)**: Simulates a 60 GHz $4 \times 4$ Uniform Planar Array (UPA) over a $48 \times 41$ range–Doppler grid ($R_{\mathrm{sense}} = 24\,\mathrm{m}$) with 2D peak detection and duplicate sidelobe suppression.
2. **3D Geometry, 6-DoF Kalman Filter & `TrackerRefinerNet` (`src/radar_env.py`, `src/models.py`)**: Maintains up to $N_{\max} = 10$ persistent track slots
```math
[x, y, z, v_x, v_y, v_z]
```
 with post-update duplicate merging, paired with a neural refiner that predicts per-slot existence probability $p_{\mathrm{exist}}$ (for in-scope cardinality $\hat{N}_t$) and residual $(\Delta \mathbf{p}_k, \Delta \mathbf{v}_k)$ corrections for curved Bezier acceleration lag.
 
4. **MoveNet $\pi_\theta(s_t)$ (`src/td3pg_agent.py`)**: Uses a permutation-invariant DeepSets `SetObjectEncoder` over active track slots to output the next 3D UAV velocity 
```math
\mathbf{v}_{t+1}^{\mathrm{UAV}} (\|\mathbf{v}_{t+1}^{\mathrm{UAV}}\| \le v_{\max}).
```
5. **BeamNet** (`src/td3pg_agent.py`): Evaluates target positions differentiably shifted to $\mathbf{p}_{t+1}^{\mathrm{UAV}}$ using the policy below and outputs per-lobe power weights, total transmit power $P_{\mathrm{tot}}$, UPA taper $\kappa$, chirp bandwidth $B_{\mathrm{FM}}$, and CF tone duration $T_{\mathrm{CF}}$.

```math
\pi_\phi(s_t, \mathbf{p}_{t+1}^{\mathrm{UAV}}, \mathbf{v}_{t+1}^{\mathrm{UAV}})
```
6. **Twin Critics & Chained Gradient Flow**: Minimizes Huber TD loss on $Q_{\psi_1}, Q_{\psi_2}$ with Polyak target averaging ($\tau = 0.005$), target policy smoothing, and delayed actor updates every 2 critic steps. Backpropagating $-Q_{\psi_1}$ sends gradients into MoveNet both directly and through BeamNet via the autograd chain rule.

---
<table>
  <tr>
    <td align="center"><img src="https://raw.githubusercontent.com/MohammadParsaTheFirst/My-HWs/main/Others/gif1.gif" alt="GIF 1" width="300" /></td>
    <td align="center"><img src="https://raw.githubusercontent.com/MohammadParsaTheFirst/My-HWs/main/Others/gif2.gif" alt="GIF 2" width="300" /></td>
  </tr>
  <tr>
    <td align="center"><b>GIF 1</b></td>
    <td align="center"><b>GIF 2</b></td>
  </tr>
  <tr>
    <td align="center"><img src="https://raw.githubusercontent.com/MohammadParsaTheFirst/My-HWs/main/Others/gif3.gif" alt="GIF 3" width="300" /></td>
    <td align="center"><img src="https://raw.githubusercontent.com/MohammadParsaTheFirst/My-HWs/main/Others/gif4.gif" alt="GIF 4" width="300" /></td>
  </tr>
  <tr>
    <td align="center"><b>GIF 3</b></td>
    <td align="center"><b>GIF 4</b></td>
  </tr>
</table>


---

## POMDP Formulation & Reward Design

- **Observation Space** ($\mathcal{O}$): Variable-size delay–Doppler echo peaks from 2D matched filtering ($5 \times 5$ NMS + $5.0\times$ median CFAR) for targets within the spherical sensing horizon $R_{\mathrm{sense}} = 24.0\,\mathrm{m}$ ($N_{\mathrm{ep}} \in [4, 10]$ mixed-order Bézier objects across $T = 24$ slots with $\Delta t = 0.15\,\mathrm{s}$).
- **Belief State Space** ($\mathcal{S}$): 120-dimensional normalized state vector combining UAV pose/velocity, time fraction $t/T$, normalized SNR, active track count, raw detection count, and $N_{\max} = 10$ persistent 6-DoF Kalman filter track slots (each carrying 11 features), refined by `TrackerRefinerNet` ($\hat{p}_{\mathrm{exist},k}, \Delta\hat{\mathbf{p}}_k, \Delta\hat{\mathbf{v}}_k$).
- **Four-Term Normalized Reward Function** (Hungarian assignment with $12.0\,\mathrm{m}$ threshold, where $\gamma$ is the discount factor):

```math
r_t = \alpha\,\frac{N_{\mathrm{matched,in}}}{N_{\mathrm{ep}}} - \left[\beta\,\frac{\sum_{i \in \mathcal{M}}\left(\ln(1 + e_{p,i}^2) + \alpha_v \ln(1 + e_{v,i}^2)\right)}{N_{\mathrm{ep}}} + \delta\,\frac{N_{\mathrm{ep}} - |\mathcal{M}|}{N_{\mathrm{ep}}}\right] - \epsilon\,\overline{\ln(1 + \mathrm{tr}(P_k))} - \left[\zeta\,\frac{|\hat{N}_t - N_{\mathrm{in}}|}{N_{\mathrm{ep}}} + \eta\,\frac{N_{\mathrm{ghost}}}{N_{\mathrm{ep}}} + \lambda\left(P_{\mathrm{tot}} + \beta_f \|\mathbf{v}_{t+1}^{\mathrm{UAV}}\|^2\right)\right]
```

  where the reward coefficients and weighting parameters are:
  - $\alpha, \beta, \delta$: coverage weight, smooth log-accuracy weight, and missed-target penalty weight over matched set $\mathcal{M}$.
  - $\alpha_v$: velocity log-error weight relative to position log-error.
  - $\epsilon$: Kalman filter posterior covariance/uncertainty penalty weight.
  - $\zeta, \eta, \lambda, \beta_f$: cardinality mismatch weight, ghost-track penalty weight, energy regularization weight, and propulsion velocity cost factor (keeping $\gamma$ reserved for the POMDP discount factor).



---

## Repository Structure

---

## Repository Structure

## Repository Structure

```text
sequential-uav-beamforming-rl/
├── README.md                  # Project documentation, instructions, GIFs, and results report
├── requirements.txt           # Python dependencies
├── train.py                   # Train TD3PG from scratch (saves weights + plots + GIFs + JSON)
├── finetune.py                # Resume and fine-tune from a saved .pt checkpoint
├── evaluate.py                # Evaluate a .pt checkpoint across SNRs and render 3 scenario GIFs
├── src/
│   ├── __init__.py
│   ├── config.py              # RadarConfig and TD3PGConfig dataclasses
│   ├── models.py              # MLPNetwork, SetObjectEncoder, TrackerRefinerNet
│   ├── radar_env.py           # PlanarArray3D, KalmanTrack, UAVRadarBezierEnv
│   ├── td3pg_agent.py         # ReplayBuffer, HardEpisodeBuffer, TD3PGAgent
│   └── visualize.py           # Loss curves, SNR sweep plots, and 3D + top-down GIF renderer
├── weights/                   # Place uploaded .pt checkpoints here
│   └── .gitkeep
└── assets/                    # Generated PNG plots, scenario GIFs, and results JSON
    └── .gitkeep
```

---

## Installation

```bash
git clone <your-repo-url>
cd sequential-uav-beamforming-rl
pip install -r requirements.txt
```

PyTorch automatically uses CUDA if a GPU is available, and falls back to CPU otherwise.

---

## How to Run

### 1. Upload / Place Your `.pt` Weights

Place your pretrained checkpoint file(s) inside `weights/`, for example:
- `weights/td3pg_torch_weights.pt`
- `weights/td3pg_torch_weights_finetuned.pt`

### 2. Evaluate Pretrained Weights & Generate GIFs (`evaluate.py`)

Runs deterministic evaluation across $\mathrm{SNR} \in [-5, 0, 5, 10, 15, 20]\,\mathrm{dB}$ (30 trials per SNR vs. a stationary wide-beam baseline), saves `assets/td3pg_torch_snr_evaluation.png` and `assets/td3pg_torch_results.json`, and renders all three scenario GIFs in `assets/`:

```bash
python evaluate.py --weights weights/td3pg_torch_weights.pt --trials 30 --out-dir assets
```

### 3. Resume & Fine-Tune (`finetune.py`)

Loads an existing `.pt` checkpoint (including `tau_exist` threshold calibration), continues online training with lower learning rates and exploration noise, and saves `weights/td3pg_torch_weights_finetuned.pt`:

```bash
python finetune.py --weights weights/td3pg_torch_weights.pt --episodes 600 --hard-mix 0.10
```

### 4. Train from Scratch (`train.py`)

Trains MoveNet, BeamNet, SetObjectEncoder, TrackerRefinerNet, and Twin Critics from scratch (default 5,000 episodes, 30 warmup episodes), then runs the full SNR sweep and GIF rendering:

```bash
python train.py --episodes 5000 --out-dir assets --weights-dir weights
```

For a quick smoke test on CPU/GPU:

```bash
python train.py --episodes 100 --out-dir assets --weights-dir weights
```

---

## Scenario Animations (GIFs)

Running `evaluate.py`, `finetune.py`, or `train.py` generates three multi-panel 3D + top-down beam-conditioning animations at $\mathrm{SNR} = 15\,\mathrm{dB}$:

| Asymmetric Cluster Tracking (`N = 8`) | Cross-Direction Ingress & Egress (`N = 8`) | 10-Object Dense Mixed-Bezier Swarm (`N = 10`) |
| :---: | :---: | :---: |
| ![Asymmetric Cluster](assets/td3pg_torch_gif_asymmetric_cluster.gif) | ![Ingress Egress](assets/td3pg_torch_gif_ingress_egress.gif) | ![Dense Swarm](assets/td3pg_torch_gif_dense_10obj.gif) |

Each animation shows:
- **Left (3D View)**: UAV trajectory, spherical sensing horizon ($R_{\mathrm{sense}} = 24\,\mathrm{m}$), mixed-order Bezier ground-truth object paths (orders 0–3), and Kalman-filtered estimates.
- **Right (Top-Down Scope)**: Sensing boundary and adaptive multi-lobe beam cones steered toward tracked targets.

---

## Technical Report & Results

### System & Hyperparameter Summary

| Category | Parameter | Value |
| :--- | :--- | :--- |
| **Radar Physics** | Carrier Frequency $f_c$ | $60\,\mathrm{GHz}$ ($4 \times 4$ UPA) |
| | Sensing Radius $R_{\mathrm{sense}}$ / Min Range | $24.0\,\mathrm{m}$ / $2.0\,\mathrm{m}$ |
| | Delay–Doppler Grid | $48$ range bins $\times$ $41$ Doppler bins ($v_{\mathrm{rad}} \le 24\,\mathrm{m/s}$) |
| | Bandwidth $B_{\mathrm{FM}}$ / CF Duration $T_{\mathrm{CF}}$ | $[20, 150]\,\mathrm{MHz}$ / $[0.3, 4.0]\,\mathrm{ms}$ |
| | Transmit Power $P_{\mathrm{tot}}$ / Taper $\kappa$ | $[0.30, 2.00]$ / $[0.18, 0.92]$ |
| **Scene & POMDP** | Objects per Episode $N_{\mathrm{ep}}$ | $4$–$10$ (mixed Bezier orders $0, 1, 2, 3$) |
| | Horizon $T$ / Pulse Interval $\Delta t$ | $24$ steps / $0.15\,\mathrm{s}$ |
| | Max UAV Speed $v_{\max}$ / Training SNR | $10.0\,\mathrm{m/s}$ / $[-5, +20]\,\mathrm{dB}$ |
| **TD3PG Training** | Network Hidden Layers | $2 \times 160$ (LayerNorm + SiLU + Orthogonal Init) |
| | Discount $\gamma$ / Polyak $\tau$ / Policy Delay | $0.96$ / $0.005$ / $2$ critic steps |
| | Batch Size / Replay Capacity | $128$ / $50{,}000$ (+ $15{,}000$ hard-episode buffer) |
| | Learning Rates (MoveNet, BeamNet, Critic) | $3\times 10^{-4}$, $3\times 10^{-4}$, $5\times 10^{-4}$ (from scratch) |

### Training Convergence & SNR Evaluation

| Training Loss & RMSE Convergence | Post-Training SNR Evaluation vs. Baseline |
| :---: | :---: |
| ![Training Loss Curves](assets/td3pg_torch_training_loss_curves.png) | ![SNR Evaluation](assets/td3pg_torch_snr_evaluation.png) |

### Quantitative Results Table

| Reference SNR (dB) | TD3PG All-Pos RMSE (m) | Stationary All-Pos RMSE (m) | TD3PG In-Scope Pos RMSE (m) | TD3PG Vel RMSE (m/s) | TD3PG Count MAE | Stationary Count MAE | TD3PG Return | Stationary Return |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `-5 dB` | — | — | — | — | — | — | — | — |
| `0 dB` | — | — | — | — | — | — | — | — |
| `5 dB` | — | — | — | — | — | — | — | — |
| `10 dB` | — | — | — | — | — | — | — | — |
| `15 dB` | — | — | — | — | — | — | — | — |
| `20 dB` | — | — | — | — | — | — | — | — |
