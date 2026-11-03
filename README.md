# Q-MERON: Bridging Physical Memory Dynamics and Neural Forecasting in Non-Markovian Quantum Systems

**Q-MERON (Quantum Memory-Enhanced Recurrent Oscillator Network)** is a physics-informed neural forecasting framework designed to model and predict non-Markovian quantum dynamics.

The framework combines physically structured oscillatory memory with recurrent neural dynamics to capture environmental memory effects, improve long-horizon forecasting, and investigate the relationship between learned memory dynamics and underlying physical parameters.

The proposed architecture, **Hybrid Structured-GRU** named **Q-MERON**, integrates parameter-conditioned memory poles, structured latent memory evolution, a GRU-based recurrent representation, and a structured residual correction.

---

## 1. Overview

Quantum systems interacting with their environments can exhibit non-Markovian dynamics, where the system's future evolution depends on information retained in its interaction history.

Conventional neural forecasting architectures may struggle to represent these temporal dependencies explicitly.

Q-MERON addresses this limitation through a structured memory mechanism that incorporates physically motivated decay rates and oscillation frequencies into the latent dynamics.

### Key Research Objectives

- Learning structured environmental memory.
- Forecasting non-Markovian quantum trajectories.
- Generalization to unseen physical parameter regimes.
- Long-horizon prediction beyond observed trajectories.
- Recovery and interpretation of learned memory poles.
- Investigating architectural contributions through controlled ablation experiments.

---

## 2. Proposed Architecture

The primary model is the **Hybrid Structured-GRU**.

It combines four principal components:

1. **Parameter-Conditioned Memory Poles:** Learns adaptive decay rates and oscillation frequencies conditioned on physical parameters.
2. **Structured Oscillatory Memory:** Maintains latent memory through exponentially decaying oscillatory modes.
3. **GRU Recurrent Dynamics:** Learns nonlinear temporal representations using the current quantum state, physical conditions, and encoded memory.
4. **Structured Residual Correction:** Provides an additional memory-dependent correction to the recurrent prediction.

### Architecture Overview

```text
          Initial Quantum State
                    |
                    v
          Physical Parameters
                    |
          +---------+---------+
          |                   |
          v                   v
    Memory Input         Pole Network
          |                   |
          v                   v
    Latent Forcing      Adaptive Poles
          |              (gamma, omega)
          |                   |
          +---------+---------+
                    |
                    v
          Structured Memory
          Oscillatory Evolution
                    |
                    v
             Memory Encoder
                    |
                    v
               GRU Cell
                    |
                    v
              GRU Readout
                    |
                    +------------------+
                    |                  |
                    v                  v
              Base Prediction    Residual Branch
                    |                  |
                    +--------+---------+
                             |
                             v
                    Quantum State Output
                             |
                             v
                    Physical Norm Constraint
                             |
                             v
                      Next State
```

### Structured Memory Dynamics

The model uses multiple oscillatory memory pairs.

For each memory mode, the latent dynamics are governed by a decay rate and an oscillation frequency.

The discrete update follows:

$$
h_{1,j}^{t+1} =
e^{-\gamma_j\Delta t}
\left(
\cos(\omega_j\Delta t)h_{1,j}^{t}
+
\sin(\omega_j\Delta t)h_{2,j}^{t}
\right)
+
\Delta t f_{1,j}^{t}
$$

$$
h_{2,j}^{t+1} =
e^{-\gamma_j\Delta t}
\left(
-\sin(\omega_j\Delta t)h_{1,j}^{t}
+
\cos(\omega_j\Delta t)h_{2,j}^{t}
\right)
+
\Delta t f_{2,j}^{t}
$$

Here:

- $h_{1,j}$ and $h_{2,j}$ represent the latent memory pair.
- $\gamma_j$ represents the learned memory decay rate.
- $\omega_j$ represents the learned oscillation frequency.
- $f_{1,j}$ and $f_{2,j}$ represent learned forcing terms.
- $\Delta t$ represents the integration time step.

The physical parameters condition the learned poles:

$$
\gamma_j = \kappa \exp(\delta_{\gamma,j})
$$

$$
\omega_j = \omega_{\mathrm{phys}}\exp(\delta_{\omega,j})
$$

The corrections are bounded using hyperbolic tangent functions in the implementation.

This parameterization provides a physically anchored starting point while allowing adaptive memory dynamics.

### Residual Correction

The final prediction combines the GRU readout and the structured residual:

$$
r_{t+1} =
r_{\mathrm{GRU}} +
\alpha r_{\mathrm{residual}}
$$

The residual scaling is learnable and bounded.

The predicted state is subsequently constrained to satisfy the Bloch-vector norm bound.

---

## 3. Physical System and Dataset Generation

The dataset is generated using a quantum system coupled to a truncated bosonic auxiliary environment.

The simulation uses a Lindblad master-equation formulation.

The system Hamiltonian includes:

- Qubit energy contribution.
- Qubit tunnelling contribution.
- Auxiliary oscillator energy.
- System-environment interaction.

The environmental dissipation is represented through a collapse operator.

The generated quantum density matrices are reduced to the system using a partial trace over the auxiliary environment.

The resulting quantum states are represented using three-dimensional Bloch vectors:

$$
\mathbf{r}(t)=
\begin{bmatrix}
\langle\sigma_x\rangle\\
\langle\sigma_y\rangle\\
\langle\sigma_z\rangle
\end{bmatrix}
$$

### Dataset Configuration

| Parameter | Value |
|---|---:|
| Training trajectories | 1000 |
| Validation trajectories | 150 |
| In-distribution test trajectories | 100 |
| Unseen-parameter test trajectories | 100 |
| Physical simulation steps | 120 |
| Physical time step | 0.1 |
| Observation stride | 2 |
| Auxiliary environment dimension | 8 |
| Number of memory pairs | 6 |
| State dimension | 3 |
| Conditioning dimension | 3 |

### Physical Parameters

The model is conditioned on three physical parameters:

| Parameter | Training Range | Unseen Range |
|---|---|---|
| Coupling strength $g$ | 0.5–1.5 | 1.6–2.0 |
| Bath decay rate $\kappa$ | 0.05–0.50 | 0.02–0.04 |
| Mode frequency $\omega$ | 0.5–1.5 | 1.6–2.0 |

The unseen test set evaluates generalization beyond the training parameter ranges.

### Dataset Splits

The generated dataset contains:

- `train`: Training trajectories.
- `val`: Validation trajectories.
- `test`: In-distribution test trajectories.
- `test_unseen`: Unseen-parameter test trajectories.
- `blp_states`: Fixed pair of quantum trajectories for BLP analysis.

The generated dataset is stored in:

```text
nonmarkov_data.npz
```

---

## 4. Baseline Models

Q-MERON is evaluated against four baseline architectures.

| Model | Description |
|---|---|
| Hybrid Structured-GRU | Proposed Q-MERON architecture |
| Markovian NODE | Neural ordinary differential equation baseline |
| GRU | Conventional recurrent neural network |
| Transformer | Attention-based temporal model |
| FCN | Fully connected neural network baseline |

All models are trained using the same dataset splits, random seeds, and common training protocol.

This provides a consistent basis for comparing their forecasting performance.

---

## 5. Training Configuration

The principal training settings are defined in `config.py`.

| Hyperparameter | Value |
|---|---:|
| Random seeds | 0, 42 |
| Maximum epochs | 600 |
| Batch size | 32 |
| Learning rate | 0.0015 |
| Weight decay | 0.00001 |
| Optimizer | AdamW |
| Learning-rate scheduler | Cosine Annealing |
| Early stopping patience | 50 |
| Hidden dimension | 96 |
| GRU hidden dimension | 96 |
| Number of memory pairs | 6 |

### Training Objective

The training objective combines trajectory prediction error, physical regularization, temporal smoothness, and memory-pole regularization.

$$
\mathcal{L} =
\mathcal{L}_{\mathrm{MSE}}
+
\lambda_{\mathrm{phys}}\mathcal{L}_{\mathrm{phys}}
+
\lambda_{\mathrm{smooth}}\mathcal{L}_{\mathrm{smooth}}
+
\lambda_{\mathrm{pole}}\mathcal{L}_{\mathrm{pole}}
$$

The individual terms are:

- **Trajectory MSE:** Measures the prediction error between generated and predicted quantum trajectories.
- **Physical Penalty:** Penalizes predicted Bloch vectors exceeding the physical norm bound.
- **Smoothness Penalty:** Encourages smooth temporal evolution.
- **Pole Regularization:** Encourages learned memory decay rates and frequencies to remain physically anchored.

Long-horizon weighting is also applied to the trajectory prediction loss.

---

## 6. Evaluation Methodology

The framework evaluates forecasting performance under multiple experimental settings.

### 6.1 In-Distribution Testing

Evaluates the trained models on test trajectories sampled from the same physical parameter ranges used during training.

### 6.2 Unseen-Parameter Generalization

Evaluates the models on trajectories generated using physical parameters outside the training ranges.

### 6.3 Long-Horizon Extrapolation

Tests whether models can predict future quantum dynamics using only an observed trajectory prefix.

The extrapolation experiment uses:

$$
\text{Observed Prefix Fraction}=0.5
$$

The models must predict the remaining future trajectory without accessing its future observations.

### 6.4 Short- and Long-Memory Evaluation

Performance is separated according to the bath decay parameter:

- Short-memory regime: $\kappa > 0.25$.
- Long-memory regime: $\kappa \leq 0.25$.

This provides a comparison of model performance across different environmental memory regimes.

### 6.5 BLP Non-Markovianity Analysis

The framework also evaluates a fixed pair of quantum trajectories using a discrete Breuer-Laine-Piilo (BLP) information-backflow measure.

The trace distance is:

$$
D(\rho_1,\rho_2)
=
\frac{1}{2}
\left\|
\mathbf{r}_1-\mathbf{r}_2
\right\|_2
$$

The discrete backflow measure is calculated as:

$$
\mathcal{N}_{\mathrm{BLP}}
=
\sum_i
\max(0,D_{i+1}-D_i)\Delta t_i
$$

This measures the accumulated positive increments in trace distance for the selected pair of trajectories.

### 6.6 Physical Memory-Pole Diagnostics

The learned decay rates and oscillation frequencies are compared against their corresponding physical parameters.

The evaluation reports:

- Nearest learned memory decay rate.
- Physical bath decay rate.
- Learned oscillation frequency.
- Physical mode frequency.
- Mean absolute errors.

These diagnostics help investigate whether the learned structured memory captures meaningful physical information.

---

## 7. Ablation Study

A controlled ablation study investigates the contribution of individual Q-MERON components.

Six configurations are evaluated:

| Variant | Modification |
|---|---|
| Full Q-MERON | Complete proposed architecture |
| No Structured Memory | Replaces the proposed architecture with a GRU baseline |
| No Pole Conditioning | Removes the parameter-dependent pole network |
| No Residual | Removes the structured residual correction |
| No Pole Regularization | Removes pole regularization from the training objective |
| No Long-Horizon Weighting | Replaces long-horizon weighting with uniform temporal weighting |

The experiments evaluate:

- In-distribution prediction.
- Unseen-parameter generalization.
- Long-horizon extrapolation.
- Physical violations.
- Memory-pole recovery.
- BLP information backflow.

Results are aggregated across the two random seeds.

The component contribution analysis compares each ablation variant against the full Q-MERON model.

---

## 8. Repository Structure

```text
Q-MERON/
│
├── README.md
├── requirements.txt
│
├── config.py
├── models.py
├── make_data.py
├── train.py
├── evaluate.py
├── evaluate_pole.py
├── ablation.py
│
├── nonmarkov_data.npz
│
├── checkpoints/
│   ├── hybrid_seed0.pt
│   ├── hybrid_seed42.pt
│   ├── markov_seed0.pt
│   ├── markov_seed42.pt
│   ├── gru_seed0.pt
│   ├── gru_seed42.pt
│   ├── transformer_seed0.pt
│   └── fcn_seed0.pt
│
└── results/
    ├── results_all_models.csv
    ├── summary_all_models.csv
    ├── fig_model_comparison.png
    ├── fig_extrapolation_comparison.png
    ├── fig_hybrid_physical_insight.png
    ├── ablation_raw_results.csv
    ├── ablation_summary_mean_std.csv
    └── ablation_accuracy_comparison.png
```

The directory above illustrates the logical organization. The supplied scripts currently save checkpoints, datasets, CSV files, and figures in the working directory rather than automatically creating `checkpoints/` and `results/`.

---

## 9. Installation

### Requirements

The implementation uses Python and PyTorch.

Install the required dependencies:

```bash
pip install numpy scipy pandas matplotlib torch
```

For GPU acceleration, install a PyTorch build compatible with your CUDA environment.

### Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Q-MERON.git

cd Q-MERON
```

Replace `YOUR_USERNAME` with your GitHub username.

---

## 10. Running the Experiments

Run the following scripts from the repository root directory.

### Step 1: Generate the Dataset

```bash
python make_data.py
```

This generates:

```text
nonmarkov_data.npz
```

### Step 2: Train the Models

```bash
python train.py
```

This trains the five model architectures using the configured random seeds.

The generated checkpoints follow the naming convention:

```text
hybrid_seed0.pt
hybrid_seed42.pt

markov_seed0.pt
markov_seed42.pt

gru_seed0.pt
gru_seed42.pt

transformer_seed0.pt
transformer_seed42.pt

fcn_seed0.pt
fcn_seed42.pt
```

### Step 3: Evaluate Model Performance

```bash
python evaluate.py
```

This evaluates the trained models on:

- In-distribution test trajectories.
- Unseen physical parameter regimes.
- Long-horizon extrapolation.
- Fixed-pair BLP information backflow.
- Physical memory-pole diagnostics.

### Step 4: Run Additional Pole Diagnostics

```bash
python evaluate_pole.py
```

This evaluation script additionally exports the learned pole comparison data to CSV.

### Step 5: Run the Ablation Study

```bash
python ablation.py
```

This trains and evaluates all six ablation configurations across the configured random seeds.

### Execution Order

```text
Dataset Generation
        |
        v
Model Training
        |
        v
Model Evaluation
        |
        v
Pole Diagnostics
        |
        v
Ablation Study
```

---

## 11. Expected Experimental Outputs

### Model Evaluation

| Output | Description |
|---|---|
| `results_all_models.csv` | Raw model evaluation results |
| `summary_all_models.csv` | Aggregated performance statistics |
| `fig_model_comparison.png` | Model comparison across test, unseen, and extrapolation splits |
| `fig_extrapolation_comparison.png` | Future trajectory prediction comparison |
| `fig_hybrid_physical_insight.png` | Learned versus physical memory-pole comparison |
| `fig_hybrid_physical_insight.csv` | Individual memory-pole diagnostic values |

### Ablation Evaluation

| Output | Description |
|---|---|
| `ablation_raw_results.csv` | Raw ablation evaluation results |
| `ablation_summary_mean_std.csv` | Mean and standard deviation across seeds |
| `ablation_component_contribution.csv` | Component contribution relative to full Q-MERON |
| `ablation_pole_diagnostics.csv` | Memory-pole diagnostic results |
| `ablation_pole_recovery_points.csv` | Individual learned pole recovery values |
| `ablation_accuracy_comparison.png` | Accuracy comparison across ablation variants |
| `ablation_component_contribution.png` | Component contribution visualization |
| `ablation_generalization.png` | Generalization comparison |
| `ablation_extrapolation_comparison.png` | Long-horizon extrapolation comparison |
| `ablation_pole_recovery.png` | Memory-pole recovery diagnostics |
| `ablation_pole_recovery_scatter.png` | Individual physical versus learned pole comparison |

---

## 12. Reproducibility

The implementation incorporates several reproducibility measures:

- Fixed dataset-generation random seed.
- Multiple training random seeds.
- Consistent training and validation splits.
- Shared training configurations across baseline models.
- Validation-based checkpoint selection.
- Early stopping.
- Separate in-distribution and unseen-parameter test sets.
- Consistent evaluation metrics.

The configured random seeds are:

```python
SEEDS = [0, 42]
```

The dataset is generated separately using:

```python
rng = np.random.default_rng(0)
```

For reproducible comparisons, use the same generated dataset and configuration across all experiments.

---

## 13. Research Scope

Q-MERON investigates the intersection of:

- Non-Markovian quantum dynamics.
- Physics-informed machine learning.
- Structured latent memory.
- Recurrent neural forecasting.
- Long-horizon dynamical prediction.
- Physical parameter recovery.
- Quantum trajectory prediction.

The central research direction is to investigate how physically structured latent memory can improve neural forecasting of quantum systems with environmental memory.

---

## 14. Citation

If you use this implementation in your research, please cite the associated research manuscript when its bibliographic information becomes available.

---

## 15. Acknowledgements

This repository contains the implementation of the Q-MERON research framework, including physical dataset generation, neural model architectures, baseline comparisons, evaluation procedures, and controlled ablation experiments.

**Project:** Q-MERON  
**Full Name:** Quantum Memory-Enhanced Recurrent Oscillator Network  
**Research Area:** Non-Markovian Quantum Dynamics and Physics-Informed Machine Learning
