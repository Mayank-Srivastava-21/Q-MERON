import os
import random
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

import config as C

from models import (
    HybridStructuredGRU,
    GRUBaseline,
    predict_states,
    predict_extrapolation,
)

SEEDS = list(C.SEEDS)

VARIANTS = [
    "full",
    "no_structured_memory",
    "no_pole_conditioning",
    "no_residual",
    "no_pole_regularization",
    "no_long_horizon",
]

VARIANT_LABELS = {
    "full": "Q-MERON",
    "no_structured_memory": "Without Structured Memory (GRU)",
    "no_pole_conditioning": "Without Pole Conditioning",
    "no_residual": "Without Residual Branch",
    "no_pole_regularization": "Without Pole Regularization",
    "no_long_horizon": "Without Long-Horizon Weighting",
}

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_data():
    data_path = "nonmarkov_data.npz"

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"{data_path} not found. "
            "Run make_data.py first."
        )

    data = np.load(data_path)

    required = [
        "times",
        "train",
        "train_params",
        "val",
        "val_params",
        "test",
        "test_params",
        "test_unseen",
        "test_unseen_params",
        "blp_states",
        "blp_params",
    ]

    missing = [key for key in required if key not in data]

    if missing:
        raise KeyError(
            "nonmarkov_data.npz is missing: "
            + ", ".join(missing)
        )

    times = np.asarray(
        data["times"],
        dtype=np.float32,
    )

    if len(times) < 2:
        raise ValueError(
            "The dataset time vector must contain at least two points."
        )

    dt = float(times[1] - times[0])

    train = torch.tensor(
        data["train"],
        dtype=torch.float32,
    )
    train_params = torch.tensor(
        data["train_params"],
        dtype=torch.float32,
    )

    val = torch.tensor(
        data["val"],
        dtype=torch.float32,
    )
    val_params = torch.tensor(
        data["val_params"],
        dtype=torch.float32,
    )

    test = torch.tensor(
        data["test"],
        dtype=torch.float32,
    )
    test_params = torch.tensor(
        data["test_params"],
        dtype=torch.float32,
    )

    unseen = torch.tensor(
        data["test_unseen"],
        dtype=torch.float32,
    )
    unseen_params = torch.tensor(
        data["test_unseen_params"],
        dtype=torch.float32,
    )

    blp_states = torch.tensor(
        data["blp_states"],
        dtype=torch.float32,
    )

    blp_params = torch.tensor(
        data["blp_params"],
        dtype=torch.float32,
    )

    print()
    print("=" * 78)
    print("DATASET LOADED")
    print("=" * 78)
    print(f"File: {data_path}")
    print(f"Physical dt: {dt:.6f}")
    print(f"Physical steps: {len(times)}")
    print(f"Train:  {tuple(train.shape)}")
    print(f"Val:    {tuple(val.shape)}")
    print(f"Test:   {tuple(test.shape)}")
    print(f"Unseen: {tuple(unseen.shape)}")
    print(
        f"Observation stride: {C.OBSERVE_EVERY}"
    )
    print("=" * 78)

    return {
        "times": times,
        "dt": dt,
        "train": train,
        "train_params": train_params,
        "val": val,
        "val_params": val_params,
        "test": test,
        "test_params": test_params,
        "unseen": unseen,
        "unseen_params": unseen_params,
        "blp_states": blp_states,
        "blp_params": blp_params,
    }

def create_model(variant, device):
    """
    Construct one ablation variant.

    no_structured_memory:
        Existing GRU baseline.

    no_pole_conditioning:
        Removes the parameter-dependent pole network.
        The physical kappa/omega anchoring and learnable global
        pole offsets remain.

    no_residual:
        Removes the structured residual correction.

    no_pole_regularization:
        Architecture is unchanged; only the pole regularization
        loss term is removed.

    no_long_horizon:
        Architecture is unchanged; temporal loss weighting is
        changed from the long-horizon weighting to uniform weighting.
    """

    if variant == "no_structured_memory":
        model = GRUBaseline().to(device)

        print(
            "[MODEL CREATED] "
            "GRU Baseline (Structured Memory Removed) "
            f"| variant={variant}"
        )

        return model

    model = HybridStructuredGRU().to(device)

    if variant == "no_pole_conditioning":

        for parameter in model.pole_net.parameters():
            parameter.requires_grad = False

        with torch.no_grad():
            for parameter in model.pole_net.parameters():
                parameter.zero_()

    elif variant == "no_residual":

        for parameter in model.memory_residual.parameters():
            parameter.requires_grad = False

        model.raw_residual_scale.requires_grad = False

        with torch.no_grad():
            for parameter in model.memory_residual.parameters():
                parameter.zero_()

            model.raw_residual_scale.fill_(-20.0)

    print(
        "[MODEL CREATED] "
        f"{VARIANT_LABELS[variant]} "
        f"| variant={variant}"
    )

    return model

def load_ablation_checkpoint(
    variant,
    seed,
    device,
):
    checkpoint = (
        f"ablation_{variant}_seed{seed}.pt"
    )

    if not os.path.exists(checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}"
        )

    model = create_model(
        variant,
        device,
    )

    checkpoint_data = torch.load(
        checkpoint,
        map_location=device,
        weights_only=False,
    )

    if (
        isinstance(checkpoint_data, dict)
        and "model_state_dict" in checkpoint_data
    ):
        state_dict = checkpoint_data[
            "model_state_dict"
        ]
    else:
        state_dict = checkpoint_data

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.eval()

    print(
        "[MODEL LOADED] "
        f"{VARIANT_LABELS[variant]} "
        f"| seed={seed} "
        f"| checkpoint={checkpoint}"
    )

    return model

def trajectory_loss(
    model,
    seq,
    params,
    t_eval,
    dt,
    device,
    variant,
):
    """
    Same loss as train.py, except for the two intended ablations:

        no_pole_regularization
        no_long_horizon
    """

    seq = seq.to(
        device,
        non_blocking=True,
    )
    params = params.to(
        device,
        non_blocking=True,
    )
    t_eval = t_eval.to(device)

    pred, target, _ = predict_states(
        model,
        seq,
        params,
        t_eval,
        dt,
        device,
    )

    T = pred.shape[1]

    x = torch.linspace(
        0.0,
        1.0,
        T,
        device=device,
    )

    if variant == "no_long_horizon":
        weights = torch.ones_like(x)

    else:
        weights = (
            1.0
            + C.LONG_HORIZON_WEIGHT
            * x.pow(2)
        )
        weights = (
            weights
            / weights.mean()
        )

    sq_error = (
        pred - target
    ).pow(2).mean(dim=-1)

    mse = (
        sq_error
        * weights.unsqueeze(0)
    ).mean()

    norm = torch.linalg.vector_norm(
        pred,
        dim=-1,
    )

    phys = torch.relu(
        norm - 1.0
    ).pow(2).mean()

    if T > 2:
        smooth = (
            pred[:, 1:]
            - pred[:, :-1]
        ).pow(2).mean()

    else:
        smooth = torch.zeros(
            (),
            device=device,
        )

    pole_reg = torch.zeros(
        (),
        device=device,
    )

    if (
        isinstance(
            model,
            HybridStructuredGRU,
        )
        and variant != "no_pole_regularization"
    ):
        gamma, omega = model.poles(
            params
        )

        kappa = params[
            :, 1:2
        ].clamp_min(1e-4)

        omega_true = params[
            :, 2:3
        ].clamp_min(1e-4)

        log_gamma_ratio = torch.log(
            gamma / kappa
        )

        log_omega_ratio = torch.log(
            omega / omega_true
        )

        pole_reg = (
            log_gamma_ratio.pow(2).mean()
            + log_omega_ratio.pow(2).mean()
        )

    loss = (
        mse
        + C.PHYS_WEIGHT * phys
        + C.SMOOTH_WEIGHT * smooth
        + C.POLE_REG_WEIGHT * pole_reg
    )

    return (
        loss,
        mse,
        phys,
        smooth,
        pole_reg,
    )

@torch.no_grad()
def evaluate_validation(
    model,
    val,
    val_params,
    t_eval,
    dt,
    device,
    variant,
):
    model.eval()

    total_loss = 0.0
    total_mse = 0.0
    total_pole = 0.0
    count = 0

    for start in range(
        0,
        len(val),
        C.BATCH_SIZE,
    ):
        batch = val[
            start:
            start + C.BATCH_SIZE
        ]

        batch_params = val_params[
            start:
            start + C.BATCH_SIZE
        ]

        (
            loss,
            mse,
            _,
            _,
            pole,
        ) = trajectory_loss(
            model,
            batch,
            batch_params,
            t_eval,
            dt,
            device,
            variant,
        )

        n = len(batch)

        total_loss += (
            loss.item() * n
        )

        total_mse += (
            mse.item() * n
        )

        total_pole += (
            pole.item() * n
        )

        count += n

    return (
        total_loss / max(1, count),
        total_mse / max(1, count),
        total_pole / max(1, count),
    )

def train_model(
    variant,
    seed,
    data,
    t_eval,
    device,
):
    set_seed(seed)

    print()
    print("=" * 78)
    print(
        f"TRAINING: {VARIANT_LABELS[variant]}"
    )
    print(
        f"Variant: {variant} | Seed: {seed}"
    )
    print("=" * 78)

    model = create_model(
        variant,
        device,
    )

    checkpoint = (
        f"ablation_{variant}_seed{seed}.pt"
    )

    if os.path.exists(checkpoint):
        os.remove(checkpoint)

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(
        TensorDataset(
            data["train"],
            data["train_params"],
        ),
        batch_size=C.BATCH_SIZE,
        shuffle=True,
        generator=generator,
        pin_memory=(
            device.type == "cuda"
        ),
        num_workers=0,
    )

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=C.LR,
        weight_decay=C.WEIGHT_DECAY,
    )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=C.EPOCHS,
            eta_min=C.LR * 0.05,
        )
    )

    best = float("inf")
    best_epoch = 0
    patience_counter = 0
    best_state = None

    for epoch in range(
        1,
        C.EPOCHS + 1,
    ):
        model.train()

        epoch_loss = 0.0
        epoch_mse = 0.0
        epoch_pole = 0.0
        batches = 0

        for seq, params in loader:

            seq = seq.to(
                device,
                non_blocking=True,
            )

            params = params.to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            (
                loss,
                mse,
                _,
                _,
                pole,
            ) = trajectory_loss(
                model,
                seq,
                params,
                t_eval,
                data["dt"],
                device,
                variant,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            epoch_loss += loss.item()
            epoch_mse += mse.item()
            epoch_pole += pole.item()
            batches += 1

        scheduler.step()

        (
            val_loss,
            val_mse,
            val_pole,
        ) = evaluate_validation(
            model,
            data["val"],
            data["val_params"],
            t_eval,
            data["dt"],
            device,
            variant,
        )

        if val_loss < best - 1e-8:
            best = val_loss
            best_epoch = epoch
            patience_counter = 0

            best_state = copy.deepcopy(
                model.state_dict()
            )

            torch.save(
                {
                    "model_state_dict": best_state,
                    "variant": variant,
                    "variant_label": VARIANT_LABELS[
                        variant
                    ],
                    "seed": seed,
                    "best_val_loss": best,
                    "best_epoch": best_epoch,
                },
                checkpoint,
            )

        else:
            patience_counter += 1

        if (
            epoch == 1
            or epoch % 20 == 0
            or val_loss < best + 1e-12
        ):
            lr_now = (
                optimizer.param_groups[0]["lr"]
            )

            print(
                f"[{VARIANT_LABELS[variant]} | "
                f"seed={seed}] "
                f"epoch {epoch:04d} | "
                f"train "
                f"{epoch_loss / max(1, batches):.6f} | "
                f"mse "
                f"{epoch_mse / max(1, batches):.6f} | "
                f"val "
                f"{val_loss:.6f} | "
                f"val_mse "
                f"{val_mse:.6f} | "
                f"pole "
                f"{val_pole:.5f} | "
                f"best "
                f"{best:.6f} "
                f"@ {best_epoch:04d} | "
                f"lr {lr_now:.2e}"
            )

        if patience_counter >= C.PATIENCE:
            print(
                f"[{VARIANT_LABELS[variant]} | "
                f"seed={seed}] "
                f"early stopping at epoch "
                f"{epoch}; best epoch = "
                f"{best_epoch}, best val = "
                f"{best:.6f}"
            )
            break

    if best_state is None:
        raise RuntimeError(
            "No best checkpoint was produced for "
            f"{variant}, seed {seed}."
        )

    model.load_state_dict(
        best_state,
        strict=True,
    )
    model.eval()

    print(
        "[MODEL SAVED] "
        f"{VARIANT_LABELS[variant]} "
        f"| seed={seed} "
        f"| checkpoint={checkpoint}"
    )

    loaded_model = load_ablation_checkpoint(
        variant,
        seed,
        device,
    )

    return loaded_model, {
        "Best_Val_Loss": best,
        "Best_Epoch": best_epoch,
        "Checkpoint": checkpoint,
    }

def trace_distance(
    pred,
    target,
):
    return (
        0.5
        * torch.linalg.vector_norm(
            pred - target,
            dim=-1,
        )
    )


def physical_violation_percent(
    pred,
    threshold=1.05,
):
    """Match evaluate.py: violation is counted only when ||r|| > 1.05."""
    norm = torch.linalg.vector_norm(
        pred,
        dim=-1,
    )

    return (
        (norm > threshold)
        .float()
        .mean()
        .item()
        * 100.0
    )


def split_memory_metrics(
    pred,
    target,
    params,
):
    kappa = (
        params[:, 1]
        .detach()
        .cpu()
        .numpy()
    )

    short_mask = kappa > 0.25
    long_mask = kappa <= 0.25

    short_td = np.nan
    long_td = np.nan

    if short_mask.any():
        short_td = (
            trace_distance(
                pred[short_mask],
                target[short_mask],
            )
            .mean()
            .item()
        )

    if long_mask.any():
        long_td = (
            trace_distance(
                pred[long_mask],
                target[long_mask],
            )
            .mean()
            .item()
        )

    return short_td, long_td

@torch.no_grad()
def evaluate_split(
    model,
    seqs,
    params,
    t_eval,
    dt,
    device,
):
    model.eval()

    pred, target, _ = predict_states(
        model,
        seqs,
        params,
        t_eval,
        dt,
        device,
    )

    td = (
        trace_distance(
            pred,
            target,
        )
        .mean()
        .item()
    )

    short_td, long_td = (
        split_memory_metrics(
            pred,
            target,
            params,
        )
    )

    violation = (
        physical_violation_percent(
            pred
        )
    )

    return {
        "TD_Mean": td,
        "TD_ShortMemory": short_td,
        "TD_LongMemory": long_td,
        "Phys_Violation_%": violation,
        "pred": pred.detach().cpu(),
        "target": target.detach().cpu(),
    }

@torch.no_grad()
def evaluate_extrapolation(
    model,
    seqs,
    params,
    t_eval,
    dt,
    device,
):
    model.eval()

    n_trunc = int(
        len(t_eval)
        * C.EXTRAP_FRACTION
    )

    if not (
        0 < n_trunc < len(t_eval)
    ):
        raise ValueError(
            "EXTRAP_FRACTION must leave both "
            "an observed prefix and a future interval."
        )

    pred, target = predict_extrapolation(
        model,
        seqs,
        params,
        t_eval,
        n_trunc,
        dt,
        device,
    )

    td = (
        trace_distance(
            pred,
            target,
        )
        .mean()
        .item()
    )

    violation = (
        physical_violation_percent(
            pred
        )
    )

    return {
        "TD_Mean": td,
        "Phys_Violation_%": violation,
        "pred": pred.detach().cpu(),
        "target": target.detach().cpu(),
        "n_trunc": n_trunc,
    }

@torch.no_grad()
def evaluate_poles(
    model,
    params,
    device,
):
    if not isinstance(
        model,
        HybridStructuredGRU,
    ):
        return {
            "Kappa_MAE": np.nan,
            "Omega_MAE": np.nan,
        }

    params_device = params.to(device)

    gamma, omega = model.poles(
        params_device
    )

    kappa = params_device[
        :, 1:2
    ]

    omega_true = params_device[
        :, 2:3
    ]

    joint_distance = (
        (gamma - kappa).pow(2)
        + (omega - omega_true).pow(2)
    )

    nearest_idx = joint_distance.argmin(dim=1)

    sample_idx = torch.arange(
        params_device.shape[0],
        device=params_device.device,
    )

    nearest_gamma = gamma[
        sample_idx,
        nearest_idx,
    ]

    nearest_omega = omega[
        sample_idx,
        nearest_idx,
    ]

    kappa_nearest_idx = nearest_idx
    omega_nearest_idx = nearest_idx

    kappa_true_flat = kappa[:, 0]
    omega_true_flat = omega_true[:, 0]

    kappa_mae = (
        (nearest_gamma - kappa_true_flat).abs()
        .mean()
        .item()
    )

    omega_mae = (
        (nearest_omega - omega_true_flat).abs()
        .mean()
        .item()
    )

    point_rows = []
    for i in range(params_device.shape[0]):
        point_rows.append(
            {
                "SampleIndex": int(i),
                "True_Kappa": float(kappa_true_flat[i].item()),
                "Learned_Gamma": float(nearest_gamma[i].item()),
                "True_Omega": float(omega_true_flat[i].item()),
                "Learned_Omega": float(nearest_omega[i].item()),
                "Kappa_Pole_Index": int(kappa_nearest_idx[i].item()),
                "Omega_Pole_Index": int(omega_nearest_idx[i].item()),
            }
        )

    return {
        "Kappa_MAE": kappa_mae,
        "Omega_MAE": omega_mae,
        "points": point_rows,
    }

def blp_measure(
    times,
    distance,
):
    d_distance = np.diff(
        distance
    )

    dt = np.diff(
        times
    )

    return float(
        np.sum(
            np.maximum(
                d_distance,
                0.0,
            )
            * dt
        )
    )


@torch.no_grad()
def evaluate_blp(
    model,
    blp_states,
    blp_params,
    t_eval,
    dt,
    device,
):
    """
    Evaluate the fixed-pair BLP-style backflow diagnostic.

    The stored BLP parameters can be either [3] for one fixed
    parameter set or [2, 3] for a parameter tensor matching the
    two initial states. predict_states()/model.rollout() require
    a batch dimension, so normalize both inputs before inference.
    """
    model.eval()

    states = blp_states
    params = blp_params

    if states.ndim == 2:
        states = states.unsqueeze(0)

    if params.ndim == 1:

        params = params.unsqueeze(0).expand(states.shape[0], -1)

    if states.shape[0] != params.shape[0]:
        raise ValueError(
            "BLP states and parameters have incompatible batch sizes: "
            f"states={tuple(states.shape)}, params={tuple(params.shape)}"
        )

    pred, _, _ = predict_states(
        model,
        states,
        params,
        t_eval,
        dt,
        device,
    )

    pred = pred.detach().cpu()

    if pred.shape[0] < 2:
        raise ValueError(
            "BLP evaluation requires two initial states."
        )

    distance = (
        0.5
        * torch.linalg.vector_norm(
            pred[0] - pred[1],
            dim=-1,
        )
        .numpy()
    )

    return blp_measure(
        t_eval.detach().cpu().numpy(),
        distance,
    )

def main():
    device = C.DEVICE

    print("=" * 78)
    print("ABLATION STUDY: Q-MERON")
    print("=" * 78)
    print(f"Device: {device}")
    print(f"Seeds: {SEEDS}")
    print(f"Variants: {VARIANTS}")
    print("Dataset: nonmarkov_data.npz")
    print(f"Maximum epochs: {C.EPOCHS}")
    print(f"Patience: {C.PATIENCE}")
    print(f"Batch size: {C.BATCH_SIZE}")
    print(f"Learning rate: {C.LR}")
    print(f"Weight decay: {C.WEIGHT_DECAY}")
    print(
        "Scheduler: CosineAnnealingLR"
    )
    print(
        f"Scheduler eta_min: {C.LR * 0.05:.3e}"
    )
    print(
        f"Observation stride: "
        f"{C.OBSERVE_EVERY}"
    )
    print("Physical violation threshold: ||r|| > 1.05")
    print("=" * 78)

    data = load_data()

    t_eval = torch.tensor(
        data["times"][
            ::C.OBSERVE_EVERY
        ],
        dtype=torch.float32,
    )

    raw_rows = []
    pole_rows = []
    pole_point_rows = []
    extrapolation_store = {}

    for variant in VARIANTS:

        for seed in SEEDS:

            model, train_info = train_model(
                variant,
                seed,
                data,
                t_eval,
                device,
            )

            print()
            print(
                "[EVALUATE] "
                f"Model: {VARIANT_LABELS[variant]} "
                f"| Seed: {seed} "
                f"| Split: Test"
            )

            test_metrics = evaluate_split(
                model,
                data["test"],
                data["test_params"],
                t_eval,
                data["dt"],
                device,
            )

            raw_rows.append(
                {
                    "Variant": variant,
                    "Model": VARIANT_LABELS[
                        variant
                    ],
                    "Seed": seed,
                    "Split": "Test",
                    "TD_Mean": test_metrics[
                        "TD_Mean"
                    ],
                    "TD_ShortMemory": test_metrics[
                        "TD_ShortMemory"
                    ],
                    "TD_LongMemory": test_metrics[
                        "TD_LongMemory"
                    ],
                    "Phys_Violation_%": test_metrics[
                        "Phys_Violation_%"
                    ],
                }
            )

            print(
                f"  Test TD: "
                f"{test_metrics['TD_Mean']:.6f}"
            )

            print(
                "[EVALUATE] "
                f"Model: {VARIANT_LABELS[variant]} "
                f"| Seed: {seed} "
                f"| Split: Unseen"
            )

            unseen_metrics = evaluate_split(
                model,
                data["unseen"],
                data["unseen_params"],
                t_eval,
                data["dt"],
                device,
            )

            raw_rows.append(
                {
                    "Variant": variant,
                    "Model": VARIANT_LABELS[
                        variant
                    ],
                    "Seed": seed,
                    "Split": "Unseen",
                    "TD_Mean": unseen_metrics[
                        "TD_Mean"
                    ],
                    "TD_ShortMemory": unseen_metrics[
                        "TD_ShortMemory"
                    ],
                    "TD_LongMemory": unseen_metrics[
                        "TD_LongMemory"
                    ],
                    "Phys_Violation_%": unseen_metrics[
                        "Phys_Violation_%"
                    ],
                }
            )

            print(
                f"  Unseen TD: "
                f"{unseen_metrics['TD_Mean']:.6f}"
            )

            print(
                "[EVALUATE] "
                f"Model: {VARIANT_LABELS[variant]} "
                f"| Seed: {seed} "
                f"| Split: Extrap"
            )

            extrap_metrics = evaluate_extrapolation(
                model,
                data["test"],
                data["test_params"],
                t_eval,
                data["dt"],
                device,
            )

            raw_rows.append(
                {
                    "Variant": variant,
                    "Model": VARIANT_LABELS[
                        variant
                    ],
                    "Seed": seed,
                    "Split": "Extrap",
                    "TD_Mean": extrap_metrics[
                        "TD_Mean"
                    ],
                    "TD_ShortMemory": np.nan,
                    "TD_LongMemory": np.nan,
                    "Phys_Violation_%": extrap_metrics[
                        "Phys_Violation_%"
                    ],
                }
            )

            extrapolation_store[
                (variant, seed)
            ] = extrap_metrics

            print(
                f"  Extrap TD: "
                f"{extrap_metrics['TD_Mean']:.6f}"
            )

            raw_rows.append(
                {
                    "Variant": variant,
                    "Model": VARIANT_LABELS[
                        variant
                    ],
                    "Seed": seed,
                    "Split": "Best_Val_Loss",
                    "TD_Mean": train_info[
                        "Best_Val_Loss"
                    ],
                    "TD_ShortMemory": np.nan,
                    "TD_LongMemory": np.nan,
                    "Phys_Violation_%": np.nan,
                }
            )

            blp = evaluate_blp(
                model,
                data["blp_states"],
                data["blp_params"],
                t_eval,
                data["dt"],
                device,
            )

            print(
                f"  Fixed-pair BLP backflow: "
                f"{blp:.6f}"
            )

            pole = evaluate_poles(
                model,
                data["test_params"],
                device,
            )

            pole_rows.append(
                {
                    "Variant": variant,
                    "Model": VARIANT_LABELS[
                        variant
                    ],
                    "Seed": seed,
                    "Kappa_MAE": pole[
                        "Kappa_MAE"
                    ],
                    "Omega_MAE": pole[
                        "Omega_MAE"
                    ],
                    "BLP": blp,
                }
            )

            if "points" in pole:
                for point in pole["points"]:
                    pole_point_rows.append(
                        {
                            "Variant": variant,
                            "Model": VARIANT_LABELS[
                                variant
                            ],
                            "Seed": seed,
                            **point,
                        }
                    )

    raw_df = pd.DataFrame(
        raw_rows
    )

    raw_path = (
        "ablation_raw_results.csv"
    )

    raw_df.to_csv(
        raw_path,
        index=False,
    )

    print(
        f"[SAVED] {raw_path}"
    )

    eval_df = raw_df[
        raw_df["Split"].isin(
            [
                "Test",
                "Unseen",
                "Extrap",
            ]
        )
    ].copy()

    summary = (
        eval_df
        .groupby(
            [
                "Variant",
                "Model",
                "Split",
            ]
        )
        .agg(
            TD_Mean_mean=(
                "TD_Mean",
                "mean",
            ),
            TD_Mean_std=(
                "TD_Mean",
                "std",
            ),
            TD_ShortMemory_mean=(
                "TD_ShortMemory",
                "mean",
            ),
            TD_ShortMemory_std=(
                "TD_ShortMemory",
                "std",
            ),
            TD_LongMemory_mean=(
                "TD_LongMemory",
                "mean",
            ),
            TD_LongMemory_std=(
                "TD_LongMemory",
                "std",
            ),
            Phys_Violation_mean=(
                "Phys_Violation_%",
                "mean",
            ),
            Phys_Violation_std=(
                "Phys_Violation_%",
                "std",
            ),
        )
        .reset_index()
    )

    summary_path = (
        "ablation_summary_mean_std.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print(
        f"[SAVED] {summary_path}"
    )

    def get_mean(
        split,
        variant,
    ):
        return float(
            summary.loc[
                (summary["Split"] == split)
                & (
                    summary["Variant"]
                    == variant
                ),
                "TD_Mean_mean",
            ].iloc[0]
        )

    full_test = get_mean(
        "Test",
        "full",
    )

    full_unseen = get_mean(
        "Unseen",
        "full",
    )

    full_extrap = get_mean(
        "Extrap",
        "full",
    )

    contribution_rows = []

    for variant in VARIANTS:

        test_value = get_mean(
            "Test",
            variant,
        )

        unseen_value = get_mean(
            "Unseen",
            variant,
        )

        extrap_value = get_mean(
            "Extrap",
            variant,
        )

        contribution_rows.append(
            {
                "Variant": variant,
                "Model": VARIANT_LABELS[
                    variant
                ],
                "Test_TD": test_value,
                "Test_Change_vs_Full_%": (
                    (
                        test_value
                        - full_test
                    )
                    / max(
                        abs(full_test),
                        1e-12,
                    )
                    * 100.0
                ),
                "Unseen_TD": unseen_value,
                "Unseen_Change_vs_Full_%": (
                    (
                        unseen_value
                        - full_unseen
                    )
                    / max(
                        abs(full_unseen),
                        1e-12,
                    )
                    * 100.0
                ),
                "Extrap_TD": extrap_value,
                "Extrap_Change_vs_Full_%": (
                    (
                        extrap_value
                        - full_extrap
                    )
                    / max(
                        abs(full_extrap),
                        1e-12,
                    )
                    * 100.0
                ),
            }
        )

    contribution_df = pd.DataFrame(
        contribution_rows
    )

    contribution_path = (
        "ablation_component_contribution.csv"
    )

    contribution_df.to_csv(
        contribution_path,
        index=False,
    )

    print(
        f"[SAVED] {contribution_path}"
    )

    pole_df = pd.DataFrame(
        pole_rows
    )

    pole_path = (
        "ablation_pole_diagnostics.csv"
    )

    pole_df.to_csv(
        pole_path,
        index=False,
    )

    print(
        f"[SAVED] {pole_path}"
    )

    pole_point_columns = [
        "Variant",
        "Model",
        "Seed",
        "SampleIndex",
        "True_Kappa",
        "Learned_Gamma",
        "True_Omega",
        "Learned_Omega",
        "Kappa_Pole_Index",
        "Omega_Pole_Index",
    ]

    pole_points_df = pd.DataFrame(
        pole_point_rows,
        columns=pole_point_columns,
    )

    pole_points_path = (
        "ablation_pole_recovery_points.csv"
    )

    pole_points_df.to_csv(
        pole_points_path,
        index=False,
    )

    print(
        f"[SAVED] {pole_points_path}"
    )

    print()
    print("=" * 110)
    print(
        "ABLATION SUMMARY: MEAN +/- STD OVER SEEDS"
    )
    print("=" * 110)

    for split in [
        "Test",
        "Unseen",
        "Extrap",
    ]:
        print()
        print(
            f"--- {split} ---"
        )

        part = summary[
            summary["Split"] == split
        ]

        for _, row in part.iterrows():
            print(
                f"{row['Model']:45s} "
                f"{row['TD_Mean_mean']:.6f} "
                f"+/- "
                f"{row['TD_Mean_std']:.6f}"
            )

    print()
    print("=" * 110)
    print(
        "COMPONENT CHANGE RELATIVE TO FULL MODEL"
    )
    print("=" * 110)

    print(
        contribution_df.to_string(
            index=False
        )
    )

    print()
    print("=" * 110)
    print("POLE DIAGNOSTICS")
    print("=" * 110)

    print(
        pole_df.to_string(
            index=False
        )
    )

    make_accuracy_plot(
        summary
    )

    make_component_plot(
        contribution_df
    )

    make_generalization_plot(
        summary
    )

    make_extrapolation_plot(
        extrapolation_store,
        data,
        t_eval,
    )

    make_pole_plot(
        pole_df
    )

    make_pole_recovery_scatter(
        pole_points_df
    )

    print()
    print("=" * 78)
    print("ABLATION STUDY COMPLETE")
    print("=" * 78)

def make_accuracy_plot(summary):
    split_order = [
        "Test",
        "Unseen",
        "Extrap",
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 5),
    )

    for ax, split in zip(
        axes,
        split_order,
    ):
        part = summary[
            summary["Split"] == split
        ]

        means = []
        stds = []

        for variant in VARIANTS:
            row = part[
                part["Variant"] == variant
            ]

            means.append(
                float(
                    row[
                        "TD_Mean_mean"
                    ].iloc[0]
                )
            )

            stds.append(
                float(
                    row[
                        "TD_Mean_std"
                    ].iloc[0]
                )
            )

        x = np.arange(
            len(VARIANTS)
        )

        ax.bar(
            x,
            means,
            yerr=stds,
            capsize=4,
        )

        ax.set_xticks(x)

        ax.set_xticklabels(
            [
                VARIANT_LABELS[v]
                .replace(
                    "Without ",
                    "No ",
                )
                for v in VARIANTS
            ],
            rotation=35,
            ha="right",
        )

        ax.set_ylabel(
            "Mean Trace Distance"
        )

        ax.set_title(
            split
        )

        ax.grid(
            axis="y",
            alpha=0.25,
        )

    fig.suptitle(
        "Ablation Study: Trace-Distance Comparison",
        fontsize=14,
    )

    fig.tight_layout()

    path = (
        "ablation_accuracy_comparison.png"
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"[SAVED] {path}"
    )

def make_component_plot(
    contribution_df,
):
    variants = [
        v
        for v in VARIANTS
        if v != "full"
    ]

    part = contribution_df[
        contribution_df["Variant"].isin(
            variants
        )
    ].copy()

    x = np.arange(
        len(variants)
    )

    width = 0.25

    fig, ax = plt.subplots(
        figsize=(13, 6),
    )

    ax.bar(
        x - width,
        part[
            "Test_Change_vs_Full_%"
        ],
        width,
        label="Test",
    )

    ax.bar(
        x,
        part[
            "Unseen_Change_vs_Full_%"
        ],
        width,
        label="Unseen",
    )

    ax.bar(
        x + width,
        part[
            "Extrap_Change_vs_Full_%"
        ],
        width,
        label="Extrapolation",
    )

    ax.axhline(
        0.0,
        linewidth=1,
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        [
            VARIANT_LABELS[v]
            for v in variants
        ],
        rotation=35,
        ha="right",
    )

    ax.set_ylabel(
        "Change in TD relative to Full (%)"
    )

    ax.set_title(
        "Ablated Component Effect Relative to Full Hybrid"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()

    path = (
        "ablation_component_contribution.png"
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"[SAVED] {path}"
    )

def make_generalization_plot(
    summary,
):
    x = np.arange(
        len(VARIANTS)
    )

    width = 0.36

    test_values = []
    unseen_values = []

    for variant in VARIANTS:

        test_values.append(
            float(
                summary.loc[
                    (
                        summary["Variant"]
                        == variant
                    )
                    & (
                        summary["Split"]
                        == "Test"
                    ),
                    "TD_Mean_mean",
                ].iloc[0]
            )
        )

        unseen_values.append(
            float(
                summary.loc[
                    (
                        summary["Variant"]
                        == variant
                    )
                    & (
                        summary["Split"]
                        == "Unseen"
                    ),
                    "TD_Mean_mean",
                ].iloc[0]
            )
        )

    fig, ax = plt.subplots(
        figsize=(14, 6),
    )

    ax.bar(
        x - width / 2,
        test_values,
        width,
        label="Test",
    )

    ax.bar(
        x + width / 2,
        unseen_values,
        width,
        label="Unseen",
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        [
            VARIANT_LABELS[v]
            for v in VARIANTS
        ],
        rotation=35,
        ha="right",
    )

    ax.set_ylabel(
        "Mean Trace Distance"
    )

    ax.set_title(
        "In-Distribution vs Unseen-Parameter Generalization"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()

    path = (
        "ablation_unseen_generalization.png"
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"[SAVED] {path}"
    )

def make_extrapolation_plot(
    store,
    data,
    t_eval,
):
    if not store:
        return

    seed = SEEDS[0]

    selected = []

    for variant in VARIANTS:
        key = (
            variant,
            seed,
        )

        if key in store:
            selected.append(
                (
                    variant,
                    store[key],
                )
            )

    if not selected:
        return

    first_result = selected[0][1]

    n_trunc = first_result[
        "n_trunc"
    ]

    times = t_eval.numpy()

    true_observed = (
        data["test"][0]
        .numpy()[
            ::C.OBSERVE_EVERY
        ]
    )

    prefix_times = times[
        :n_trunc
    ]

    future_times = times[
        n_trunc:
    ]

    fig, ax = plt.subplots(
        figsize=(12, 6),
    )

    ax.plot(
        prefix_times,
        true_observed[
            :n_trunc,
            2
        ],
        linewidth=2.5,
        label="Observed exact",
    )

    ax.plot(
        future_times,
        true_observed[
            n_trunc:,
            2
        ],
        linestyle="--",
        linewidth=2.0,
        label="Exact future",
    )

    for variant, result in selected:

        pred_z = (
            result["pred"][0, :, 2]
            .numpy()
        )

        ax.plot(
            future_times,
            pred_z,
            linewidth=1.6,
            label=VARIANT_LABELS[
                variant
            ],
        )

    ax.axvline(
        times[n_trunc - 1],
        linestyle=":",
        linewidth=1.5,
    )

    ax.set_xlabel(
        "Time"
    )

    ax.set_ylabel(
        "Bloch $z$"
    )

    ax.set_title(
        "Prefix-Only Long-Horizon Extrapolation Ablation"
    )

    ax.legend(
        fontsize=8,
        ncol=2,
    )

    ax.grid(
        alpha=0.25,
    )

    fig.tight_layout()

    path = (
        "ablation_extrapolation_comparison.png"
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"[SAVED] {path}"
    )

def make_pole_plot(
    pole_df,
):
    full = pole_df[
        pole_df["Variant"] == "full"
    ]

    if full.empty:
        return

    kappa = (
        full["Kappa_MAE"]
        .mean()
    )

    omega = (
        full["Omega_MAE"]
        .mean()
    )

    fig, ax = plt.subplots(
        figsize=(8, 5),
    )

    ax.bar(
        [
            "Kappa MAE",
            "Omega MAE",
        ],
        [
            kappa,
            omega,
        ],
    )

    ax.set_ylabel(
        "Mean Absolute Error"
    )

    ax.set_title(
        "Full Hybrid: Learned Pole Diagnostics"
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()

    path = (
        "ablation_pole_recovery.png"
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"[SAVED] {path}"
    )

def make_pole_recovery_scatter(
    pole_points_df,
):
    """
    Plot the individual nearest learned memory poles against the
    corresponding physical decay and frequency parameters.

    Only the full Q-MERON variant is plotted because the diagnostic
    describes the learned structured memory of the proposed model.
    The exact points are also saved in
    ablation_pole_recovery_points.csv.
    """

    full = pole_points_df[
        pole_points_df["Variant"] == "full"
    ].copy()

    if full.empty:
        print(
            "[SKIP] No full-model pole points available."
        )
        return

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 4.5),
    )

    # --------------------------------------------------------
    # Decay recovery: true kappa vs nearest learned gamma
    # --------------------------------------------------------

    ax = axes[0]

    x = full["True_Kappa"].to_numpy()
    y = full["Learned_Gamma"].to_numpy()

    ax.scatter(
        x,
        y,
        s=28,
        alpha=0.9,
    )

    lo = min(x.min(), y.min())
    hi = max(x.max(), y.max())
    pad = 0.03 * max(hi - lo, 1e-8)

    ax.plot(
        [lo - pad, hi + pad],
        [lo - pad, hi + pad],
        linestyle="--",
        linewidth=1.2,
    )

    ax.set_xlabel(
        r"true bath decay $\kappa$"
    )
    ax.set_ylabel(
        r"nearest learned memory rate $\gamma$"
    )
    ax.set_title(
        "Q-MERON nearest-pole decay diagnostic"
    )
    ax.set_xlim(
        lo - pad,
        hi + pad,
    )
    ax.set_ylim(
        lo - pad,
        hi + pad,
    )
    ax.grid(
        alpha=0.25,
    )

    ax = axes[1]

    x = full["True_Omega"].to_numpy()
    y = full["Learned_Omega"].to_numpy()

    ax.scatter(
        x,
        y,
        s=28,
        alpha=0.9,
    )

    lo = min(x.min(), y.min())
    hi = max(x.max(), y.max())
    pad = 0.03 * max(hi - lo, 1e-8)

    ax.plot(
        [lo - pad, hi + pad],
        [lo - pad, hi + pad],
        linestyle="--",
        linewidth=1.2,
    )

    ax.set_xlabel(
        r"true mode frequency $\omega$"
    )
    ax.set_ylabel(
        r"nearest learned frequency $|\Omega|$"
    )
    ax.set_title(
        "Q-MERON nearest-pole frequency diagnostic"
    )
    ax.set_xlim(
        lo - pad,
        hi + pad,
    )
    ax.set_ylim(
        lo - pad,
        hi + pad,
    )
    ax.grid(
        alpha=0.25,
    )

    fig.tight_layout()

    path = (
        "ablation_pole_recovery_scatter.png"
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"[SAVED] {path}"
    )

if __name__ == "__main__":
    main()