import os
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C

from models import (
    HybridStructuredGRU,
    MarkovianNODE,
    GRUBaseline,
    TransformerBaseline,
    FCNBaseline,
    predict_states,
    predict_extrapolation,
)

MODEL_CLASSES = {
    "Hybrid Structured-GRU": HybridStructuredGRU,
    "Markovian NODE": MarkovianNODE,
    "GRU": GRUBaseline,
    "Transformer": TransformerBaseline,
    "FCN": FCNBaseline,
}

MODEL_PREFIX = {
    "Hybrid Structured-GRU": "hybrid",
    "Markovian NODE": "markov",
    "GRU": "gru",
    "Transformer": "transformer",
    "FCN": "fcn",
}

MODEL_ORDER = [
    "Hybrid Structured-GRU",
    "Markovian NODE",
    "GRU",
    "Transformer",
    "FCN",
]

def load_model(name, seed):
    prefix = MODEL_PREFIX[name]
    path = f"{prefix}_seed{seed}.pt"

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing checkpoint {path}. "
            f"Run the new train.py first so every model is trained "
            f"with the same protocol."
        )

    model = MODEL_CLASSES[name]().to(C.DEVICE)

    state = torch.load(
        path,
        map_location=C.DEVICE,
        weights_only=False,
    )

    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    model.load_state_dict(state)
    model.eval()
    return model

def trace_distance(pred, target):
    return 0.5 * torch.linalg.vector_norm(
        pred - target,
        dim=-1,
    )


def physical_violation_percent(pred, threshold=1.05):
    norms = torch.linalg.vector_norm(pred, dim=-1)
    return (
        (norms > threshold).float().mean().item() * 100.0
    )


def split_memory_metrics(pred, target, params):
    kappas = params[:, 1].cpu().numpy()

    short_mask = kappas > 0.25
    long_mask = kappas <= 0.25

    short = np.nan
    long = np.nan

    if short_mask.any():
        short = trace_distance(
            pred[short_mask],
            target[short_mask],
        ).mean().item()

    if long_mask.any():
        long = trace_distance(
            pred[long_mask],
            target[long_mask],
        ).mean().item()

    return short, long


def blp_measure(t, D):
    dD = np.diff(D)
    dt = np.diff(t)
    return float(
        np.sum(np.maximum(dD, 0.0) * dt)
    )

def load_data():
    if not os.path.exists("nonmarkov_data.npz"):
        raise FileNotFoundError(
            "nonmarkov_data.npz not found."
        )

    data = np.load("nonmarkov_data.npz")

    times = data["times"]
    dt = float(times[1] - times[0])

    test = torch.tensor(data["test"], dtype=torch.float32)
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

    raw_blp_params = torch.tensor(
        data["blp_params"],
        dtype=torch.float32,
    )

    if raw_blp_params.ndim == 1:
        blp_params = raw_blp_params.unsqueeze(0).repeat(2, 1)
    elif raw_blp_params.ndim == 2 and raw_blp_params.shape[0] == 1:
        blp_params = raw_blp_params.repeat(2, 1)
    elif raw_blp_params.ndim == 2 and raw_blp_params.shape[0] == 2:
        blp_params = raw_blp_params
    else:
        raise ValueError(
            f"Unexpected blp_params shape: {tuple(raw_blp_params.shape)}"
        )

    return (
        times,
        dt,
        test,
        test_params,
        unseen,
        unseen_params,
        blp_states,
        blp_params,
    )

def evaluate_split(model, seqs, params, t_eval, dt):
    with torch.no_grad():
        pred, target, _ = predict_states(
            model,
            seqs,
            params,
            t_eval,
            dt,
            C.DEVICE,
        )

    pred = pred.cpu()
    target = target.cpu()

    td = trace_distance(pred, target).mean().item()
    short, long = split_memory_metrics(
        pred,
        target,
        params,
    )
    violation = physical_violation_percent(pred)

    return {
        "pred": pred,
        "target": target,
        "TD_Mean": td,
        "TD_ShortMemory": short,
        "TD_LongMemory": long,
        "Phys_Violation_%": violation,
    }

def evaluate_extrapolation(model, seqs, params, t_eval, dt):
    n_trunc = int(
        len(t_eval) * C.EXTRAP_FRACTION
    )

    if not (0 < n_trunc < len(t_eval)):
        raise ValueError(
            "EXTRAP_FRACTION must leave both a prefix and a future interval."
        )

    with torch.no_grad():
        pred, target = predict_extrapolation(
            model,
            seqs,
            params,
            t_eval,
            n_trunc,
            dt,
            C.DEVICE,
        )

    pred = pred.cpu()
    target = target.cpu()

    return {
        "pred": pred,
        "target": target,
        "TD_Mean": trace_distance(pred, target).mean().item(),
        "Phys_Violation_%": physical_violation_percent(pred),
        "n_trunc": n_trunc,
    }

def evaluate_blp(model, blp_states, blp_params, t_eval, dt):

    initial_states = blp_states[:, :1, :]

    with torch.no_grad():
        pred, _, _ = predict_states(
            model,
            initial_states,
            blp_params,
            t_eval,
            dt,
            C.DEVICE,
        )

    pred = pred.cpu()

    D = (
        0.5
        * torch.linalg.vector_norm(
            pred[0] - pred[1],
            dim=-1,
        )
        .numpy()
    )

    return blp_measure(t_eval.numpy(), D), D

def evaluate_hybrid_poles(hybrid_models, test_params):
    gamma_all = []
    omega_all = []

    for model in hybrid_models:
        with torch.no_grad():
            gamma, omega = model.poles(
                test_params.to(C.DEVICE)
            )

        gamma_all.append(gamma.cpu().numpy())
        omega_all.append(omega.cpu().numpy())

    gamma_mean = np.stack(gamma_all, axis=0).mean(axis=0)
    omega_mean = np.stack(omega_all, axis=0).mean(axis=0)

    kappa = test_params[:, 1].numpy()
    true_omega = test_params[:, 2].numpy()

    best_gamma = np.zeros_like(kappa)
    best_omega = np.zeros_like(true_omega)

    for i in range(len(kappa)):
        distance = (
            (gamma_mean[i] - kappa[i]) ** 2
            + (omega_mean[i] - true_omega[i]) ** 2
        )
        j = np.argmin(distance)
        best_gamma[i] = gamma_mean[i, j]
        best_omega[i] = omega_mean[i, j]

    return {
        "true_kappa": kappa,
        "pred_kappa": best_gamma,
        "true_omega": true_omega,
        "pred_omega": best_omega,
        "kappa_mae": float(np.mean(np.abs(best_gamma - kappa))),
        "omega_mae": float(np.mean(np.abs(best_omega - true_omega))),
    }

def save_pole_figure(info):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    k = info["true_kappa"]
    kp = info["pred_kappa"]
    w = info["true_omega"]
    wp = info["pred_omega"]

    axes[0].scatter(k, kp, s=18)
    lo = min(k.min(), kp.min())
    hi = max(k.max(), kp.max())
    axes[0].plot([lo, hi], [lo, hi], "k--", lw=1)
    axes[0].set_xlabel(r"true bath decay $\kappa$")
    axes[0].set_ylabel(r"nearest learned memory rate $\gamma$")
    axes[0].set_title("Hybrid nearest-pole decay diagnostic")

    axes[1].scatter(w, wp, s=18)
    lo = min(w.min(), wp.min())
    hi = max(w.max(), wp.max())
    axes[1].plot([lo, hi], [lo, hi], "k--", lw=1)
    axes[1].set_xlabel(r"true mode frequency $\omega$")
    axes[1].set_ylabel(r"nearest learned frequency $|\omega|$")
    axes[1].set_title("Hybrid nearest-pole frequency diagnostic")

    fig.tight_layout()
    fig.savefig("fig_hybrid_physical_insight.png", dpi=300)
    plt.close(fig)

    pole_df = pd.DataFrame(
        {
            "True_Kappa": k,
            "Learned_Gamma": kp,
            "Kappa_Absolute_Error": np.abs(kp - k),
            "True_Omega": w,
            "Learned_Omega": wp,
            "Omega_Absolute_Error": np.abs(wp - w),
        }
    )

    pole_df.to_csv(
        "fig_hybrid_physical_insight.csv",
        index=False,
    )


def save_model_comparison(df):
    splits = ["Test", "Unseen", "Extrap"]
    means = []
    stds = []

    for split in splits:
        sub = df[df["Split"] == split]
        grouped = sub.groupby("Model")["TD_Mean"]
        means.append(grouped.mean())
        stds.append(grouped.std().fillna(0.0))

    x = np.arange(len(MODEL_ORDER))
    width = 0.24

    fig, ax = plt.subplots(figsize=(12, 5.5))

    for i, split in enumerate(splits):
        vals = [means[i].get(m, np.nan) for m in MODEL_ORDER]
        errs = [stds[i].get(m, 0.0) for m in MODEL_ORDER]
        ax.bar(
            x + (i - 1) * width,
            vals,
            width,
            yerr=errs,
            capsize=3,
            label=split,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_ORDER, rotation=15, ha="right")
    ax.set_ylabel("Mean trace distance")
    ax.set_title("Fair comparison across test, unseen and true extrapolation")
    ax.legend()
    fig.tight_layout()
    fig.savefig("fig_model_comparison.png", dpi=300)
    plt.close(fig)


def save_extrapolation_comparison(
    models_seed0,
    seq,
    params,
    t_eval,
    dt,
):
    n_trunc = int(len(t_eval) * C.EXTRAP_FRACTION)

    exact = seq[0, ::C.OBSERVE_EVERY, :].cpu()

    plt.figure(figsize=(10, 5.5))

    plt.plot(
        t_eval.numpy()[:n_trunc],
        exact[:n_trunc, 2].numpy(),
        "ko",
        ms=3,
        label="Observed exact data",
    )

    plt.plot(
        t_eval.numpy()[n_trunc:],
        exact[n_trunc:, 2].numpy(),
        "k.",
        ms=3,
        label="Future exact data",
    )

    line_styles = {
        "Hybrid Structured-GRU": "r-",
        "Markovian NODE": "b--",
        "GRU": "g-.",
        "Transformer": "m:",
        "FCN": "c-",
    }

    for name in MODEL_ORDER:
        model = models_seed0[name]
        with torch.no_grad():
            pred, target = predict_extrapolation(
                model,
                seq,
                params,
                t_eval,
                n_trunc,
                dt,
                C.DEVICE,
            )

        plt.plot(
            t_eval.numpy()[n_trunc:],
            pred[0, :, 2].cpu().numpy(),
            line_styles[name],
            lw=2 if name == "Hybrid Structured-GRU" else 1.5,
            label=name,
        )

    plt.axvline(
        t_eval.numpy()[n_trunc - 1],
        color="gray",
        ls=":",
        label="Extrapolation boundary",
    )

    plt.title("True prefix-only long-time extrapolation comparison")
    plt.xlabel("Time")
    plt.ylabel(r"$\langle\sigma_z\rangle$")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("fig_extrapolation_comparison.png", dpi=300)
    plt.close()

def main():
    print("=" * 78)
    print("FAIR MULTI-MODEL EVALUATION")
    print("=" * 78)
    print(f"Device: {C.DEVICE}")
    print(f"Seeds: {C.SEEDS}")
    print(f"Observation stride: {C.OBSERVE_EVERY}")
    print("Models: Hybrid + Markovian NODE + GRU + Transformer + FCN")
    print("Evaluation uses the same dataset and TRUE prefix-only extrapolation")
    print("=" * 78)

    (
        times,
        dt,
        test,
        test_params,
        unseen,
        unseen_params,
        blp_states,
        blp_params,
    ) = load_data()

    t_eval = torch.tensor(
        times[::C.OBSERVE_EVERY],
        dtype=torch.float32,
    )

    print(f"Full simulator steps: {len(times)}")
    print(f"Evaluation steps: {len(t_eval)}")
    print(f"Physical dt: {dt:.6f}")

    all_models = {name: {} for name in MODEL_ORDER}

    print("\nLoading checkpoints...")
    for seed in C.SEEDS:
        for name in MODEL_ORDER:
            model = load_model(name, seed)
            all_models[name][seed] = model
            print(f"  Loaded {MODEL_PREFIX[name]}_seed{seed}.pt")

    results = []
    hybrid_models = []

    for seed in C.SEEDS:
        print("\n" + "-" * 78)
        print(f"EVALUATING SEED {seed}")
        print("-" * 78)

        for name in MODEL_ORDER:
            model = all_models[name][seed]

            test_result = evaluate_split(
                model,
                test,
                test_params,
                t_eval,
                dt,
            )

            unseen_result = evaluate_split(
                model,
                unseen,
                unseen_params,
                t_eval,
                dt,
            )

            extrap_result = evaluate_extrapolation(
                model,
                test,
                test_params,
                t_eval,
                dt,
            )

            blp_value, _ = evaluate_blp(
                model,
                blp_states,
                blp_params,
                t_eval,
                dt,
            )

            print(f"\n{name}")
            print(
                f"  Test   TD = {test_result['TD_Mean']:.6f} | "
                f"short = {test_result['TD_ShortMemory']:.6f} | "
                f"long = {test_result['TD_LongMemory']:.6f} | "
                f"viol = {test_result['Phys_Violation_%']:.3f}%"
            )
            print(
                f"  Unseen TD = {unseen_result['TD_Mean']:.6f} | "
                f"viol = {unseen_result['Phys_Violation_%']:.3f}%"
            )
            print(
                f"  Extrap TD = {extrap_result['TD_Mean']:.6f} | "
                f"viol = {extrap_result['Phys_Violation_%']:.3f}%"
            )
            print(
                f"  BLP fixed-pair = {blp_value:.6f}"
            )

            for split, result in [
                ("Test", test_result),
                ("Unseen", unseen_result),
                ("Extrap", extrap_result),
            ]:
                results.append({
                    "Model": name,
                    "Seed": seed,
                    "Split": split,
                    "TD_Mean": result["TD_Mean"],
                    "TD_ShortMemory": result.get("TD_ShortMemory", np.nan),
                    "TD_LongMemory": result.get("TD_LongMemory", np.nan),
                    "Phys_Violation_%": result["Phys_Violation_%"],
                })

            results.append({
                "Model": name,
                "Seed": seed,
                "Split": "BLP_FixedPair",
                "TD_Mean": blp_value,
                "TD_ShortMemory": np.nan,
                "TD_LongMemory": np.nan,
                "Phys_Violation_%": np.nan,
            })

            if name == "Hybrid Structured-GRU":
                hybrid_models.append(model)

    exact_pair = (
        blp_states[:, ::C.OBSERVE_EVERY, :]
        [:, :len(t_eval), :]
        .numpy()
    )

    exact_D = 0.5 * np.linalg.norm(
        exact_pair[0] - exact_pair[1],
        axis=-1,
    )

    exact_blp = blp_measure(
        t_eval.numpy(),
        exact_D,
    )

    results.append({
        "Model": "Exact data",
        "Seed": -1,
        "Split": "BLP_FixedPair",
        "TD_Mean": exact_blp,
        "TD_ShortMemory": np.nan,
        "TD_LongMemory": np.nan,
        "Phys_Violation_%": np.nan,
    })

    print("\n" + "-" * 78)
    print(f"Exact-data fixed-pair BLP = {exact_blp:.6f}")
    print("-" * 78)

    pole_info = evaluate_hybrid_poles(
        hybrid_models,
        test_params,
    )

    print("\nHYBRID POLE DIAGNOSTIC")
    print(
        f"  Nearest-pole kappa MAE = {pole_info['kappa_mae']:.6f}"
    )
    print(
        f"  Nearest-pole omega MAE = {pole_info['omega_mae']:.6f}"
    )

    save_pole_figure(pole_info)

    df = pd.DataFrame(results)
    df.to_csv("results_all_models.csv", index=False)

    eval_df = df[df["Split"].isin(["Test", "Unseen", "Extrap"])].copy()

    summary = (
        eval_df.groupby(["Model", "Split"])["TD_Mean"]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary_pivot = summary.pivot(
        index="Model",
        columns="Split",
        values=["mean", "std"],
    )

    summary_pivot.to_csv("summary_all_models.csv")

    print("\n" + "=" * 78)
    print("FINAL FAIR COMPARISON")
    print("=" * 78)

    for name in MODEL_ORDER:
        print(f"\n{name}")
        for split in ["Test", "Unseen", "Extrap"]:
            sub = eval_df[
                (eval_df["Model"] == name)
                & (eval_df["Split"] == split)
            ]
            mean = sub["TD_Mean"].mean()
            std = sub["TD_Mean"].std()
            violation = sub["Phys_Violation_%"].mean()
            print(
                f"  {split:7s}: "
                f"TD = {mean:.6f} +/- {std:.6f} | "
                f"violation = {violation:.3f}%"
            )

    seed0_models = {
        name: all_models[name][C.SEEDS[0]]
        for name in MODEL_ORDER
    }

    save_extrapolation_comparison(
        seed0_models,
        test[:1],
        test_params[:1],
        t_eval,
        dt,
    )

    save_model_comparison(df)

    print("\n" + "=" * 78)
    print("SAVED FILES")
    print("=" * 78)
    print("  results_all_models.csv")
    print("  summary_all_models.csv")
    print("  fig_model_comparison.png")
    print("  fig_extrapolation_comparison.png")
    print("  fig_hybrid_physical_insight.png")
    print("  fig_hybrid_physical_insight.csv")
    print("=" * 78)


if __name__ == "__main__":
    main()