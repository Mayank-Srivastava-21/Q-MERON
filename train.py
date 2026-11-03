import os
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import config as C

from models import (
    HybridStructuredGRU,
    MarkovianNODE,
    GRUBaseline,
    TransformerBaseline,
    FCNBaseline,
    predict_states,
)


MODEL_CLASSES = {
    "hybrid": HybridStructuredGRU,
    "markov": MarkovianNODE,
    "gru": GRUBaseline,
    "transformer": TransformerBaseline,
    "fcn": FCNBaseline,
}

MODEL_NAMES = {
    "hybrid": "Hybrid Structured-GRU",
    "markov": "Markovian NODE",
    "gru": "GRU",
    "transformer": "Transformer",
    "fcn": "FCN",
}

def trajectory_loss(model, seq, params, t_eval, dt, device):
    seq = seq.to(device, non_blocking=True)
    params = params.to(device, non_blocking=True)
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

    x = torch.linspace(0.0, 1.0, T, device=device)
    weights = 1.0 + C.LONG_HORIZON_WEIGHT * x.pow(2)
    weights = weights / weights.mean()

    sq_error = (pred - target).pow(2).mean(dim=-1)
    mse = (sq_error * weights.unsqueeze(0)).mean()

    norm = torch.linalg.vector_norm(pred, dim=-1)
    phys = torch.relu(norm - 1.0).pow(2).mean()

    if T > 2:
        smooth = (pred[:, 1:] - pred[:, :-1]).pow(2).mean()
    else:
        smooth = torch.zeros((), device=device)

    pole_reg = torch.zeros((), device=device)
    if isinstance(model, HybridStructuredGRU):
        gamma, omega = model.poles(params)
        kappa = params[:, 1:2].clamp_min(1e-4)
        omega_true = params[:, 2:3].clamp_min(1e-4)

        log_gamma_ratio = torch.log(gamma / kappa)
        log_omega_ratio = torch.log(omega / omega_true)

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

    return loss, mse, phys, smooth, pole_reg


@torch.no_grad()
def evaluate_model(model, val, val_params, t_eval, dt, device):
    model.eval()

    total = 0.0
    total_mse = 0.0
    total_pole = 0.0
    count = 0

    for start in range(0, len(val), C.BATCH_SIZE):
        batch = val[start:start + C.BATCH_SIZE]
        batch_params = val_params[start:start + C.BATCH_SIZE]

        loss, mse, _, _, pole = trajectory_loss(
            model,
            batch,
            batch_params,
            t_eval,
            dt,
            device,
        )

        n = len(batch)
        total += loss.item() * n
        total_mse += mse.item() * n
        total_pole += pole.item() * n
        count += n

    return (
        total / max(1, count),
        total_mse / max(1, count),
        total_pole / max(1, count),
    )

def train_model(
    model_key,
    seed,
    train_loader,
    val,
    val_params,
    t_eval,
    dt,
    device,
):
    model = MODEL_CLASSES[model_key]().to(device)
    checkpoint = f"{model_key}_seed{seed}.pt"

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=C.LR,
        weight_decay=C.WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=C.EPOCHS,
        eta_min=C.LR * 0.05,
    )

    best = float("inf")
    best_epoch = 0
    patience_counter = 0

    print(f"[{checkpoint}] training on {device}")

    for epoch in range(1, C.EPOCHS + 1):
        model.train()

        epoch_loss = 0.0
        epoch_mse = 0.0
        epoch_pole = 0.0
        batches = 0

        for seq, params in train_loader:
            seq = seq.to(device, non_blocking=True)
            params = params.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            loss, mse, _, _, pole = trajectory_loss(
                model,
                seq,
                params,
                t_eval,
                dt,
                device,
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

        val_loss, val_mse, val_pole = evaluate_model(
            model,
            val,
            val_params,
            t_eval,
            dt,
            device,
        )

        if val_loss < best - 1e-8:
            best = val_loss
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                model.state_dict(),
                checkpoint,
            )
        else:
            patience_counter += 1

        if epoch == 1 or epoch % 20 == 0:
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"[{checkpoint}] "
                f"epoch {epoch:04d} | "
                f"train {epoch_loss / max(1, batches):.6f} | "
                f"mse {epoch_mse / max(1, batches):.6f} | "
                f"val {val_loss:.6f} | "
                f"val_mse {val_mse:.6f} | "
                f"pole {val_pole:.5f} | "
                f"best {best:.6f} @ {best_epoch:04d} | "
                f"lr {lr_now:.2e}"
            )

        if patience_counter >= C.PATIENCE:
            print(
                f"[{checkpoint}] early stopping at epoch {epoch}; "
                f"best epoch = {best_epoch}, best val = {best:.6f}"
            )
            break

    if not os.path.exists(checkpoint):
        raise RuntimeError(
            f"No checkpoint was saved for {model_key}, seed {seed}."
        )

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location=device,
            weights_only=False,
        )
    )
    model.eval()

    return model, best, best_epoch

def main():
    print("=" * 78)
    print("FAIR MULTI-BASELINE TRAINING")
    print("=" * 78)
    print(f"Device: {C.DEVICE}")
    print(f"Seeds: {C.SEEDS}")
    print(f"Models: {C.TRAIN_MODELS}")
    print(f"Observation stride: {C.OBSERVE_EVERY}")
    print(f"Maximum epochs: {C.EPOCHS}")
    print(f"Early stopping patience: {C.PATIENCE}")
    print("Same dataset, splits, loss family and seeds for all neural models")
    print("=" * 78)

    if not os.path.exists("nonmarkov_data.npz"):
        raise FileNotFoundError(
            "nonmarkov_data.npz not found. Do not regenerate it for this comparison."
        )

    data = np.load("nonmarkov_data.npz")

    times = data["times"]
    dt = float(times[1] - times[0])

    train = torch.tensor(data["train"], dtype=torch.float32)
    train_params = torch.tensor(data["train_params"], dtype=torch.float32)
    val = torch.tensor(data["val"], dtype=torch.float32)
    val_params = torch.tensor(data["val_params"], dtype=torch.float32)

    t_eval = torch.tensor(
        times[::C.OBSERVE_EVERY],
        dtype=torch.float32,
    )

    print(f"Training trajectories: {len(train)}")
    print(f"Validation trajectories: {len(val)}")
    print(f"Evaluation time points: {len(t_eval)}")
    print(f"Physical dt: {dt:.6f}")

    for seed in C.SEEDS:
        print("\n" + "=" * 78)
        print(f"SEED {seed}")
        print("=" * 78)

        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        for model_key in C.TRAIN_MODELS:
            torch.manual_seed(seed)
            np.random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            generator = torch.Generator()
            generator.manual_seed(seed)

            loader = DataLoader(
                TensorDataset(train, train_params),
                batch_size=C.BATCH_SIZE,
                shuffle=True,
                generator=generator,
                pin_memory=(C.DEVICE.type == "cuda"),
                num_workers=0,
            )
            print("\n" + "-" * 70)
            print(f"MODEL: {MODEL_NAMES[model_key]} | SEED: {seed}")
            print("-" * 70)

            checkpoint = f"{model_key}_seed{seed}.pt"
            if os.path.exists(checkpoint):
                os.remove(checkpoint)

            train_model(
                model_key,
                seed,
                loader,
                val,
                val_params,
                t_eval,
                dt,
                C.DEVICE,
            )

    print("\n" + "=" * 78)
    print("TRAINING COMPLETE")
    print("=" * 78)
    for seed in C.SEEDS:
        for model_key in C.TRAIN_MODELS:
            print(f"  {model_key}_seed{seed}.pt")


if __name__ == "__main__":
    main()