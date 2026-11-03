import torch
import torch.nn as nn
import torch.nn.functional as F
import config as C

class HybridStructuredGRU(nn.Module):
    def __init__(
        self,
        state_dim=C.STATE_DIM,
        n_pairs=C.N_PAIRS,
        hidden=C.HIDDEN,
        gru_hidden=C.GRU_HIDDEN,
        cond_dim=C.COND_DIM,
    ):
        super().__init__()

        self.state_dim = state_dim
        self.n_pairs = n_pairs
        self.latent_dim = 2 * n_pairs
        self.hidden_size = gru_hidden
        self.cond_dim = cond_dim

        mode_offsets = torch.linspace(
            -0.22,
            0.22,
            n_pairs,
        )
        self.register_buffer(
            "mode_offsets",
            mode_offsets,
        )

        self.raw_gamma_delta = nn.Parameter(
            torch.zeros(n_pairs)
        )
        self.raw_omega_delta = nn.Parameter(
            torch.zeros(n_pairs)
        )

        self.pole_net = nn.Sequential(
            nn.Linear(cond_dim, 48),
            nn.Tanh(),
            nn.Linear(48, 48),
            nn.Tanh(),
            nn.Linear(48, 2 * n_pairs),
        )

        nn.init.zeros_(self.pole_net[-1].weight)
        nn.init.zeros_(self.pole_net[-1].bias)

        self.memory_input = nn.Sequential(
            nn.Linear(state_dim + cond_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, self.latent_dim),
        )

        self.memory_encoder = nn.Sequential(
            nn.Linear(self.latent_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden // 2),
            nn.Tanh(),
        )

        memory_features = hidden // 2

        self.gru = nn.GRUCell(
            state_dim + cond_dim + memory_features,
            gru_hidden,
        )

        self.gru_readout = nn.Sequential(
            nn.Linear(gru_hidden + memory_features + cond_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, state_dim),
        )

        self.memory_residual = nn.Sequential(
            nn.Linear(
                state_dim + memory_features + cond_dim,
                hidden // 2,
            ),
            nn.Tanh(),
            nn.Linear(hidden // 2, state_dim),
        )

        nn.init.zeros_(self.memory_residual[-1].weight)
        nn.init.zeros_(self.memory_residual[-1].bias)

        self.raw_residual_scale = nn.Parameter(
            torch.tensor(-1.5)
        )

    def poles(self, p):
        if p.ndim == 1:
            p = p.unsqueeze(0)

        adaptive = self.pole_net(p)

        gamma_delta_net = adaptive[:, :self.n_pairs]
        omega_delta_net = adaptive[:, self.n_pairs:]

        kappa = torch.clamp(
            p[:, 1:2],
            min=1e-4,
        )
        omega_phys = torch.clamp(
            p[:, 2:3],
            min=1e-4,
        )

        gamma_correction = (
            0.10 * torch.tanh(
                self.raw_gamma_delta.unsqueeze(0)
                + gamma_delta_net
            )
        )

        gamma = kappa * torch.exp(
            gamma_correction
        )

        omega_correction = (
            self.mode_offsets.unsqueeze(0)
            + 0.10 * torch.tanh(
                self.raw_omega_delta.unsqueeze(0)
                + omega_delta_net
            )
        )

        omega = omega_phys * torch.exp(
            omega_correction
        )

        return gamma, omega

    def step(self, r, p, z, h, dt):
        gamma, omega = self.poles(p)

        h_pairs = h.view(-1, self.n_pairs, 2)

        forcing = self.memory_input(
            torch.cat([r, p], dim=1)
        ).view(-1, self.n_pairs, 2)

        decay = torch.exp(-gamma * dt)
        angle = omega * dt

        c = torch.cos(angle)
        s = torch.sin(angle)

        h1 = h_pairs[:, :, 0]
        h2 = h_pairs[:, :, 1]

        new_h1 = (
            decay * (c * h1 + s * h2)
            + dt * forcing[:, :, 0]
        )

        new_h2 = (
            decay * (-s * h1 + c * h2)
            + dt * forcing[:, :, 1]
        )

        h_new = torch.stack(
            [new_h1, new_h2],
            dim=-1,
        ).reshape(-1, self.latent_dim)

        m = self.memory_encoder(h_new)

        gru_input = torch.cat(
            [r, p, m],
            dim=1,
        )

        z_new = self.gru(
            gru_input,
            z,
        )

        readout_input = torch.cat(
            [z_new, m, p],
            dim=1,
        )

        r_gru = self.gru_readout(
            readout_input
        )

        residual_input = torch.cat(
            [r, m, p],
            dim=1,
        )

        residual_scale = 0.15 * torch.sigmoid(
            self.raw_residual_scale
        )

        residual = (
            residual_scale
            * self.memory_residual(residual_input)
        )

        r_next = r_gru + residual

        norm = torch.linalg.vector_norm(
            r_next,
            dim=1,
            keepdim=True,
        )

        scale = torch.clamp(
            1.0 / torch.clamp(norm, min=1.0),
            max=1.0,
        )

        r_next = r_next * scale

        return r_next, z_new, h_new, residual_scale

    def rollout(self, r0, p, t_eval):
        B = r0.shape[0]

        z = torch.zeros(
            B,
            self.hidden_size,
            device=r0.device,
            dtype=r0.dtype,
        )

        h = torch.zeros(
            B,
            self.latent_dim,
            device=r0.device,
            dtype=r0.dtype,
        )

        r = r0
        outs = [r]

        dt = float(
            (t_eval[1] - t_eval[0]).item()
        ) if len(t_eval) > 1 else C.DT

        for _ in range(len(t_eval) - 1):
            r, z, h, _ = self.step(
                r,
                p,
                z,
                h,
                dt,
            )
            outs.append(r)

        return torch.stack(outs, dim=0)

    def forecast_from_prefix(
        self,
        prefix,
        p,
        n_future,
        dt,
    ):
        B = prefix.shape[0]

        z = torch.zeros(
            B,
            self.hidden_size,
            device=prefix.device,
            dtype=prefix.dtype,
        )

        h = torch.zeros(
            B,
            self.latent_dim,
            device=prefix.device,
            dtype=prefix.dtype,
        )

        for j in range(prefix.shape[1] - 1):
            _, z, h, _ = self.step(
                prefix[:, j],
                p,
                z,
                h,
                dt,
            )

        r = prefix[:, -1]
        future = []

        for _ in range(n_future):
            r, z, h, _ = self.step(
                r,
                p,
                z,
                h,
                dt,
            )
            future.append(r)

        return torch.stack(future, dim=1)

    def gate_values(self, r, p, z, h):
        return torch.full(
            (r.shape[0], 1),
            1.0,
            device=r.device,
            dtype=r.dtype,
        )

class MarkovianNODE(nn.Module):

    def __init__(
        self,
        state_dim=C.STATE_DIM,
        hidden=C.HIDDEN,
        cond_dim=C.COND_DIM,
    ):
        super().__init__()

        self.state_dim = state_dim
        self.latent_dim = 0

        self.f_sys = nn.Sequential(
            nn.Linear(state_dim + cond_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, state_dim),
        )

        nn.init.zeros_(self.f_sys[-1].weight)
        nn.init.zeros_(self.f_sys[-1].bias)

    def forward(self, t, y, p):
        return self.f_sys(
            torch.cat([y, p], dim=1)
        )

class GRUBaseline(nn.Module):

    def __init__(
        self,
        state_dim=C.STATE_DIM,
        hidden=C.HIDDEN,
        cond_dim=C.COND_DIM,
    ):
        super().__init__()

        self.state_dim = state_dim
        self.latent_dim = 0
        self.hidden_size = hidden

        self.gru = nn.GRUCell(
            state_dim + cond_dim,
            hidden,
        )

        self.out = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, state_dim),
        )

    def rollout(self, r0, p, t_eval):
        B = r0.shape[0]

        h = torch.zeros(
            B,
            self.hidden_size,
            device=r0.device,
            dtype=r0.dtype,
        )

        r = r0
        outs = [r]

        for _ in range(len(t_eval) - 1):
            h = self.gru(
                torch.cat([r, p], dim=1),
                h,
            )
            r = self.out(h)
            outs.append(r)

        return torch.stack(outs, dim=0)

    def forecast_from_prefix(
        self,
        prefix,
        p,
        n_future,
        dt,
    ):
        B = prefix.shape[0]

        h = torch.zeros(
            B,
            self.hidden_size,
            device=prefix.device,
            dtype=prefix.dtype,
        )

        for j in range(prefix.shape[1] - 1):
            h = self.gru(
                torch.cat([prefix[:, j], p], dim=1),
                h,
            )

        r = prefix[:, -1]
        future = []

        for _ in range(n_future):
            h = self.gru(
                torch.cat([r, p], dim=1),
                h,
            )
            r = self.out(h)
            future.append(r)

        return torch.stack(future, dim=1)

class TransformerBaseline(nn.Module):

    def __init__(
        self,
        state_dim=C.STATE_DIM,
        hidden=C.HIDDEN,
        cond_dim=C.COND_DIM,
    ):
        super().__init__()

        self.state_dim = state_dim
        self.latent_dim = 0

        self.input_proj = nn.Linear(
            state_dim + cond_dim,
            hidden,
        )

        enc = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=hidden * 2,
            batch_first=True,
            dropout=0.0,
        )

        self.transformer = nn.TransformerEncoder(
            enc,
            num_layers=2,
        )

        self.out = nn.Linear(
            hidden,
            state_dim,
        )

    def rollout(self, r0, p, t_eval):
        history = torch.cat(
            [r0, p],
            dim=1,
        ).unsqueeze(1)

        outs = [r0]

        for _ in range(len(t_eval) - 1):
            h = self.input_proj(history)
            h = self.transformer(h)

            r_next = self.out(h[:, -1, :])
            outs.append(r_next)

            history = torch.cat(
                [
                    history,
                    torch.cat([r_next, p], dim=1).unsqueeze(1),
                ],
                dim=1,
            )

            if history.shape[1] > 20:
                history = history[:, -20:, :]

        return torch.stack(outs, dim=0)

    def forecast_from_prefix(
        self,
        prefix,
        p,
        n_future,
        dt,
    ):
        history = torch.cat(
            [
                prefix,
                p.unsqueeze(1).repeat(1, prefix.shape[1], 1),
            ],
            dim=2,
        )

        history = history[:, -20:, :]

        future = []
        r = prefix[:, -1]

        for _ in range(n_future):
            h = self.input_proj(history)
            h = self.transformer(h)

            r = self.out(h[:, -1, :])
            future.append(r)

            history = torch.cat(
                [
                    history,
                    torch.cat([r, p], dim=1).unsqueeze(1),
                ],
                dim=1,
            )

            history = history[:, -20:, :]

        return torch.stack(future, dim=1)

class FCNBaseline(nn.Module):

    def __init__(
        self,
        state_dim=C.STATE_DIM,
        hidden=C.HIDDEN,
        cond_dim=C.COND_DIM,
        window=10,
    ):
        super().__init__()

        self.state_dim = state_dim
        self.latent_dim = 0
        self.window = window

        self.net = nn.Sequential(
            nn.Linear(
                state_dim * window + cond_dim,
                hidden,
            ),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, state_dim),
        )

    def rollout(self, r0, p, t_eval):
        B = r0.shape[0]

        history = (
            r0.unsqueeze(1)
            .repeat(1, self.window, 1)
        )

        outs = [r0]

        for _ in range(len(t_eval) - 1):
            r_next = self.net(
                torch.cat(
                    [history.reshape(B, -1), p],
                    dim=1,
                )
            )

            outs.append(r_next)

            history = torch.cat(
                [
                    history[:, 1:, :],
                    r_next.unsqueeze(1),
                ],
                dim=1,
            )

        return torch.stack(outs, dim=0)

    def forecast_from_prefix(
        self,
        prefix,
        p,
        n_future,
        dt,
    ):
        B = prefix.shape[0]

        if prefix.shape[1] >= self.window:
            history = prefix[:, -self.window:].clone()
        else:
            history = prefix[:, -1:].repeat(
                1,
                self.window,
                1,
            )

        future = []

        for _ in range(n_future):
            r = self.net(
                torch.cat(
                    [history.reshape(B, -1), p],
                    dim=1,
                )
            )

            future.append(r)

            history = torch.cat(
                [
                    history[:, 1:],
                    r.unsqueeze(1),
                ],
                dim=1,
            )

        return torch.stack(future, dim=1)

def odeint_fixed(func, y0, t_eval, dt, p):
    ys = [y0]
    y = y0

    current = float(t_eval[0].item())
    internal_dt = C.INTERNAL_DT

    for t_next in t_eval[1:]:
        target = float(t_next.item())

        n_steps = max(
            1,
            int(round(
                (target - current) / internal_dt
            )),
        )

        h = (target - current) / n_steps

        for k in range(n_steps):
            t = current + k * h

            k1 = func(t, y, p)
            k2 = func(t + 0.5 * h, y + 0.5 * h * k1, p)
            k3 = func(t + 0.5 * h, y + 0.5 * h * k2, p)
            k4 = func(t + h, y + h * k3, p)

            y = y + (h / 6.0) * (
                k1 + 2.0 * k2 + 2.0 * k3 + k4
            )

        ys.append(y)
        current = target

    return torch.stack(ys, dim=0)

def predict_states(
    model,
    seq,
    params,
    t_eval,
    dt,
    device,
):
    seq = seq.to(device)
    params = params.to(device)

    n_obs = t_eval.shape[0]

    target = (
        seq[:, ::C.OBSERVE_EVERY, :C.STATE_DIM]
        [:, :n_obs, :]
    )

    r0 = seq[:, 0, :C.STATE_DIM]

    if hasattr(model, "rollout"):
        pred = model.rollout(
            r0,
            params,
            t_eval.to(device),
        )

        r_pred = pred.permute(1, 0, 2).contiguous()

    else:
        pred = odeint_fixed(
            model,
            r0,
            t_eval.to(device),
            dt,
            params,
        )

        r_pred = (
            pred[..., :C.STATE_DIM]
            .permute(1, 0, 2)
            .contiguous()
        )

    return r_pred, target, None

@torch.no_grad()
def predict_extrapolation(
    model,
    seq,
    params,
    t_eval,
    n_trunc,
    dt,
    device,
):
    seq = seq.to(device)
    params = params.to(device)

    observed = seq[
        :,
        ::C.OBSERVE_EVERY,
        :C.STATE_DIM,
    ]

    prefix = observed[:, :n_trunc, :]
    n_future = observed.shape[1] - n_trunc

    if hasattr(model, "forecast_from_prefix"):
        pred = model.forecast_from_prefix(
            prefix,
            params,
            n_future,
            dt * C.OBSERVE_EVERY,
        )

        target = observed[:, n_trunc:, :]
        return pred, target

    t_segment = t_eval[n_trunc - 1:]
    y0 = prefix[:, -1]

    pred_full = odeint_fixed(
        model,
        y0,
        t_segment.to(device),
        dt,
        params,
    )

    pred = pred_full[1:].permute(1, 0, 2).contiguous()
    target = observed[:, n_trunc:, :]

    return pred, target