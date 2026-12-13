from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


HIDDEN_DIM = 512
CONDITION_DIM = 256
RESIDUAL_BLOCKS = 4
TIME_FREQUENCIES = 64


def _lecun_normal_(layer: nn.Linear) -> None:
    fan_in = layer.weight.shape[1]
    std = math.sqrt(1.0 / fan_in) / 0.87962566103423978
    nn.init.trunc_normal_(layer.weight, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class AdaLNZeroBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(HIDDEN_DIM, eps=1e-6, elementwise_affine=False)
        self.scale = nn.Linear(CONDITION_DIM, HIDDEN_DIM)
        self.bias = nn.Linear(CONDITION_DIM, HIDDEN_DIM)
        self.gate = nn.Linear(CONDITION_DIM, HIDDEN_DIM)
        self.dense_0 = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.dense_1 = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        for layer in (self.scale, self.bias, self.gate):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        _lecun_normal_(self.dense_0)
        _lecun_normal_(self.dense_1)

    def forward(self, value: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        normalized = self.norm(value)
        hidden = (1.0 + self.scale(condition)) * normalized + self.bias(condition)
        hidden = F.gelu(self.dense_0(hidden), approximate="tanh")
        hidden = self.dense_1(hidden)
        return value + self.gate(condition) * hidden


class ConditionalFlowVectorField(nn.Module):
    """Torch implementation of graphcritic ActorAdaLNZeroVectorField."""

    def __init__(self, condition_dim: int, action_dim: int):
        super().__init__()
        if condition_dim < 1 or action_dim < 1:
            raise ValueError("flow condition and action dimensions must be positive")
        self.condition_dim = int(condition_dim)
        self.action_dim = int(action_dim)
        self.time_dense_0 = nn.Linear(TIME_FREQUENCIES * 2, CONDITION_DIM)
        self.time_dense_1 = nn.Linear(CONDITION_DIM, CONDITION_DIM)
        self.condition_dense = nn.Linear(self.condition_dim + CONDITION_DIM, CONDITION_DIM)
        self.input_dense = nn.Linear(self.action_dim, HIDDEN_DIM)
        self.blocks = nn.ModuleList(AdaLNZeroBlock() for _ in range(RESIDUAL_BLOCKS))
        self.output_norm = nn.LayerNorm(HIDDEN_DIM, eps=1e-6, elementwise_affine=False)
        self.output_dense = nn.Linear(HIDDEN_DIM, self.action_dim)
        for layer in (self.time_dense_0, self.time_dense_1, self.condition_dense,
                      self.input_dense, self.output_dense):
            _lecun_normal_(layer)

    def forward(self, condition: torch.Tensor, actions: torch.Tensor,
                times: torch.Tensor) -> torch.Tensor:
        if condition.ndim != 2 or condition.shape[-1] != self.condition_dim:
            raise ValueError(f"condition must have shape (N,{self.condition_dim}), got {tuple(condition.shape)}")
        if actions.ndim != 2 or actions.shape != (len(condition), self.action_dim):
            raise ValueError(f"actions must have shape (N,{self.action_dim}), got {tuple(actions.shape)}")
        if times.ndim == 1:
            times = times[:, None]
        if times.shape != (len(condition), 1):
            raise ValueError(f"times must have shape (N,1), got {tuple(times.shape)}")
        frequency = torch.arange(TIME_FREQUENCIES, dtype=times.dtype, device=times.device)
        omega = torch.pow(torch.as_tensor(10000.0, dtype=times.dtype, device=times.device), -frequency / TIME_FREQUENCIES)
        phase = 1000.0 * times * omega[None, :]
        time_features = torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)
        time_embed = F.silu(self.time_dense_0(time_features))
        time_embed = self.time_dense_1(time_embed)
        combined = torch.cat((condition, time_embed), dim=-1)
        conditioned = F.silu(self.condition_dense(combined))
        value = self.input_dense(actions)
        for block in self.blocks:
            value = block(value, conditioned)
        return self.output_dense(self.output_norm(value))


@torch.no_grad()
def flow_sample(model: ConditionalFlowVectorField, condition: torch.Tensor,
                *, steps: int = 10,
                initial: torch.Tensor | None = None) -> torch.Tensor:
    if steps < 1:
        raise ValueError("Euler step count must be positive")
    shape = (len(condition), model.action_dim)
    if initial is None:
        value = torch.zeros(shape, dtype=condition.dtype, device=condition.device)
    else:
        value = torch.as_tensor(initial, dtype=condition.dtype, device=condition.device)
        if value.shape != shape or not torch.isfinite(value).all():
            raise ValueError(f"initial flow noise must be finite with shape {shape}, got {tuple(value.shape)}")
        value = value.clone()
    delta = 1.0 / steps
    for index in range(steps):
        time_value = torch.full((len(condition), 1), index * delta,
                                dtype=condition.dtype, device=condition.device)
        value = value + delta * model(condition, value, time_value)
    return value

