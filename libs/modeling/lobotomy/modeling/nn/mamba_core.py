"""Shared Mamba-2 kernels used by the ``mamba2`` sequence mixer and experimental H-Nets.

These reference implementations were extracted from the experimental H-Net
implementation so both consumers can share them without the mainline modeling
package depending on the experiments package.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        return (
            x.float()
            * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
            * self.weight.float()
        ).to(x.dtype)


class Mamba2(nn.Module):
    def __init__(
        self,
        width,
        *,
        state_size=128,
        head_dim=64,
        expand=2,
        groups=1,
        conv_size=4,
        backend="auto",
        norm_before_gate=False,
    ):
        super().__init__()
        self.width, self.inner = width, width * expand
        if self.inner % head_dim or (self.inner // head_dim) % groups:
            raise ValueError("Mamba-2 width/head/group dimensions are incompatible")
        if min(state_size, head_dim, groups, conv_size) < 1 or backend not in (
            "auto",
            "torch",
            "fla",
        ):
            raise ValueError("Invalid Mamba-2 configuration")
        self.heads, self.head_dim = self.inner // head_dim, head_dim
        self.state_size, self.groups, self.conv_size = state_size, groups, conv_size
        self.backend = backend
        self.norm_before_gate = norm_before_gate
        self.conv_dim = self.inner + 2 * groups * state_size
        self.in_proj = nn.Linear(width, self.inner + self.conv_dim + self.heads, bias=False)
        self.conv_weight = nn.Parameter(torch.empty(self.conv_dim, conv_size))
        self.conv_bias = nn.Parameter(torch.zeros(self.conv_dim))
        self.A_log = nn.Parameter(torch.empty(self.heads))
        self.dt_bias = nn.Parameter(torch.empty(self.heads))
        self.D = nn.Parameter(torch.ones(self.heads))
        self.norm = RMSNorm(self.inner)
        self.out_proj = nn.Linear(self.inner, width, bias=False)
        for p in (self.A_log, self.dt_bias, self.D):
            p._no_weight_decay = True
        self.reset_parameters()

    def reset_parameters(self):
        for parameter in (self.A_log, self.dt_bias, self.D):
            parameter._no_weight_decay = True
        with torch.no_grad():
            nn.init.uniform_(
                self.conv_weight, -1 / math.sqrt(self.conv_size), 1 / math.sqrt(self.conv_size)
            )
            self.conv_bias.zero_()
            self.A_log.copy_(torch.empty_like(self.A_log).uniform_(1, 16).log())
            dt = torch.empty_like(self.dt_bias).uniform_(math.log(0.001), math.log(0.1)).exp()
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            self.D.fill_(1)

    def forward(self, x, state=None, use_cache=False):
        batch, length, _ = x.shape
        if not length:
            return x, state
        gate, conv, dt = self.in_proj(x).split([self.inner, self.conv_dim, self.heads], -1)
        previous = (
            conv.new_zeros(batch, self.conv_dim, self.conv_size - 1)
            if state is None
            else state["conv"]
        )
        conv_input = torch.cat((previous, conv.transpose(1, 2)), -1)
        conv_state = (
            conv_input[:, :, -(self.conv_size - 1) :]
            if self.conv_size > 1
            else conv_input[:, :, :0]
        )
        use_fla = self.backend == "fla" or (self.backend == "auto" and x.is_cuda)
        if use_fla:
            if not x.is_cuda:
                raise ValueError("The FLA backend requires CUDA")
            try:
                from fla.modules.causal_conv1d import causal_conv1d
                from fla.ops.simple_gla import chunk_simple_gla, fused_recurrent_simple_gla
            except ImportError as exc:
                if self.backend == "fla":
                    raise ImportError(
                        "Install the modeling fla extra to use accelerated Mamba-2"
                    ) from exc
                use_fla = False
        if use_fla:
            conv, final_conv = causal_conv1d(
                x=conv.contiguous(),
                weight=self.conv_weight.to(conv.dtype),
                bias=self.conv_bias.to(conv.dtype),
                initial_state=F.pad(previous, (1, 0)).contiguous() if state is not None else None,
                output_final_state=use_cache,
                activation="silu",
                backend="triton",
            )
            if use_cache:
                conv_state = final_conv[:, :, 1:]
        else:
            conv = F.silu(
                F.conv1d(
                    conv_input,
                    self.conv_weight[:, None].to(conv.dtype),
                    self.conv_bias.to(conv.dtype),
                    groups=self.conv_dim,
                ).transpose(1, 2)
            )
        value, b, c = conv.split(
            [self.inner, self.groups * self.state_size, self.groups * self.state_size], -1
        )
        value = value.reshape(batch, length, self.heads, self.head_dim)
        b = b.reshape(batch, length, self.groups, self.state_size).repeat_interleave(
            self.heads // self.groups, 2
        )
        c = c.reshape(batch, length, self.groups, self.state_size).repeat_interleave(
            self.heads // self.groups, 2
        )
        dt = F.softplus(dt.float() + self.dt_bias.float())
        decay = -self.A_log.float().exp() * dt
        recurrent = (
            x.new_zeros(batch, self.heads, self.state_size, self.head_dim, dtype=torch.float32)
            if state is None
            else state["ssm"]
        )
        if use_fla:
            operation = (
                fused_recurrent_simple_gla if use_cache and length == 1 else chunk_simple_gla
            )
            y, final = operation(
                q=c.contiguous(),
                k=b.contiguous(),
                v=(value * dt[..., None]).to(value.dtype).contiguous(),
                g=decay.contiguous(),
                scale=1.0,
                initial_state=recurrent,
                output_final_state=use_cache,
            )
            recurrent = final
        else:
            outputs = []
            for t in range(length):
                recurrent = (
                    recurrent * decay[:, t, :, None, None].exp()
                    + b[:, t].float()[..., None]
                    * (value[:, t].float() * dt[:, t, :, None])[..., None, :]
                )
                outputs.append(torch.einsum("bhk,bhkv->bhv", c[:, t].float(), recurrent))
            y = torch.stack(outputs, 1)
        y = y + value.float() * self.D.float()[None, None, :, None]
        y = y.flatten(2).to(x.dtype)
        gated = y if self.norm_before_gate else y * F.silu(gate)
        grouped = gated.float().reshape(batch, length, self.groups, -1)
        y = (
            grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + self.norm.eps)
        ).flatten(2)
        y = (y * self.norm.weight.float()).to(x.dtype)
        if self.norm_before_gate:
            y = y * F.silu(gate)
        return self.out_proj(y), {"conv": conv_state, "ssm": recurrent} if use_cache else None
