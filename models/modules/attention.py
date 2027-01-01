"""Factorized spatial and temporal attention with relative position bias."""

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from .attend import Attend


def exists(val):
    return val is not None


class RMSNorm(nn.Module):
    def __init__(self, chan, dim=1):
        super().__init__()
        self.dim = dim
        self.gamma = nn.Parameter(torch.ones(chan))

    def forward(self, x):
        dim = self.dim
        right_ones = dim + 1 if dim < 0 else x.ndim - 1 - dim
        gamma = self.gamma.reshape(-1, *(1,) * right_ones)
        return F.normalize(x, dim=dim) * x.shape[dim] ** 0.5 * gamma


def shift_token(t):
    (t, t_shift) = t.chunk(2, dim=1)
    t_shift = F.pad(t_shift, (0, 0, 0, 0, 1, -1), value=0.0)
    return torch.cat((t, t_shift), dim=1)


class GEGLU(nn.Module):
    def forward(self, x):
        (x, gate) = x.chunk(2, dim=1)
        return x * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        inner_dim = int(dim * mult * 2 / 3)
        self.proj_in = nn.Sequential(
            nn.Conv3d(dim, inner_dim * 2, 1, bias=False), GEGLU()
        )
        self.proj_out = nn.Sequential(
            RMSNorm(inner_dim), nn.Conv3d(inner_dim, dim, 1, bias=False)
        )

    def forward(self, x, enable_time=True):
        is_video = x.ndim == 5
        enable_time &= is_video
        if not is_video:
            x = rearrange(x, "b c h w -> b c 1 h w")
        x = self.proj_in(x)
        if enable_time:
            x = shift_token(x)
        out = self.proj_out(x)
        if not is_video:
            out = rearrange(out, "b c 1 h w -> b c h w")
        return out


class ContinuousPositionBias(nn.Module):
    def __init__(self, *, dim, heads, num_dims=1, layers=2):
        super().__init__()
        self.num_dims = num_dims
        self.net = nn.ModuleList([])
        self.net.append(nn.Sequential(nn.Linear(self.num_dims, dim), nn.SiLU()))
        for _ in range(layers - 1):
            self.net.append(nn.Sequential(nn.Linear(dim, dim), nn.SiLU()))
        self.net.append(nn.Linear(dim, heads))

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, *dimensions):
        device = self.device
        shape = torch.tensor(dimensions, device=device)
        rel_pos_shape = 2 * shape - 1
        strides = torch.flip(rel_pos_shape, (0,)).cumprod(dim=-1)
        strides = torch.flip(F.pad(strides, (1, -1), value=1), (0,))
        positions = [torch.arange(d, device=device) for d in dimensions]
        grid = torch.stack(torch.meshgrid(*positions, indexing="ij"), dim=-1)
        grid = rearrange(grid, "... c -> (...) c")
        rel_dist = rearrange(grid, "i c -> i 1 c") - rearrange(grid, "j c -> 1 j c")
        rel_positions = [torch.arange(-d + 1, d, device=device) for d in dimensions]
        rel_pos_grid = torch.stack(
            torch.meshgrid(*rel_positions, indexing="ij"), dim=-1
        )
        rel_pos_grid = rearrange(rel_pos_grid, "... c -> (...) c")
        bias = rel_pos_grid.float()
        for layer in self.net:
            bias = layer(bias)
        rel_dist += shape - 1
        rel_dist *= strides
        rel_dist_indices = rel_dist.sum(dim=-1)
        bias = bias[rel_dist_indices]
        return rearrange(bias, "i j h -> h i j")


class Attention(nn.Module):
    def __init__(self, dim, dim_head=64, heads=8, flash=False, causal=False):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** (-0.5)
        inner_dim = dim_head * heads
        self.attend = Attend(flash=flash, causal=causal)
        self.norm = RMSNorm(dim, dim=-1)
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)
        nn.init.zeros_(self.to_out.weight.data)

    def forward(self, x, rel_pos_bias=None):
        x = self.norm(x)
        (q, k, v) = (self.to_q(x), *self.to_kv(x).chunk(2, dim=-1))
        (q, k, v) = map(
            lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), (q, k, v)
        )
        out = self.attend(q, k, v, bias=rel_pos_bias)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class SpatioTemporalAttention(nn.Module):
    def __init__(
        self,
        dim,
        *,
        dim_head=None,
        heads=8,
        add_feed_forward=True,
        ff_mult=4,
        pos_bias=True,
        flash=False,
        causal_time_attn=False,
    ):
        super().__init__()
        assert not (flash and pos_bias), (
            "learned positional attention bias is not compatible with flash attention"
        )
        if dim_head is None:
            dim_head = dim // heads
        self.spatial_attn = Attention(
            dim=dim, dim_head=dim_head, heads=heads, flash=flash
        )
        self.spatial_rel_pos_bias = (
            ContinuousPositionBias(dim=dim // 2, heads=heads, num_dims=2)
            if pos_bias
            else None
        )
        self.temporal_attn = Attention(
            dim=dim,
            dim_head=dim_head,
            heads=heads,
            flash=flash,
            causal=causal_time_attn,
        )
        self.temporal_rel_pos_bias = (
            ContinuousPositionBias(dim=dim // 2, heads=heads, num_dims=1)
            if pos_bias
            else None
        )
        self.has_feed_forward = add_feed_forward
        if not add_feed_forward:
            return
        self.ff = FeedForward(dim=dim, mult=ff_mult)

    def forward(self, x, enable_time=True):
        (b, c, *_, h, w) = x.shape
        is_video = x.ndim == 5
        enable_time &= is_video
        if is_video:
            x = rearrange(x, "b c f h w -> (b f) (h w) c")
        else:
            x = rearrange(x, "b c h w -> b (h w) c")
        space_rel_pos_bias = (
            self.spatial_rel_pos_bias(h, w)
            if exists(self.spatial_rel_pos_bias)
            else None
        )
        x = self.spatial_attn(x, rel_pos_bias=space_rel_pos_bias) + x
        if is_video:
            x = rearrange(x, "(b f) (h w) c -> b c f h w", b=b, h=h, w=w)
        else:
            x = rearrange(x, "b (h w) c -> b c h w", h=h, w=w)
        if enable_time:
            x = rearrange(x, "b c f h w -> (b h w) f c")
            time_rel_pos_bias = (
                self.temporal_rel_pos_bias(x.shape[1])
                if exists(self.temporal_rel_pos_bias)
                else None
            )
            x = self.temporal_attn(x, rel_pos_bias=time_rel_pos_bias) + x
            x = rearrange(x, "(b h w) f c -> b c f h w", w=w, h=h)
        if self.has_feed_forward:
            x = self.ff(x, enable_time=enable_time) + x
        return x
