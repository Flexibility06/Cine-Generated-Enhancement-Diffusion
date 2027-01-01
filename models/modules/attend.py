"""Attention kernels with an optional scaled dot-product implementation."""

import torch
from packaging import version
from torch import einsum, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention


def exists(val):
    return val is not None


class Attend(nn.Module):
    def __init__(self, dropout=0.0, flash=False, causal=False):
        super().__init__()
        self.dropout = dropout
        self.attn_dropout = nn.Dropout(dropout)
        self.causal = causal
        self.flash = flash
        assert not (
            flash and version.parse(torch.__version__) < version.parse("2.0.0")
        ), "in order to use flash attention, you must be using pytorch 2.0 or above"
        self.cpu_backend = [
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.MATH,
            SDPBackend.EFFICIENT_ATTENTION,
        ]
        self.cuda_config = None
        if not torch.cuda.is_available() or not flash:
            return
        device_properties = torch.cuda.get_device_properties(torch.device("cuda"))
        if device_properties.major == 8 and device_properties.minor == 0:
            self.gpu_backend = [SDPBackend.FLASH_ATTENTION]
        else:
            self.gpu_backend = [SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION]

    def flash_attn(self, q, k, v):
        is_cuda = q.is_cuda
        (q, k, v) = map(lambda t: t.contiguous(), (q, k, v))
        backend = self.gpu_backend if is_cuda else self.cpu_backend
        with sdpa_kernel(backend):
            out = scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=self.causal,
            )
        return out

    def forward(self, q, k, v, bias=None):
        device = q.device
        if self.flash:
            assert not exists(bias)
            return self.flash_attn(q, k, v)
        scale = q.shape[-1] ** (-0.5)
        sim = einsum("b h i d, b h j d -> b h i j", q, k) * scale
        if exists(bias):
            sim = sim + bias
        if self.causal:
            (i, j) = sim.shape[-2:]
            causal_mask = torch.ones((i, j), dtype=torch.bool, device=device).triu(
                j - i + 1
            )
            sim = sim.masked_fill(causal_mask, -torch.finfo(sim.dtype).max)
        attn = sim.softmax(dim=-1)
        attn = self.attn_dropout(attn)
        out = einsum("b h i j, b h j d -> b h i d", attn, v)
        return out
