"""Bidirectional higher-order convolutional recurrence for cine sequences."""

import enum

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

DEFAULT_ACT = nn.SiLU
SpectralNorm = torch.nn.utils.spectral_norm


def MyGroupNorm(in_channels, num_groups=32) -> nn.Module:
    return torch.nn.GroupNorm(
        num_groups=num_groups, num_channels=in_channels, eps=1e-06, affine=True
    )


class Conv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        is_spectral_norm=False,
    ):
        super().__init__()
        conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=1, padding=kernel_size // 2
        )
        if is_spectral_norm:
            conv = SpectralNorm(conv)
        self.conv = conv

    def forward(self, x):
        out = self.conv(x)
        return out


class ConvNorm(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        is_spectral_norm=False,
        NormLayer=MyGroupNorm,
    ):
        super().__init__()
        layers = []
        conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=1, padding=kernel_size // 2
        )
        if is_spectral_norm:
            conv = SpectralNorm(conv)
        layers.append(conv)
        if NormLayer is not None:
            layers.append(NormLayer(out_channels))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        return out


class ConvBlockType(enum.Enum):
    conv = "conv"
    conv_norm = "conv_norm"


@torch.jit.script
def fuse_mul_add_mul(F, C, input_gate, C_tilde):
    return F * C + input_gate * C_tilde


def lstm_internal_op(input_gate, F, output_gate, C_tilde, C):
    input_gate = torch.sigmoid(input_gate)
    F = torch.sigmoid(F)
    output_gate = torch.sigmoid(output_gate)
    C_tilde = torch.tanh(C_tilde)
    C = fuse_mul_add_mul(F, C, input_gate, C_tilde)
    H = output_gate * torch.tanh(C)
    return (H, C)


class HOTTCLSTMCell(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        order: int = 3,
        steps: int = 5,
        ranks: int = 8,
        kernel_size: int = 3,
        is_spectral_norm=False,
        NormLayer=nn.BatchNorm2d,
        conv_block_type: str = "conv",
    ):
        super().__init__()
        conv_block_type = ConvBlockType(conv_block_type)

        def _Conv(in_channels, out_channels, is_feature_norm=False):
            if conv_block_type == ConvBlockType.conv:
                return Conv(in_channels, out_channels, kernel_size)
            elif conv_block_type == ConvBlockType.conv_norm:
                return ConvNorm(
                    in_channels,
                    out_channels,
                    kernel_size,
                    is_spectral_norm=is_spectral_norm,
                    NormLayer=NormLayer if is_feature_norm else None,
                )
            else:
                raise NotImplementedError

        window_size = steps - order + 1
        assert window_size > 0
        assert order >= 1
        self.tt_conv = nn.ModuleList(
            [_Conv(ranks, ranks, is_feature_norm=False) for _ in range(order - 1)]
        )
        self.pre_conv = nn.ModuleList(
            [
                _Conv(window_size * hidden_channels, ranks, is_feature_norm=False)
                for _ in range(order)
            ]
        )
        self.conv_xh2ifoc = _Conv(
            in_channels + ranks, hidden_channels * 4, is_feature_norm=True
        )
        self.order = order
        self.steps = steps
        self.ranks = ranks
        self.hidden_channels = hidden_channels
        self.window_size = window_size

    def _step(self, X_prev, H_states, C_prev):
        h_acc = None
        for i in reversed(range(self.order)):
            h_states = torch.cat(H_states[i : i + self.window_size], dim=1)
            h_states = self.pre_conv[i](h_states)
            if h_acc is None:
                h_acc = h_states
            else:
                h_acc = h_states + self.tt_conv[i - 1](h_acc)
        X_i = torch.concatenate([X_prev, h_acc], dim=1)
        (I_i, F_i, O_i, G_i) = torch.split(
            self.conv_xh2ifoc(X_i), self.hidden_channels, dim=1
        )
        (H_i, C_i) = checkpoint(
            lstm_internal_op, I_i, F_i, O_i, G_i, C_prev, use_reentrant=False
        )
        return (H_i, C_i)

    def forward(self, inputs, Hs=None, c_0=None):
        (nb_B, nb_C, nb_T, nb_H, nb_W) = inputs.shape
        if Hs is None:
            Hs = [
                torch.zeros((nb_B, self.hidden_channels, nb_H, nb_W)).type_as(inputs)
                for _ in range(self.steps)
            ]
        if c_0 is None:
            c_0 = torch.zeros((nb_B, self.hidden_channels, nb_H, nb_W)).type_as(inputs)
        X = []
        C_i = c_0
        for i in range(nb_T):
            X_p = inputs[:, :, i, :, :]
            H_ps = Hs[-self.steps :]
            (H_i, C_i) = self._step(X_p, H_ps, C_i)
            X.append(H_i)
            Hs.append(H_i)
        X = torch.stack(X, dim=2)
        Hs = Hs[-self.steps :]
        return (X, Hs, C_i)


class BiHOTTCLSTMCell_original(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        order: int = 3,
        steps: int = 5,
        ranks: int = 8,
        kernel_size: int = 3,
        is_spectral_norm=False,
        NormLayer=nn.BatchNorm2d,
        conv_block_type: str = "conv",
    ):
        super().__init__()

        def _build_hottclstm():
            return HOTTCLSTMCell(
                in_channels=in_channels,
                hidden_channels=hidden_channels,
                order=order,
                steps=steps,
                ranks=ranks,
                kernel_size=kernel_size,
                is_spectral_norm=is_spectral_norm,
                NormLayer=NormLayer,
                conv_block_type=conv_block_type,
            )

        self.clstm_f = _build_hottclstm()
        self.clstm_b = _build_hottclstm()

    def forward(
        self,
        inputs: torch.Tensor,
        hidden_list_f: torch.Tensor = None,
        hidden_list_b: torch.Tensor = None,
        memory_f: torch.Tensor = None,
        memory_b: torch.Tensor = None,
    ):
        (outputs_f, hidden_list_f, memory_f) = self.clstm_f(
            inputs, hidden_list_f, memory_f
        )
        (outputs_b, hidden_list_b, memory_b) = self.clstm_b(
            inputs.flip([2]), hidden_list_b, memory_b
        )
        outputs_b = outputs_b.flip([2])
        h = outputs_f + outputs_b
        # Two directional memories and one pooled hidden state yield 3C channels.
        hidden_pooling = torch.stack(hidden_list_f + hidden_list_b, dim=0).mean(dim=0)
        state_out = torch.cat([memory_f, hidden_pooling, memory_b], dim=1)
        return (h, state_out)
