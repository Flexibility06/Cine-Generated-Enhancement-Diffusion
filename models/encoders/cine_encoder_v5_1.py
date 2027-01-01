"""Encode a B x C x T x H x W cine into five spatial feature maps."""

import torch
import torch.nn as nn
from einops import rearrange

from ..modules import Downsample, Pseudo3DResnetBlock
from ..modules.attention import SpatioTemporalAttention
from ..modules.fused_clstm import BiHOTTCLSTMCell_original


def _ConvRNN(in_channels, hidden_channels):
    return BiHOTTCLSTMCell_original(
        in_channels,
        hidden_channels,
        order=3,
        steps=5,
        ranks=hidden_channels // 4,
        kernel_size=3,
        is_spectral_norm=False,
        NormLayer=None,
        conv_block_type="conv",
    )


class CineEncoderV5_1(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ch = config.cine_encoder.ch
        self.ch_mult = config.cine_encoder.ch_mult
        self.num_resolutions = len(self.ch_mult)
        self.num_res_blocks = config.cine_encoder.num_res_blocks
        self.resolution = config.cine_encoder.resolution
        self.num_frames = config.cine_encoder.num_frames
        self.in_channels = config.cine_encoder.in_channels
        self.dropout = config.cine_encoder.dropout
        self.attn_resolutions = config.cine_encoder.attn_resolutions
        self.resamp_with_conv = config.cine_encoder.resamp_with_conv
        self.features_out_resolution = config.cine_encoder.features_out_resolution
        self.conv_in = torch.nn.Conv3d(
            self.in_channels,
            self.ch,
            kernel_size=(1, 3, 3),
            stride=1,
            padding=(0, 1, 1),
        )
        curr_res = self.resolution
        in_ch_mult = (1,) + tuple(self.ch_mult)
        self.in_ch_mult = in_ch_mult
        self.down = nn.ModuleList()
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = self.ch * self.in_ch_mult[i_level]
            block_out = self.ch * self.ch_mult[i_level]
            for i_block in range(self.num_res_blocks):
                block.append(
                    Pseudo3DResnetBlock(
                        in_channels=block_in,
                        out_channels=block_out,
                        dropout=self.dropout,
                    )
                )
                block_in = block_out
                if curr_res in self.attn_resolutions:
                    attn.append(SpatioTemporalAttention(dim=block_in, heads=8))
            down = nn.Module()
            down.block = block
            down.attn = attn
            if curr_res in self.features_out_resolution:
                down.conv_lstm = _ConvRNN(block_in, block_in)
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in, self.resamp_with_conv)
                curr_res = curr_res // 2
            self.down.append(down)

    def forward(self, x):
        (B, C, T, H, W) = x.shape
        curr_res = H
        h = self.conv_in(x)
        features_out = {}
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](h)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h)
            if curr_res in self.features_out_resolution:
                (h, state_out) = self.down[i_level].conv_lstm(h)
                features_out[curr_res] = state_out
            if i_level != self.num_resolutions - 1:
                h = rearrange(h, "b c t h w -> (b t) c h w")
                h = self.down[i_level].downsample(h)
                h = rearrange(h, "(b t) c h w -> b c t h w", b=B)
                curr_res = curr_res // 2
        return features_out
