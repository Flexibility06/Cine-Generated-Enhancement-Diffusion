"""Two-channel denoiser conditioned on multiscale cine, timestep and class features."""

from argparse import Namespace

import torch
import torch.nn as nn

from .encoders.cine_encoder_v5_1 import CineEncoderV5_1
from .modules import (
    AttnBlock,
    ContrastEmbedding,
    Downsample,
    Normalize,
    ResnetBlock,
    Upsample,
    get_timestep_embedding,
    nonlinearity,
)


class CGEBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        (ch, out_ch, ch_mult) = (
            config.model.ch,
            config.model.out_ch,
            tuple(config.model.ch_mult),
        )
        num_res_blocks = config.model.num_res_blocks
        dropout = config.model.dropout
        in_channels = config.model.in_channels
        resolution = config.data.image_size
        resamp_with_conv = config.model.resamp_with_conv
        num_timesteps = config.diffusion.num_diffusion_timesteps
        condition_structure = self.config.model.condition_structure
        if isinstance(condition_structure, Namespace):
            condition_structure = vars(condition_structure)
        self.attn_resolutions = self.config.model.attn_resolutions
        self.cine_encoder = CineEncoderV5_1(config)
        if config.model.type == "bayesian":
            self.logvar = nn.Parameter(torch.zeros(num_timesteps))
        self.ch = ch
        self.temb_ch = self.ch * 4
        self.cemb_ch = self.ch * 4
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels
        self.temb = nn.Module()
        self.temb.dense = nn.ModuleList(
            [
                torch.nn.Linear(self.ch, self.temb_ch),
                torch.nn.Linear(self.temb_ch, self.temb_ch),
            ]
        )
        self.cemb = nn.Module()
        self.cemb.dense = nn.ModuleList(
            [
                torch.nn.Linear(self.ch, self.cemb_ch),
                torch.nn.Linear(self.cemb_ch, self.cemb_ch),
            ]
        )
        self.conv_in = torch.nn.Conv2d(
            self.in_channels, self.ch, kernel_size=3, stride=1, padding=1
        )
        curr_res = resolution
        in_ch_mult = (1,) + ch_mult
        self.down = nn.ModuleList()
        block_in = None
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            cross_attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for i_block in range(self.num_res_blocks):
                block.append(
                    ResnetBlock(
                        in_channels=block_in,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        cemb_channels=self.cemb_ch,
                        dropout=dropout,
                    )
                )
                block_in = block_out
                if curr_res in self.attn_resolutions:
                    attn.append(AttnBlock(block_in))
            down = nn.Module()
            down.block = block
            down.attn = attn
            down.cross_attn = cross_attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in, resamp_with_conv)
                curr_res = curr_res // 2
            self.down.append(down)
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(
            in_channels=block_in,
            out_channels=block_in,
            temb_channels=self.temb_ch,
            cemb_channels=self.cemb_ch,
            dropout=dropout,
        )
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(
            in_channels=block_in,
            out_channels=block_in,
            temb_channels=self.temb_ch,
            cemb_channels=self.cemb_ch,
            dropout=dropout,
        )
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            cross_attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            skip_in = ch * ch_mult[i_level]
            for i_block in range(self.num_res_blocks + 1):
                if i_block == self.num_res_blocks:
                    skip_in = ch * in_ch_mult[i_level]
                convlstm_feature_channel = condition_structure[str(curr_res)]
                block.append(
                    ResnetBlock(
                        in_channels=block_in + skip_in + convlstm_feature_channel,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        cemb_channels=self.cemb_ch,
                        dropout=dropout,
                    )
                )
                block_in = block_out
                if curr_res in self.attn_resolutions:
                    attn.append(AttnBlock(block_in))
            up = nn.Module()
            up.block = block
            up.attn = attn
            up.cross_attn = cross_attn
            if i_level != 0:
                up.upsample = Upsample(block_in, resamp_with_conv)
                curr_res = curr_res * 2
            self.up.insert(0, up)
        self.norm_out = Normalize(block_in)
        self.conv_out = torch.nn.Conv2d(
            block_in, out_ch, kernel_size=3, stride=1, padding=1
        )
        num_contrast_classes = getattr(config.model, "num_contrast_classes", 5)
        self.contrast_embedding = ContrastEmbedding(num_contrast_classes, self.ch)

    def forward(self, x, cine_images, contrast_label, t):
        assert cine_images is not None
        # The decoder joins each skip connection with a spatially matched cine map.
        cine_features = self.cine_encoder(cine_images)
        cemb = self.contrast_embedding(contrast_label)
        cemb = self.cemb.dense[0](cemb)
        cemb = nonlinearity(cemb)
        cemb = self.cemb.dense[1](cemb)
        temb = get_timestep_embedding(t, self.ch)
        temb = self.temb.dense[0](temb)
        temb = nonlinearity(temb)
        temb = self.temb.dense[1](temb)
        x = x.type(torch.float)
        curr_res = self.resolution
        hs = [self.conv_in(x)]
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1], temb, cemb)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](x=h)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))
                curr_res = curr_res // 2
        h = hs[-1]
        h = self.mid.block_1(h, temb, cemb)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h, temb, cemb)
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                h = self.up[i_level].block[i_block](
                    torch.cat([h, hs.pop(), cine_features[curr_res]], dim=1), temb, cemb
                )
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](x=h)
            if i_level != 0:
                h = self.up[i_level].upsample(h)
                curr_res = curr_res * 2
        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        return h
