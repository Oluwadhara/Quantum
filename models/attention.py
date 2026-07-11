"""
attention.py

Convolutional Block Attention Module (CBAM)

Implements

1. Channel Attention
2. Spatial Attention

Reference

Woo et al.
"CBAM: Convolutional Block Attention Module"
ECCV 2018.
"""

import torch
import torch.nn as nn


# -----------------------------------------------------
# Channel Attention
# -----------------------------------------------------

class ChannelAttention(nn.Module):

    def __init__(

        self,

        channels,

        reduction=16

    ):

        super().__init__()

        hidden = max(channels // reduction, 4)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.shared_mlp = nn.Sequential(

            nn.Conv2d(
                channels,
                hidden,
                kernel_size=1,
                bias=False
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                hidden,
                channels,
                kernel_size=1,
                bias=False
            )

        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        avg = self.shared_mlp(
            self.avg_pool(x)
        )

        mx = self.shared_mlp(
            self.max_pool(x)
        )

        weights = self.sigmoid(
            avg + mx
        )

        return x * weights


# -----------------------------------------------------
# Spatial Attention
# -----------------------------------------------------

class SpatialAttention(nn.Module):

    def __init__(

        self,

        kernel_size=7

    ):

        super().__init__()

        padding = kernel_size // 2

        self.conv = nn.Conv2d(

            2,

            1,

            kernel_size=kernel_size,

            padding=padding,

            bias=False

        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        avg = torch.mean(

            x,

            dim=1,

            keepdim=True

        )

        mx, _ = torch.max(

            x,

            dim=1,

            keepdim=True

        )

        attention = torch.cat(

            [

                avg,

                mx

            ],

            dim=1

        )

        attention = self.conv(

            attention

        )

        attention = self.sigmoid(

            attention

        )

        return x * attention


# -----------------------------------------------------
# Complete CBAM
# -----------------------------------------------------

class CBAM(nn.Module):

    def __init__(

        self,

        channels,

        reduction=16,

        kernel_size=7

    ):

        super().__init__()

        self.channel = ChannelAttention(

            channels,

            reduction

        )

        self.spatial = SpatialAttention(

            kernel_size

        )

    def forward(self, x):

        x = self.channel(x)

        x = self.spatial(x)

        return x