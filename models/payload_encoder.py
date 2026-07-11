"""
payload_encoder.py

CNN Payload Encoder for the
Quantum-Safe Image Steganography Network.

The encrypted payload is treated as a
128×128 binary image and encoded using
convolutional feature extraction.

Input
-----
(B,16384)

Output
------
(B,64,32,32)
"""

import math

import torch
import torch.nn as nn

from crypto.payload_formatter import PayloadFormatter

from models.blocks import (
    ConvBlock,
    ResidualStack
)

from models.attention import CBAM


class PayloadEncoder(nn.Module):

    def __init__(
        self,
        feature_channels=64
    ):

        super().__init__()

        self.payload_bits = (
            PayloadFormatter.payload_capacity_bits()
        )

        side = int(math.sqrt(self.payload_bits))

        if side * side != self.payload_bits:
            raise ValueError(
                "Payload bits must form a square."
            )

        self.payload_side = side

        # ----------------------------
        # Initial feature extraction
        # ----------------------------

        self.stem = ConvBlock(
            1,
            32
        )

        self.stage1 = ResidualStack(
            32,
            num_blocks=2,
            use_se=True
        )

        self.cbam1 = CBAM(32)

        # ----------------------------
        # Downsample
        # ----------------------------

        self.down1 = nn.Sequential(

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(inplace=True)

        )

        self.stage2 = ResidualStack(
            64,
            num_blocks=2,
            use_se=True
        )

        self.cbam2 = CBAM(64)

        # ----------------------------
        # Downsample again
        # ----------------------------

        self.down2 = nn.Sequential(

            nn.Conv2d(
                64,
                feature_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                feature_channels
            ),

            nn.ReLU(inplace=True)

        )

        self.stage3 = ResidualStack(
            feature_channels,
            num_blocks=2,
            use_se=True
        )

    def reshape_payload(
        self,
        payload
    ):

        batch_size = payload.size(0)

        return payload.float().view(

            batch_size,

            1,

            self.payload_side,

            self.payload_side

        )

    def forward(
        self,
        payload
    ):

        x = self.reshape_payload(
            payload
        )

        x = self.stem(x)

        x = self.stage1(x)

        x = self.cbam1(x)

        x = self.down1(x)

        x = self.stage2(x)

        x = self.cbam2(x)

        x = self.down2(x)

        x = self.stage3(x)

        return x