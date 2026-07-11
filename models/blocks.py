"""
blocks.py

Reusable CNN building blocks for the
Quantum-Safe AI Steganography Network.

These blocks are shared by both the
Encoder and Decoder.
"""

import torch
import torch.nn as nn


# ---------------------------------------------------
# Convolution Block
# Conv -> BatchNorm -> ReLU
# ---------------------------------------------------

class ConvBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1
    ):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True)

        )

    def forward(self, x):

        return self.block(x)


# ---------------------------------------------------
# Double Convolution Block
# Used heavily throughout encoder/decoder
# ---------------------------------------------------

class DoubleConv(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels
    ):

        super().__init__()

        self.block = nn.Sequential(

            ConvBlock(
                in_channels,
                out_channels
            ),

            ConvBlock(
                out_channels,
                out_channels
            )

        )

    def forward(self, x):

        return self.block(x)


# ---------------------------------------------------
# Squeeze-and-Excitation Block
# ---------------------------------------------------

class SEBlock(nn.Module):

    def __init__(
        self,
        channels,
        reduction=16
    ):

        super().__init__()

        reduced = max(channels // reduction, 4)

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(

            nn.Linear(
                channels,
                reduced,
                bias=False
            ),

            nn.ReLU(inplace=True),

            nn.Linear(
                reduced,
                channels,
                bias=False
            ),

            nn.Sigmoid()

        )

    def forward(self, x):

        b, c, _, _ = x.size()

        weights = self.pool(x).view(b, c)

        weights = self.fc(weights)

        weights = weights.view(b, c, 1, 1)

        return x * weights

# ---------------------------------------------------
# Residual Block
# ---------------------------------------------------

class ResidualBlock(nn.Module):

    def __init__(

        self,

        channels,

        use_se=True

    ):

        super().__init__()

        self.conv1 = nn.Conv2d(

            channels,

            channels,

            kernel_size=3,

            padding=1,

            bias=False

        )

        self.bn1 = nn.BatchNorm2d(channels)

        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(

            channels,

            channels,

            kernel_size=3,

            padding=1,

            bias=False

        )

        self.bn2 = nn.BatchNorm2d(channels)

        self.use_se = use_se

        if use_se:

            self.se = SEBlock(channels)

    def forward(self, x):

        identity = x

        out = self.conv1(x)

        out = self.bn1(out)

        out = self.relu(out)

        out = self.conv2(out)

        out = self.bn2(out)

        if self.use_se:

            out = self.se(out)

        out += identity

        out = self.relu(out)

        return out


# ---------------------------------------------------
# Downsampling Block
# Halves spatial resolution
# ---------------------------------------------------

class DownsampleBlock(nn.Module):

    def __init__(

        self,

        in_channels,

        out_channels

    ):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(

                in_channels,

                out_channels,

                kernel_size=3,

                stride=2,

                padding=1,

                bias=False

            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True)

        )

    def forward(self, x):

        return self.block(x)


# ---------------------------------------------------
# Upsampling Block
# Doubles spatial resolution
# ---------------------------------------------------

class UpsampleBlock(nn.Module):

    def __init__(

        self,

        in_channels,

        out_channels

    ):

        super().__init__()

        self.block = nn.Sequential(

            nn.ConvTranspose2d(

                in_channels,

                out_channels,

                kernel_size=2,

                stride=2,

                bias=False

            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True)

        )

    def forward(self, x):

        return self.block(x)


# ---------------------------------------------------
# Residual Stack
# Several residual blocks in sequence
# ---------------------------------------------------

class ResidualStack(nn.Module):

    def __init__(

        self,

        channels,

        num_blocks=4,

        use_se=True

    ):

        super().__init__()

        self.blocks = nn.Sequential(

            *[

                ResidualBlock(
                    channels,
                    use_se=use_se
                )

                for _ in range(num_blocks)

            ]

        )

    def forward(self, x):

        return self.blocks(x)


# ---------------------------------------------------
# Output Convolution
# Produces RGB image
# ---------------------------------------------------

class OutputBlock(nn.Module):

    def __init__(

        self,

        in_channels,

        out_channels=3

    ):

        super().__init__()

        self.conv = nn.Conv2d(

            in_channels,

            out_channels,

            kernel_size=1

        )

    def forward(self, x):

        return self.conv(x)