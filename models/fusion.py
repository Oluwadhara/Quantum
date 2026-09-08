"""
fusion.py

Feature fusion modules for the
Quantum-Safe AI Steganography Network.

The purpose of this module is to combine

    Image Features

            +

    Payload Features

while preserving image quality.

The module contains

1. FeatureFusion
2. GatedFusion
3. ResidualFusion
4. FusionRefinement

ProgressiveFusion will be added in Part 2.
"""

import torch
import torch.nn as nn

from models.blocks import (
    ConvBlock,
    ResidualBlock,
    ResidualStack
)


# ----------------------------------------------------
# Small helper
# ----------------------------------------------------

class Conv1x1(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True)

        )

    def forward(self, x):

        return self.block(x)


# ----------------------------------------------------
# Basic Feature Fusion
# ----------------------------------------------------

class FeatureFusion(nn.Module):
    """
    Concatenate

        Image Features

            +

        Payload Features

    then reduce back using
    a learnable convolution.
    """

    def __init__(
        self,
        image_channels,
        payload_channels,
        out_channels
    ):

        super().__init__()

        self.fusion = nn.Sequential(

            ConvBlock(

                image_channels + payload_channels,

                out_channels

            ),

            ConvBlock(

                out_channels,

                out_channels

            )

        )

    def forward(

        self,

        image_features,

        payload_features

    ):
        # import torch.nn.functional as F

        # if payload_features.shape[2:] != image_features.shape[2:]:

        #     payload_features = F.interpolate(
        #         payload_features,
        #         size=image_features.shape[2:],
        #         mode="bilinear",
        #         align_corners=False
        #     )

        x = torch.cat(

            [

                image_features,

                payload_features

            ],

            dim=1

        )

        return self.fusion(x)


# ----------------------------------------------------
# Learned Gated Fusion
# ----------------------------------------------------

class GatedFusion(nn.Module):
    """
    Learns

        HOW MUCH

    payload should be injected.

    Instead of

        Image + Payload

    we compute

        Image

        +

        Gate × Payload
    """

    def __init__(

        self,

        channels

    ):

        super().__init__()

        self.payload_projection = Conv1x1(

            channels,

            channels

        )

        self.gate = nn.Sequential(

            nn.Conv2d(

                channels * 2,

                channels,

                kernel_size=1

            ),

            nn.Sigmoid()

        )

    def forward(

        self,

        image_features,

        payload_features

    ):

        payload = self.payload_projection(

            payload_features

        )

        gate = self.gate(

            torch.cat(

                [

                    image_features,

                    payload

                ],

                dim=1

            )

        )

        fused = image_features + gate * payload

        return fused


# ----------------------------------------------------
# Residual Fusion
# ----------------------------------------------------

class ResidualFusion(nn.Module):
    """
    After payload injection

    refine using residual learning.
    """

    def __init__(

        self,

        channels,

        num_blocks=2

    ):

        super().__init__()

        self.stack = ResidualStack(

            channels,

            num_blocks=num_blocks,

            use_se=True

        )

    def forward(self, x):

        return self.stack(x)


# ----------------------------------------------------
# Fusion Refinement
# ----------------------------------------------------

class FusionRefinement(nn.Module):
    """
    Final cleanup after fusion.

    Helps reduce visual artifacts.
    """

    def __init__(

        self,

        channels

    ):

        super().__init__()

        self.block = nn.Sequential(

            ConvBlock(

                channels,

                channels

            ),

            ConvBlock(

                channels,

                channels

            ),

            nn.Conv2d(

                channels,

                channels,

                kernel_size=3,

                padding=1,

                bias=False

            ),

            nn.BatchNorm2d(channels)

        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        identity = x

        out = self.block(x)

        out += identity

        return self.relu(out)
    
# ----------------------------------------------------
# Payload Feature Pyramid
# ----------------------------------------------------

# class PayloadPyramid(nn.Module):

#     def __init__(self, base_channels=64):
#         super().__init__()

#         self.level1 = Conv1x1(
#             base_channels,
#             base_channels
#         )

#         self.level2 = nn.Sequential(
#             nn.AvgPool2d(2),          # 32 -> 16
#             Conv1x1(
#                 base_channels,
#                 base_channels // 2
#             )
#         )

#         self.level3 = nn.Sequential(
#             nn.AvgPool2d(4),          # 32 -> 8
#             Conv1x1(
#                 base_channels,
#                 base_channels // 4
#             )
#         )

#     def forward(self, payload):

#         p1 = self.level1(payload)

#         p2 = self.level2(payload)

#         p3 = self.level3(payload)

#         return p1, p2, p3

import torch.nn.functional as F

class PayloadPyramid(nn.Module):

    def __init__(self, base_channels=64):
        super().__init__()

        self.level1 = Conv1x1(base_channels, base_channels)
        self.level2 = Conv1x1(base_channels, base_channels // 2)
        self.level3 = Conv1x1(base_channels, base_channels // 4)

    def forward(self, payload, target_size):

        p1 = self.level1(payload)
        p2 = self.level2(payload)
        p3 = self.level3(payload)

        p1 = F.interpolate(
            p1,
            size=target_size,
            mode="bilinear",
            align_corners=False
        )

        p2 = F.interpolate(
            p2,
            size=target_size,
            mode="bilinear",
            align_corners=False
        )

        p3 = F.interpolate(
            p3,
            size=target_size,
            mode="bilinear",
            align_corners=False
        )

        return p1, p2, p3
# ----------------------------------------------------
# Progressive Fusion Stage
# ----------------------------------------------------

class ProgressiveFusion(nn.Module):
    """
    Progressive payload injection.

    Stage 1
        64-channel payload

    Stage 2
        32-channel payload

    Stage 3
        16-channel payload
    """

    def __init__(self):

        super().__init__()

        self.stage1_projection = Conv1x1(
            64,
            64
        )

        self.stage2_projection = Conv1x1(
            32,
            64
        )

        self.stage3_projection = Conv1x1(
            16,
            64
        )

        self.stage1_gate = GatedFusion(64)
        self.stage2_gate = GatedFusion(64)
        self.stage3_gate = GatedFusion(64)

        self.stage1_residual = ResidualFusion(64)
        self.stage2_residual = ResidualFusion(64)
        self.stage3_residual = ResidualFusion(64)

        self.stage1_refine = FusionRefinement(64)
        self.stage2_refine = FusionRefinement(64)
        self.stage3_refine = FusionRefinement(64)

    def forward(
        self,
        image_features,
        payload_features,
        stage
    ):

        p1, p2, p3 = payload_features

        if stage == 1:

            payload = self.stage1_projection(p1)

            x = self.stage1_gate(
                image_features,
                payload
            )

            x = self.stage1_residual(x)

            x = self.stage1_refine(x)

            return x

        elif stage == 2:

            payload = self.stage2_projection(p2)

            x = self.stage2_gate(
                image_features,
                payload
            )

            x = self.stage2_residual(x)

            x = self.stage2_refine(x)

            return x

        elif stage == 3:

            payload = self.stage3_projection(p3)

            x = self.stage3_gate(
                image_features,
                payload
            )

            x = self.stage3_residual(x)

            x = self.stage3_refine(x)

            return x

        raise ValueError(
            "stage must be 1, 2 or 3."
        )