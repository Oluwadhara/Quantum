"""
encoder.py

Image Feature Encoder for the Quantum-Safe AI Steganography Network.

This module ONLY extracts hierarchical image features.

Input
-----
(B,3,256,256)

Output
------
Dictionary containing

stage1
stage2
stage3

These are later fused with payload features inside
the stego model.

Author:
Dara's Quantum-Safe Steganography Project
"""

import torch
import torch.nn as nn

from models.blocks import (
    ConvBlock,
    ResidualStack
)

from models.attention import (
    ChannelAttention,
    SpatialAttention
)

from dataclasses import dataclass

from models.payload_encoder import PayloadEncoder

# ----------------------------------------------------
# Encoder Feature Container
# ----------------------------------------------------

from dataclasses import dataclass
from typing import Optional
import torch


@dataclass
class EncoderFeatures:
    """
    Container returned by every encoder stage.

    Attributes
    ----------
    residual
        Output of the residual stack.

    channel
        Feature map after Channel Attention.

    spatial_map
        Learned spatial attention mask.

    output
        Final feature map after spatial attention.

    payload
        Placeholder for fused payload features.
        Filled later by ProgressiveFusion.
    """

    residual: torch.Tensor

    channel: torch.Tensor

    spatial_map: torch.Tensor

    output: torch.Tensor

    global_descriptor: torch.Tensor

    payload: Optional[torch.Tensor] = None

# ----------------------------------------------------
# Final Encoder Output
# ----------------------------------------------------

@dataclass
class EncoderOutput:
    """
    Output of the complete hiding network.
    """

    stego_image: torch.Tensor

    residual: torch.Tensor

    image_features: EncoderFeatures

    payload_features: torch.Tensor

# ----------------------------------------------------
# Image Stem
# ----------------------------------------------------

class ImageStem(nn.Module):
    """
    Initial feature extractor.

    Converts

        RGB Image

    into

        64-channel feature map

    while preserving spatial resolution.
    """

    def __init__(
        self,
        out_channels=64
    ):

        super().__init__()

        self.stem = nn.Sequential(

            ConvBlock(
                3,
                32
            ),

            ConvBlock(
                32,
                out_channels
            )

        )

    def forward(self, x):

        return self.stem(x)


# ----------------------------------------------------
# Downsample Block
# ----------------------------------------------------

class DownsampleBlock(nn.Module):
    """
    Downsamples feature maps by a factor of 2.

    Example

    64x256x256

            ↓

    64x128x128
    """

    def __init__(
        self,
        channels
    ):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(channels),

            nn.ReLU(inplace=True)

        )

    def forward(self, x):

        return self.block(x)
    

# ----------------------------------------------------
# Feature Refinement
# ----------------------------------------------------

class FeatureRefinement(nn.Module):
    """
    Final refinement block after attention.

    The attention modules determine

        WHAT

    and

        WHERE

    to focus.

    This block then learns a refined
    representation before the features are
    passed to the next stage.

    Structure

        Conv
          ↓
        ReLU
          ↓
        Conv
          ↓
        Residual Add
    """

    def __init__(self, channels):

        super().__init__()

        self.refine = nn.Sequential(

            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(channels),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(channels)

        )

        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):

        identity = x

        out = self.refine(x)

        out = out + identity

        return self.activation(out)


# ----------------------------------------------------
# Image Encoder Stage
# (Implemented in Part 1B)
# ----------------------------------------------------

# ----------------------------------------------------
# Image Encoder Stage
# ----------------------------------------------------

class ImageEncoderStage(nn.Module):
    """
    One hierarchical feature extraction stage.

    Pipeline

        Residual Stack
              │
              ▼
      Channel Attention
              │
              ▼
     (Payload Fusion Hook)
              │
              ▼
      Spatial Attention

    The payload is NOT fused here.

    Instead, this stage exposes intermediate
    features so the StegoModel can inject the
    payload between Channel and Spatial
    Attention.
    """

    def __init__(
        self,
        channels,
        num_blocks=2
    ):

        super().__init__()

        # ------------------------------------
        # Local feature extraction
        # ------------------------------------

        self.residual = ResidualStack(

            channels,

            num_blocks=num_blocks,

            use_se=True

        )

        # ------------------------------------
        # Attention
        # ------------------------------------

        self.channel_attention = ChannelAttention(
            channels
        )

        self.spatial_attention = SpatialAttention()

        # Final refinement

        self.refinement = FeatureRefinement(
            channels
        )

        
        self.global_pool = nn.AdaptiveAvgPool2d(1)

    def forward(
        self,
        x,
        payload_features=None
    ):
        """
        Parameters
        ----------
        x

            Image feature map.

        payload_features

            Reserved for future use.

            It is intentionally unused inside
            this module because payload fusion
            is performed by the StegoModel.

        Returns
        -------

        Dictionary containing

            residual_features

            channel_features

            output
        """

        # ------------------------------------
        # Residual learning
        # ------------------------------------

        residual_features = self.residual(
            x
        )

        # ------------------------------------
        # Channel Attention
        # ------------------------------------

        channel_weights = self.channel_attention(
            residual_features
        )

        channel_features = (
            residual_features *
            channel_weights
        )

        # ------------------------------------
        # Payload Fusion Hook
        # ------------------------------------

        fused_features = channel_features

        # ------------------------------------
        # Spatial Attention
        # ------------------------------------

        spatial_weights = self.spatial_attention(
            fused_features
        )

        # Apply spatial attention

        attention_output = (

            fused_features *
            spatial_weights

        )

        # Final feature refinement

        refined_output = self.refinement(
            attention_output
        )

        global_descriptor = self.global_pool(
            refined_output
        ).flatten(1)

        return EncoderFeatures(

            residual=residual_features,

            channel=channel_features,

            spatial_map=spatial_weights,

            output=refined_output,

            global_descriptor=global_descriptor

        )
    
# ----------------------------------------------------
# Image Encoder
# ----------------------------------------------------

class ImageEncoder(nn.Module):
    """
    Hierarchical CNN backbone used for
    cover image feature extraction.

    Input
    -----

    (B,3,256,256)

    Output
    ------

    {
        "stage1": ...,
        "stage2": ...,
        "stage3": ...
    }

    Each stage returns the dictionary
    produced by ImageEncoderStage.
    """

    def __init__(
        self,
        channels=64
    ):

        super().__init__()

        # ------------------------------------
        # Initial feature extraction
        # ------------------------------------

        self.stem = ImageStem(
            channels
        )

        # ------------------------------------
        # Stage 1
        # 256 → 128
        # ------------------------------------

        self.down1 = DownsampleBlock(
            channels
        )

        self.stage1 = ImageEncoderStage(
            channels=channels,
            num_blocks=2
        )

        # ------------------------------------
        # Stage 2
        # 128 → 64
        # ------------------------------------

        self.down2 = DownsampleBlock(
            channels
        )

        self.stage2 = ImageEncoderStage(
            channels=channels,
            num_blocks=3
        )

        # ------------------------------------
        # Stage 3
        # 64 → 32
        # ------------------------------------

        self.down3 = DownsampleBlock(
            channels
        )

        self.stage3 = ImageEncoderStage(
            channels=channels,
            num_blocks=4
        )

    # ------------------------------------------------

    def forward(
        self,
        image
    ):

        # ------------------------------------
        # Stem
        # ------------------------------------

        x = self.stem(
            image
        )

        # ====================================
        # Stage 1
        # ====================================

        x = self.down1(
            x
        )

        stage1 = self.stage1(
            x
        )

        # ====================================
        # Stage 2
        # ====================================

        x = self.down2(
            stage1.output
        )

        stage2 = self.stage2(
            x
        )

        # ====================================
        # Stage 3
        # ====================================

        x = self.down3(
            stage2.output
        )

        stage3 = self.stage3(
            x
        )

        # ------------------------------------
        # Return multi-scale hierarchy
        # ------------------------------------

        return {

            "stage1": stage1,

            "stage2": stage2,

            "stage3": stage3

        }

    # ------------------------------------------------

    def extract_features(
        self,
        image
    ):
        """
        Alias used during evaluation
        and feature visualization.
        """

        return self.forward(
            image
        )

    # ------------------------------------------------

    @property
    def output_channels(self):
        """
        Number of channels produced by
        every encoder stage.
        """

        return 64
    

# ----------------------------------------------------
# Encoder Utilities
# ----------------------------------------------------

    def initialize_weights(self):
        """
        Initialize all convolution and
        normalization layers using
        Kaiming initialization.
        """

        for module in self.modules():

            if isinstance(module, nn.Conv2d):

                nn.init.kaiming_normal_(

                    module.weight,

                    mode="fan_out",

                    nonlinearity="relu"

                )

                if module.bias is not None:

                    nn.init.zeros_(

                        module.bias

                    )

            elif isinstance(module, nn.BatchNorm2d):

                nn.init.ones_(

                    module.weight

                )

                nn.init.zeros_(

                    module.bias

                )

            elif isinstance(module, nn.Linear):

                nn.init.xavier_uniform_(

                    module.weight

                )

                if module.bias is not None:

                    nn.init.zeros_(

                        module.bias

                    )

    # ------------------------------------------------

    def freeze(self):
        """
        Freeze encoder weights.

        Useful for transfer learning
        experiments.
        """

        for parameter in self.parameters():

            parameter.requires_grad = False

    # ------------------------------------------------

    def unfreeze(self):
        """
        Unfreeze encoder.
        """

        for parameter in self.parameters():

            parameter.requires_grad = True

    # ------------------------------------------------

    def feature_shapes(self):
        """
        Returns the spatial resolutions
        produced by the encoder.

        Used by StegoModel when
        constructing the fusion modules.
        """

        return {

            "stage1": (64, 128, 128),

            "stage2": (64, 64, 64),

            "stage3": (64, 32, 32)

        }

    # ------------------------------------------------

    @staticmethod
    def num_stages():

        return 3

    # ------------------------------------------------

    def summary(self):
        """
        Human-readable description.
        """

        print("=" * 60)

        print("Image Encoder")

        print()

        print("Stem")

        print("↓")

        print("Stage1 : 64x128x128")

        print("↓")

        print("Stage2 : 64x64x64")

        print("↓")

        print("Stage3 : 64x32x32")

        print()

        print("=" * 60)

# ----------------------------------------------------
# Residual Prediction Head
# ----------------------------------------------------

class ResidualPredictionHead(nn.Module):
    """
    Predicts the residual image that will be added
    to the cover image.

    Input
    -----
    (B,64,32,32)

    Output
    ------
    Residual Image

    (B,3,256,256)
    """

    def __init__(
        self,
        channels=64
    ):

        super().__init__()

        # ----------------------------------
        # Deep Feature Refinement
        # ----------------------------------

        self.refinement = ResidualStack(

            channels,

            num_blocks=3,

            use_se=True

        )

        # ----------------------------------
        # Upsample
        # 32 -> 64
        # ----------------------------------

        self.up1 = nn.Sequential(

            nn.Upsample(

                scale_factor=2,

                mode="bilinear",

                align_corners=False

            ),

            ConvBlock(

                channels,

                channels

            )

        )

        # ----------------------------------
        # 64 -> 128
        # ----------------------------------

        self.up2 = nn.Sequential(

            nn.Upsample(

                scale_factor=2,

                mode="bilinear",

                align_corners=False

            ),

            ConvBlock(

                channels,

                channels

            )

        )

        # ----------------------------------
        # 128 -> 256
        # ----------------------------------

        self.up3 = nn.Sequential(

            nn.Upsample(

                scale_factor=2,

                mode="bilinear",

                align_corners=False

            ),

            ConvBlock(

                channels,

                channels

            )

        )

        # ----------------------------------
        # RGB Projection
        # ----------------------------------

        self.rgb_projection = nn.Conv2d(

            channels,

            3,

            kernel_size=3,

            padding=1

        )

        # Keep residuals small during the
        # early stages of training.
        self.activation = nn.Tanh()

    def forward(
        self,
        features
    ):

        x = self.refinement(
            features
        )

        x = self.up1(x)

        x = self.up2(x)

        x = self.up3(x)

        residual = self.rgb_projection(
            x
        )

        residual = self.activation(
            residual
        )

        return residual
    
# ----------------------------------------------------
# Stego Image Reconstruction
# ----------------------------------------------------

class StegoReconstruction(nn.Module):
    """
    Constructs the final stego image.

    Pipeline

        Cover Image
              │

        Residual Image
              │

              +

              │

        Pixel Constraint
              │

        Stego Image

    The residual is intentionally kept small
    so that visual distortion is minimized.
    """

    def __init__(
        self,
        residual_scale=0.05
    ):

        super().__init__()

        self.residual_scale = residual_scale

    def forward(

        self,

        cover_image,

        residual

    ):

        # ----------------------------------
        # Scale residual
        # ----------------------------------

        residual = (

            residual *

            self.residual_scale

        )

        # ----------------------------------
        # Add to cover image
        # ----------------------------------

        stego_image = (

            cover_image +

            residual

        )

        # ----------------------------------
        # Clamp valid pixel range
        #
        # Assumes ImageUtils normalizes
        # images into [0,1].
        # ----------------------------------

        stego_image = torch.clamp(

            stego_image,

            0.0,

            1.0

        )

        return stego_image
    
# ----------------------------------------------------
# Complete Encoder
# ----------------------------------------------------

from models.fusion import (
    PayloadPyramid,
    ProgressiveFusion
)


class Encoder(nn.Module):
    """
    Complete hiding network.

    Pipeline

        Cover Image
              │

        ImageEncoder
              │

        PayloadEncoder
              │

        PayloadPyramid
              │

        ProgressiveFusion
              │

        ResidualPredictionHead
              │

        StegoReconstruction
              │

        Stego Image
    """

    def __init__(
        self,
        channels=64
    ):

        super().__init__()

        # ----------------------------------
        # Image Feature Extraction
        # ----------------------------------

        self.image_encoder = ImageEncoder(
            channels=channels
        )

        # ----------------------------------
        # Payload Encoding
        # ----------------------------------

        self.payload_encoder = PayloadEncoder(
            feature_channels=channels
        )

        # ----------------------------------
        # Multi-scale Payload Features
        # ----------------------------------

        self.payload_pyramid = PayloadPyramid(
            base_channels=channels
        )

        # ----------------------------------
        # Progressive Payload Injection
        # ----------------------------------

        self.progressive_fusion = ProgressiveFusion()

        # ----------------------------------
        # Predict Residual
        # ----------------------------------

        self.residual_head = ResidualPredictionHead(
            channels=channels
        )

        # ----------------------------------
        # Construct Stego Image
        # ----------------------------------

        self.reconstruction = StegoReconstruction()

    @property
    def output_channels(self):

        return self.image_encoder.output_channels
    
    # ------------------------------------------------
    # Forward
    # ------------------------------------------------

    def forward(
        self,
        cover_image,
        payload
    ):

        # ----------------------------------
        # Extract image hierarchy
        # ----------------------------------

        image_features = self.image_encoder(
            cover_image
        )

        # ----------------------------------
        # Encode payload
        # ----------------------------------

        payload_features = self.payload_encoder(
            payload
        )

        # ----------------------------------
        # Multi-scale payload representation
        # ----------------------------------

        payload_pyramid = self.payload_pyramid(
            payload_features
        )

        # ----------------------------------
        # Deepest encoder feature
        # ----------------------------------

        deepest_features = image_features[
            "stage3"
        ].output

        # ----------------------------------
        # Payload Injection
        # ----------------------------------

        print("\nImage feature shape:")
        print(deepest_features.shape)

        print("\nPayload pyramid:")
        print("p1:", payload_pyramid[0].shape)
        print("p2:", payload_pyramid[1].shape)
        print("p3:", payload_pyramid[2].shape)

        fused_features = self.progressive_fusion(

            deepest_features,

            payload_pyramid,

            stage=3

        )

        print("\nImage feature shape:")
        print(deepest_features.shape)

        print("\nPayload pyramid:")
        print("p1:", payload_pyramid[0].shape)
        print("p2:", payload_pyramid[1].shape)
        print("p3:", payload_pyramid[2].shape)

        # ----------------------------------
        # Predict residual
        # ----------------------------------

        residual = self.residual_head(

            fused_features

        )

        # ----------------------------------
        # Construct stego image
        # ----------------------------------

        stego_image = self.reconstruction(

            cover_image,

            residual

        )

        # ----------------------------------
        # Return
        # ----------------------------------

        return EncoderOutput(

            stego_image=stego_image,

            residual=residual,

            image_features=image_features,

            payload_features=payload_features

        )
    
    # ------------------------------------------------
    # Weight Initialization
    # ------------------------------------------------

    def initialize_weights(self):
        """
        Initialize all trainable layers using
        Kaiming/Xavier initialization.
        """

        for module in self.modules():

            if isinstance(module, nn.Conv2d):

                nn.init.kaiming_normal_(

                    module.weight,

                    mode="fan_out",

                    nonlinearity="relu"

                )

                if module.bias is not None:

                    nn.init.zeros_(

                        module.bias

                    )

            elif isinstance(module, nn.BatchNorm2d):

                nn.init.ones_(

                    module.weight

                )

                nn.init.zeros_(

                    module.bias

                )

            elif isinstance(module, nn.Linear):

                nn.init.xavier_uniform_(

                    module.weight

                )

                if module.bias is not None:

                    nn.init.zeros_(

                        module.bias

                    )

    # ------------------------------------------------
    # Freeze Utilities
    # ------------------------------------------------

    def freeze(self):
        """
        Freeze all encoder parameters.
        """

        for parameter in self.parameters():

            parameter.requires_grad = False

    def unfreeze(self):
        """
        Unfreeze all encoder parameters.
        """

        for parameter in self.parameters():

            parameter.requires_grad = True

    # ------------------------------------------------
    # Parameter Count
    # ------------------------------------------------

    @property
    def num_parameters(self):

        return sum(

            parameter.numel()

            for parameter in self.parameters()

            if parameter.requires_grad

        )

    # ------------------------------------------------
    # Feature Information
    # ------------------------------------------------

    def feature_shapes(self):
        """
        Spatial resolutions produced by
        the image encoder.
        """

        return self.image_encoder.feature_shapes()

    @staticmethod
    def num_stages():

        return 3

    # ------------------------------------------------
    # Summary
    # ------------------------------------------------

    def summary(self):

        print("=" * 60)

        print("Quantum-Safe Encoder")

        print("=" * 60)

        print(

            f"Trainable Parameters: "

            f"{self.num_parameters:,}"

        )

        print()

        print("Architecture")

        print()

        print("Cover Image")

        print("    │")

        print("ImageEncoder")

        print("    │")

        print("PayloadEncoder")

        print("    │")

        print("PayloadPyramid")

        print("    │")

        print("ProgressiveFusion")

        print("    │")

        print("ResidualPredictionHead")

        print("    │")

        print("StegoReconstruction")

        print("    │")

        print("Stego Image")

        print()

        print("=" * 60)

