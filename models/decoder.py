"""
decoder.py

CNN Decoder for the Quantum-Safe AI
Steganography Network.

The decoder receives a stego image and
recovers the encrypted payload bitstream.

Pipeline

Stego Image
      │
      ▼
Feature Extractor
      │
      ▼
Residual Refinement
      │
      ▼
Global Pooling
      │
      ▼
Payload Prediction Head
      │
      ▼
Recovered Payload Bits
"""

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import (
    ConvBlock,
    ResidualStack
)

from models.attention import CBAM

# ----------------------------------------------------
# Decoder Output
# ----------------------------------------------------

@dataclass
class DecoderOutput:
    """
    Output of the decoder.

    payload_logits

        Raw logits before sigmoid.

    payload_probability

        Values between 0 and 1.

    intermediate_features

        Saved for visualization and
        optional auxiliary losses.
    """

    payload_logits: torch.Tensor

    payload_probability: torch.Tensor

    intermediate_features: Dict[str, torch.Tensor]

# ----------------------------------------------------
# Decoder Feature Extractor
# ----------------------------------------------------

class DecoderFeatureExtractor(nn.Module):
    """
    Extracts hierarchical features from
    the stego image.

    Resolution

        256x256
            ↓
        128x128
            ↓
         64x64
            ↓
         32x32

    All stages produce the same number
    of channels for simplicity.
    """

    def __init__(

        self,

        in_channels=3,

        channels=64

    ):

        super().__init__()

        # ------------------------------------------
        # Stage 1
        # ------------------------------------------

        self.stage1 = nn.Sequential(

            ConvBlock(

                in_channels,

                channels,

                stride=2

            ),

            ResidualStack(

                channels,

                num_blocks=2,

                use_se=True

            ),

            CBAM(channels)

        )

        # ------------------------------------------
        # Stage 2
        # ------------------------------------------

        self.stage2 = nn.Sequential(

            ConvBlock(

                channels,

                channels,

                stride=2

            ),

            ResidualStack(

                channels,

                num_blocks=2,

                use_se=True

            ),

            CBAM(channels)

        )

        # ------------------------------------------
        # Stage 3
        # ------------------------------------------

        self.stage3 = nn.Sequential(

            ConvBlock(

                channels,

                channels,

                stride=2

            ),

            ResidualStack(

                channels,

                num_blocks=3,

                use_se=True

            ),

            CBAM(channels)

        )

    def forward(

        self,

        x

    ):

        features = {}

        x = self.stage1(x)

        features["stage1"] = x

        x = self.stage2(x)

        features["stage2"] = x

        x = self.stage3(x)

        features["stage3"] = x

        return features
    
# ----------------------------------------------------
# Payload Reconstruction Head
# ----------------------------------------------------
from crypto.payload_formatter import PayloadFormatter


class PayloadReconstructionHead(nn.Module):
    """
    Reconstructs the encrypted payload from
    the deepest decoder features.

    Pipeline

        Feature Map
              │
      Residual Refinement
              │
      Global Average Pooling
              │
      Fully Connected Layers
              │
        Payload Logits
    """

    def __init__(
        self,
        channels=64
    ):

        super().__init__()

        # Number of bits in one formatted payload
        self.payload_bits = (
            PayloadFormatter.payload_capacity_bits()
        )

        # ----------------------------------
        # Feature Refinement
        # ----------------------------------

        self.refinement = ResidualStack(

            channels,

            num_blocks=3,

            use_se=True

        )

        # ----------------------------------
        # Global Feature Pooling
        # ----------------------------------

        self.pool = nn.AdaptiveAvgPool2d(1)

        # ----------------------------------
        # Payload Prediction
        # ----------------------------------

        self.classifier = nn.Sequential(

            nn.Linear(
                channels,
                1024
            ),

            nn.ReLU(inplace=True),

            nn.Dropout(0.2),

            nn.Linear(
                1024,
                4096
            ),

            nn.ReLU(inplace=True),

            nn.Dropout(0.2),

            nn.Linear(
                4096,
                self.payload_bits
            )

        )

    def forward(
        self,
        features
    ):

        x = self.refinement(features)

        refined_features = x

        x = self.pool(x)

        x = torch.flatten(
            x,
            start_dim=1
        )

        logits = self.classifier(x)

        probabilities = torch.sigmoid(
            logits
        )

        return {

            "logits": logits,

            "probabilities": probabilities,

            "features": refined_features

        }
    
# ----------------------------------------------------
# Decoder
# ----------------------------------------------------

class Decoder(nn.Module):
    """
    CNN Decoder for the Quantum-Safe AI
    Steganography Network.

    Input
    -----
        Stego Image
            (B,3,H,W)

    Output
    ------
        DecoderOutput
    """

    def __init__(
        self,
        image_channels=3,
        feature_channels=64
    ):

        super().__init__()

        # ----------------------------------
        # Feature Extractor
        # ----------------------------------

        self.feature_extractor = DecoderFeatureExtractor(

            in_channels=image_channels,

            channels=feature_channels

        )

        # ----------------------------------
        # Payload Reconstruction
        # ----------------------------------

        self.payload_head = PayloadReconstructionHead(

            channels=feature_channels

        )

        # ----------------------------------
        # Initialize weights
        # ----------------------------------

        self.initialize_weights()

    # ------------------------------------------------
    # Forward
    # ------------------------------------------------

    def forward(
        self,
        stego_image
    ):

        features = self.feature_extractor(
            stego_image
        )

        reconstruction = self.payload_head(
            features["stage3"]
        )

        return DecoderOutput(

            payload_logits=reconstruction["logits"],

            payload_probability=reconstruction["probabilities"],

            intermediate_features=features

        )

    # ------------------------------------------------
    # Weight Initialization
    # ------------------------------------------------

    def initialize_weights(self):
        """
        Initialize convolutional, linear,
        and batch normalization layers.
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

            elif isinstance(module, nn.Linear):

                nn.init.xavier_uniform_(

                    module.weight

                )

                if module.bias is not None:

                    nn.init.zeros_(

                        module.bias

                    )

            elif isinstance(

                module,

                nn.BatchNorm2d

            ):

                nn.init.ones_(

                    module.weight

                )

                nn.init.zeros_(

                    module.bias

                )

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
    # Summary
    # ------------------------------------------------

    def summary(self):

        print("=" * 60)

        print("Quantum-Safe Decoder")

        print("=" * 60)

        print(

            f"Trainable Parameters: "

            f"{self.num_parameters:,}"

        )

        print("\nModules")

        print("✓ Feature Extractor")

        print("✓ Payload Reconstruction Head")

        print("=" * 60)