"""
stego_model.py

Main Quantum-Safe AI Steganography Network.

Pipeline

Cover Image
      │
      ▼
Image Encoder
      │
Payload Encoder
      │
Progressive Fusion
      │
Feature Aggregation
      │
Residual Prediction
      │
Cover + Residual
      │
Stego Image

The decoder network is implemented separately.
"""

"""
stego_model.py

Complete Quantum-Safe AI Steganography Model.

This module combines

    Encoder

            +

    Decoder

into a single end-to-end trainable network.

Pipeline

Cover Image
      │

Payload Bits
      │
      ▼
Encoder
      │
Stego Image
      │
      ▼
Decoder
      │
Recovered Payload Bits
"""

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn

from models.encoder import Encoder
from models.decoder import Decoder

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoder import (
    ImageEncoder,
    EncoderFeatures
)

from models.payload_encoder import (
    PayloadEncoder
)

from models.fusion import (
    ProgressiveFusion
)

# ----------------------------------------------------
# Output Container
# ----------------------------------------------------

@dataclass
class StegoOutput:
    """
    Returned by every forward pass.

    This avoids recomputing intermediate
    tensors during

        • decoder training

        • visualization

        • evaluation

        • attention map extraction

    """

    # ------------------------------------------
    # Final image
    # ------------------------------------------

    stego_image: torch.Tensor

    # ------------------------------------------
    # Learned residual
    # ------------------------------------------

    residual: torch.Tensor

    # ------------------------------------------
    # Image encoder outputs
    # ------------------------------------------

    image_features: Dict[str, EncoderFeatures]

    # ------------------------------------------
    # Payload encoder outputs
    # ------------------------------------------

    payload_features: Dict[str, torch.Tensor]

    # ------------------------------------------
    # Fused feature maps
    # ------------------------------------------

    fused_features: Dict[str, torch.Tensor]

    # ------------------------------------------
    # Attention maps
    # ------------------------------------------

    attention_maps: Dict[str, torch.Tensor]

    # ------------------------------------------
    # Global descriptors
    # ------------------------------------------

    global_descriptors: Dict[str, torch.Tensor]

# ----------------------------------------------------
# Feature Aggregation
# ----------------------------------------------------

class FeatureAggregation(nn.Module):
    """
    Combines fused features from

        Stage 1
        Stage 2
        Stage 3

    into one rich representation.

    All feature maps are resized to the
    Stage 1 resolution (128×128), then
    concatenated and compressed.

    This preserves both

        local textures

    and

        global semantics.
    """

    def __init__(

        self,

        channels=64

    ):

        super().__init__()

        self.reduce = nn.Sequential(

            nn.Conv2d(

                channels * 3,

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

            nn.BatchNorm2d(channels),

            nn.ReLU(inplace=True)

        )

    def forward(

        self,

        stage1,

        stage2,

        stage3

    ):

        # -----------------------------
        # Upsample to highest resolution
        # -----------------------------

        stage2 = F.interpolate(

            stage2,

            size=stage1.shape[-2:],

            mode="bilinear",

            align_corners=False

        )

        stage3 = F.interpolate(

            stage3,

            size=stage1.shape[-2:],

            mode="bilinear",

            align_corners=False

        )

        # -----------------------------
        # Concatenate
        # -----------------------------

        fused = torch.cat(

            [

                stage1,

                stage2,

                stage3

            ],

            dim=1

        )

        # -----------------------------
        # Compress
        # -----------------------------

        return self.reduce(

            fused

        )
    
# ----------------------------------------------------
# Residual Prediction Head
# ----------------------------------------------------

class ResidualPredictionHead(nn.Module):
    """
    Predicts the image residual.

    Instead of reconstructing the
    entire RGB image, the network only
    predicts

        Δ Image

    which is later added to the cover
    image.

    This significantly improves

        • convergence

        • PSNR

        • SSIM

        • visual quality
    """

    def __init__(

        self,

        channels=64,

        hidden_channels=64

    ):

        super().__init__()

        self.refinement = nn.Sequential(

            nn.Conv2d(

                channels,

                hidden_channels,

                kernel_size=3,

                padding=1,

                bias=False

            ),

            nn.BatchNorm2d(hidden_channels),

            nn.ReLU(inplace=True),

            nn.Conv2d(

                hidden_channels,

                hidden_channels,

                kernel_size=3,

                padding=1,

                bias=False

            ),

            nn.BatchNorm2d(hidden_channels),

            nn.ReLU(inplace=True)

        )

        self.output = nn.Conv2d(

            hidden_channels,

            3,

            kernel_size=3,

            padding=1

        )

    def forward(self, features):

        x = self.refinement(features)

        residual = self.output(x)

        return residual
    
# ----------------------------------------------------
# Residual Confidence Head
# ----------------------------------------------------

class ResidualConfidenceHead(nn.Module):
    """
    Predicts a confidence map indicating
    where the network should embed the payload.

    Output

        (B,1,H,W)

    Values are constrained to [0,1] using
    a sigmoid activation.

    The confidence map suppresses embedding
    in visually sensitive regions while
    allowing stronger embedding in textured
    regions.
    """

    def __init__(
        self,
        channels=64
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Conv2d(
                channels,
                channels // 2,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                channels // 2
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels // 2,
                1,
                kernel_size=1
            ),

            nn.Sigmoid()

        )

    def forward(self, features):

        return self.network(features)
    
# ----------------------------------------------------
# Stego Reconstruction
# ----------------------------------------------------

class StegoReconstruction(nn.Module):
    """
    Constructs the final stego image.

    Instead of

        Stego = Cover + Residual

    we learn an adaptive embedding strength
    for each RGB channel.

        Stego = Cover + α * Residual

    where

        α = [αR, αG, αB]

    is learned during training.

    Benefits
    --------
    • Better image quality

    • Adaptive embedding strength

    • Allows different perturbation
      levels for each color channel

    • Only three additional parameters
    """

    def __init__(
        self,
        initial_alpha=0.10
    ):

        super().__init__()

        # Learn one scaling factor per channel
        self.alpha = nn.Parameter(

            torch.tensor(

                [
                    initial_alpha,
                    initial_alpha,
                    initial_alpha
                ],

                dtype=torch.float32

            ).view(
                1,
                3,
                1,
                1
            )

        )

    def forward(

        self,

        cover,

        residual,

        confidence

    ):

        residual = residual * confidence

        stego = cover + self.alpha * residual

        stego = torch.clamp(

            stego,

            0.0,

            1.0

        )

        return stego

    @property
    def embedding_strength(self):
        """
        Returns the current RGB embedding
        strengths as a detached tensor.
        """

        return self.alpha.detach().view(-1)

    def extra_repr(self):

        values = self.embedding_strength.tolist()

        return (
            f"R={values[0]:.4f}, "
            f"G={values[1]:.4f}, "
            f"B={values[2]:.4f}"
        )
    
# ----------------------------------------------------
# Main Stego Network
# ----------------------------------------------------

"""
stego_model.py

Complete Quantum-Safe AI Steganography Model.

This module combines

    Encoder

            +

    Decoder

into a single end-to-end trainable network.

Pipeline

Cover Image
      │

Payload Bits
      │
      ▼
Encoder
      │
Stego Image
      │
      ▼
Decoder
      │
Recovered Payload Bits

This is the model that is trained.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn

from models.encoder import Encoder
from models.decoder import Decoder


# ----------------------------------------------------
# Full Model Output
# ----------------------------------------------------

@dataclass
class StegoModelOutput:
    """
    Output of the complete model.

    Parameters
    ----------
    cover_image
        Original cover image.

    stego_image
        Image generated by the encoder.

    payload
        Original payload bits.

    recovered_payload_logits
        Decoder logits before sigmoid.

    recovered_payload_probability
        Decoder probabilities after sigmoid.

    encoder_output
        Complete output returned by Encoder.

    decoder_output
        Complete output returned by Decoder.
    """

    cover_image: torch.Tensor

    stego_image: torch.Tensor

    payload: torch.Tensor

    recovered_payload_logits: torch.Tensor

    recovered_payload_probability: torch.Tensor

    encoder_output: object

    decoder_output: object


# ----------------------------------------------------
# Complete Steganography Model
# ----------------------------------------------------

class StegoModel(nn.Module):
    """
    End-to-end Quantum-Safe AI
    Steganography Network.

    Pipeline

        Cover Image

                +

        Payload Bits

                │
                ▼

            Encoder

                │
                ▼

          Stego Image

                │
                ▼

            Decoder

                │
                ▼

      Recovered Payload
    """

    def __init__(

        self,

        image_channels=3,

        feature_channels=64

    ):

        super().__init__()

        # ------------------------------------------
        # Encoder
        # ------------------------------------------

        self.encoder = Encoder()

        # ------------------------------------------
        # Decoder
        # ------------------------------------------

        self.decoder = Decoder(

            image_channels=image_channels,

            feature_channels=feature_channels

        )

        # ------------------------------------------
        # Initialize Model Weights
        # ------------------------------------------

        self.initialize_weights()

    # ------------------------------------------------
    # Forward Pass
    # ------------------------------------------------

    def forward(

        self,

        cover_image,

        payload

    ):
        """
        Forward pass of the complete
        Quantum-Safe AI Steganography Model.

        Parameters
        ----------
        cover_image

            Shape

                (B,3,H,W)

        payload

            Shape

                (B,N)

        Returns
        -------
        StegoModelOutput
        """

        # ------------------------------------------
        # Hide Payload
        # ------------------------------------------

        encoder_output = self.encoder(

            cover_image,

            payload

        )

        # ------------------------------------------
        # Recover Payload
        # ------------------------------------------

        decoder_output = self.decoder(

            encoder_output.stego_image

        )

        # ------------------------------------------
        # Return Complete Output
        # ------------------------------------------

        return StegoModelOutput(

            cover_image=cover_image,

            stego_image=encoder_output.stego_image,

            payload=payload,

            recovered_payload_logits=(

                decoder_output.payload_logits

            ),

            recovered_payload_probability=(

                decoder_output.payload_probability

            ),

            encoder_output=encoder_output,

            decoder_output=decoder_output

        )
    
    # ------------------------------------------------
    # Weight Initialization
    # ------------------------------------------------

    def initialize_weights(self):
        """
        Initialize trainable layers that are
        directly owned by the StegoModel.

        Note:
            Encoder and Decoder already initialize
            their own layers, so this mainly serves
            as a safety net.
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

            elif isinstance(module, nn.BatchNorm2d):

                nn.init.ones_(

                    module.weight

                )

                nn.init.zeros_(

                    module.bias

                )

    # ------------------------------------------------
    # Freeze Utilities
    # ------------------------------------------------

    def freeze_encoder(self):
        """
        Freeze the encoder.
        """

        for parameter in self.encoder.parameters():

            parameter.requires_grad = False

    def unfreeze_encoder(self):
        """
        Unfreeze the encoder.
        """

        for parameter in self.encoder.parameters():

            parameter.requires_grad = True

    def freeze_decoder(self):
        """
        Freeze the decoder.
        """

        for parameter in self.decoder.parameters():

            parameter.requires_grad = False

    def unfreeze_decoder(self):
        """
        Unfreeze the decoder.
        """

        for parameter in self.decoder.parameters():

            parameter.requires_grad = True

    def unfreeze_all(self):
        """
        Unfreeze the entire model.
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
    # Model Summary
    # ------------------------------------------------

    def summary(self):

        print("=" * 60)

        print("Quantum-Safe AI Steganography Model")

        print("=" * 60)

        print(

            f"Trainable Parameters: "

            f"{self.num_parameters:,}"

        )

        print("\nComponents")

        print("✓ Encoder")

        print("✓ Decoder")

        print("=" * 60)