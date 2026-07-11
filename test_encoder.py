"""
test_encoder.py

Unit test for the Quantum-Safe
Encoder network.
"""

import torch

from models.encoder import Encoder


def main():

    print("=" * 60)
    print("ENCODER TEST")
    print("=" * 60)

    # ----------------------------------
    # Create model
    # ----------------------------------

    model = Encoder()

    model.eval()

    model.summary()

    # ----------------------------------
    # Dummy Inputs
    # ----------------------------------

    cover = torch.rand(

        2,

        3,

        256,

        256

    )

    payload = torch.randint(

        0,

        2,

        (

            2,

            16384

        ),

        dtype=torch.float32

    )

    # ----------------------------------
    # Forward Pass
    # ----------------------------------

    with torch.no_grad():

        output = model(

            cover,

            payload

        )

    print()

    print("Forward Pass Successful")

    # ----------------------------------
    # Shapes
    # ----------------------------------

    print()

    print("Cover Shape:")

    print(cover.shape)

    print()

    print("Stego Shape:")

    print(output.stego_image.shape)

    print()

    print("Residual Shape:")

    print(output.residual.shape)

    print()

    print("Payload Feature Shape:")

    print(output.payload_features.shape)

    # ----------------------------------
    # Image Features
    # ----------------------------------

    image_features = output.image_features

    print()

    print("Image Feature Hierarchy")

    print()

    print(

        "Stage1:",

        image_features["stage1"].output.shape

    )

    print(

        "Stage2:",

        image_features["stage2"].output.shape

    )

    print(

        "Stage3:",

        image_features["stage3"].output.shape

    )

    # ----------------------------------
    # Shape Checks
    # ----------------------------------

    print()

    print("Shape Checks")

    print()

    print(

        "Stego:",

        output.stego_image.shape == (

            2,

            3,

            256,

            256

        )

    )

    print(

        "Residual:",

        output.residual.shape == (

            2,

            3,

            256,

            256

        )

    )

    print(

        "Payload Features:",

        output.payload_features.shape == (

            2,

            64,

            32,

            32

        )

    )

    # ----------------------------------
    # Pixel Difference
    # ----------------------------------

    difference = (

        output.stego_image -

        cover

    ).abs().mean()

    print()

    print(

        "Average Pixel Difference"

    )

    print(

        difference.item()

    )

    # ----------------------------------
    # Dataclass
    # ----------------------------------

    print()

    print(

        "Output Type:",

        type(output).__name__

    )

    print()

    print(

        "Trainable Parameters"

    )

    print(

        f"{model.num_parameters:,}"

    )

    print()

    print("=" * 60)

    print(

        "Encoder Test Successful!"

    )

    print("=" * 60)


if __name__ == "__main__":

    main()