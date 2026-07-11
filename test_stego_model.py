"""
test_stego_model.py

Tests the complete Quantum-Safe AI Steganography
model (Encoder + Decoder).
"""

import torch

from models.stego_model import StegoModel
from crypto.payload_formatter import PayloadFormatter


def main():

    print("=" * 60)
    print("STEGO MODEL TEST")
    print("=" * 60)

    # -------------------------------------------------
    # Create Model
    # -------------------------------------------------

    model = StegoModel()

    model.summary()

    # -------------------------------------------------
    # Dummy Inputs
    # -------------------------------------------------

    batch_size = 2

    cover_image = torch.rand(

        batch_size,

        3,

        256,

        256

    )

    payload_bits = (

        PayloadFormatter.payload_capacity_bits()

    )

    payload = torch.randint(

        0,

        2,

        (

            batch_size,

            payload_bits

        )

    ).float()

    # -------------------------------------------------
    # Forward Pass
    # -------------------------------------------------

    output = model(

        cover_image,

        payload

    )

    print("\nForward Pass Successful!\n")

    # -------------------------------------------------
    # Shapes
    # -------------------------------------------------

    print(

        "Cover Image Shape:",

        output.cover_image.shape

    )

    print(

        "Stego Image Shape:",

        output.stego_image.shape

    )

    print(

        "Payload Shape:",

        output.payload.shape

    )

    print(

        "Recovered Logits Shape:",

        output.recovered_payload_logits.shape

    )

    print(

        "Recovered Probability Shape:",

        output.recovered_payload_probability.shape

    )

    # -------------------------------------------------
    # Shape Verification
    # -------------------------------------------------

    print("\nShape Checks")

    print(

        "Cover:",

        output.cover_image.shape ==

        (

            batch_size,

            3,

            256,

            256

        )

    )

    print(

        "Stego:",

        output.stego_image.shape ==

        (

            batch_size,

            3,

            256,

            256

        )

    )

    print(

        "Payload:",

        output.payload.shape ==

        (

            batch_size,

            payload_bits

        )

    )

    print(

        "Recovered:",

        output.recovered_payload_probability.shape ==

        (

            batch_size,

            payload_bits

        )

    )

    # -------------------------------------------------
    # Image Difference
    # -------------------------------------------------

    difference = (

        output.stego_image -

        output.cover_image

    ).abs().mean()

    print("\nAverage Pixel Difference:")

    print(

        difference.item()

    )

    # -------------------------------------------------
    # Probability Statistics
    # -------------------------------------------------

    probabilities = (

        output.recovered_payload_probability

    )

    print("\nProbability Statistics")

    print(

        "Minimum:",

        probabilities.min().item()

    )

    print(

        "Maximum:",

        probabilities.max().item()

    )

    print(

        "Mean:",

        probabilities.mean().item()

    )

    # -------------------------------------------------
    # Encoder Output
    # -------------------------------------------------

    print("\nEncoder Output")

    print(

        type(

            output.encoder_output

        ).__name__

    )

    # -------------------------------------------------
    # Decoder Output
    # -------------------------------------------------

    print("\nDecoder Output")

    print(

        type(

            output.decoder_output

        ).__name__

    )

    # -------------------------------------------------
    # Parameter Count
    # -------------------------------------------------

    print("\nTrainable Parameters")

    print(

        f"{model.num_parameters:,}"

    )

    print("\nStego Model Test Successful!")

    print("=" * 60)


if __name__ == "__main__":

    main()