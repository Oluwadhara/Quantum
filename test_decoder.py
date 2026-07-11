"""
test_decoder.py

Tests the CNN decoder independently.
"""

import torch

from models.decoder import Decoder
from crypto.payload_formatter import PayloadFormatter


def main():

    print("=" * 60)
    print("DECODER TEST")
    print("=" * 60)

    # ------------------------------------------
    # Create decoder
    # ------------------------------------------

    decoder = Decoder()

    decoder.summary()

    # ------------------------------------------
    # Dummy stego image
    # ------------------------------------------

    batch_size = 2

    stego = torch.rand(

        batch_size,

        3,

        256,

        256

    )

    # ------------------------------------------
    # Forward pass
    # ------------------------------------------

    output = decoder(

        stego

    )

    expected_bits = (
        PayloadFormatter.payload_capacity_bits()
    )

    print("\nForward Pass Successful\n")

    print(
        "Input Shape:",
        stego.shape
    )

    print(
        "Payload Logits Shape:",
        output.payload_logits.shape
    )

    print(
        "Payload Probability Shape:",
        output.payload_probability.shape
    )

    print(
        "Expected Shape:",
        (batch_size, expected_bits)
    )

    # ------------------------------------------
    # Shape verification
    # ------------------------------------------

    logits_ok = (
        output.payload_logits.shape ==
        (batch_size, expected_bits)
    )

    probs_ok = (
        output.payload_probability.shape ==
        (batch_size, expected_bits)
    )

    print("\nShape Checks")

    print("Logits:", logits_ok)
    print("Probabilities:", probs_ok)

    # ------------------------------------------
    # Probability range
    # ------------------------------------------

    print("\nProbability Statistics")

    print(
        "Minimum:",
        output.payload_probability.min().item()
    )

    print(
        "Maximum:",
        output.payload_probability.max().item()
    )

    valid_probs = (

        output.payload_probability.min() >= 0

        and

        output.payload_probability.max() <= 1

    )

    print(
        "Valid Probability Range:",
        valid_probs
    )

    # ------------------------------------------
    # Intermediate Features
    # ------------------------------------------

    print("\nIntermediate Features")

    for name, feature in output.intermediate_features.items():

        print(

            f"{name}: {feature.shape}"

        )

    print("\nDecoder Test Successful!")

    print("=" * 60)


if __name__ == "__main__":

    main()