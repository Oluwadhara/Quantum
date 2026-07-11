"""
test_full_pipeline.py

End-to-end integration test for the
Quantum-Safe AI Steganography System.

Pipeline

Plaintext
    ↓
Encryption
    ↓
Encrypted Package
    ↓
Payload Formatter
    ↓
Payload Bits
    ↓
Stego Model
    ↓
Recovered Payload Bits
"""

import torch

from crypto.key_manager import KeyManager
from crypto.aes_encrypt import AESEncryptor
from crypto.payload_formatter import PayloadFormatter
from utils.bit_utils import BitUtils

from models.stego_model import StegoModel


def main():

    print("=" * 60)
    print("FULL PIPELINE TEST")
    print("=" * 60)

    # ----------------------------------
    # Model
    # ----------------------------------

    model = StegoModel()

    model.eval()

    # ----------------------------------
    # Dummy Cover Image
    # ----------------------------------

    cover = torch.rand(

        1,

        3,

        256,

        256

    )

    # ----------------------------------
    # Plaintext
    # ----------------------------------

    message = "Quantum Safe AI Steganography"

    print()

    print(

        "Original Message:",

        message

    )

    # ----------------------------------
    # Generate ML-KEM Shared Secret
    # ----------------------------------

    public_key, secret_key = KeyManager.generate_mlkem_keypair()

    kem_ciphertext, shared_secret = KeyManager.encapsulate(
        public_key
    )

    # ----------------------------------
    # Encrypt
    # ----------------------------------

    package = AESEncryptor.encrypt(
        message,
        shared_secret,
        kem_ciphertext
    )

    print(

        "Encrypted Successfully"

    )

    # ----------------------------------
    # Format Payload
    # ----------------------------------

    payload_bytes = (

        PayloadFormatter.format(

            package

        )

    )

    print(

        "Payload Size:",

        len(payload_bytes)

    )

    # ----------------------------------
    # Convert to Bits
    # ----------------------------------

    payload_bits = BitUtils.bytes_to_bits(

        payload_bytes

    )

    payload = torch.tensor(

        payload_bits,

        dtype=torch.float32

    ).unsqueeze(0)

    print(

        "Payload Bits:",

        payload.shape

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

    print(

        "Forward Pass Successful"

    )

    # ----------------------------------
    # Shapes
    # ----------------------------------

    print()

    print(

        "Cover:",

        output.cover_image.shape

    )

    print(

        "Stego:",

        output.stego_image.shape

    )

    print(

        "Recovered:",

        output.recovered_payload_probability.shape

    )

    # ----------------------------------
    # Difference
    # ----------------------------------

    difference = (

        output.stego_image -

        output.cover_image

    ).abs().mean()

    print()

    print(

        "Average Pixel Difference:",

        difference.item()

    )

    # ----------------------------------
    # Probability Statistics
    # ----------------------------------

    recovered = (

        output.recovered_payload_probability

    )

    print()

    print(

        "Recovered Payload Statistics"

    )

    print(

        "Minimum:",

        recovered.min().item()

    )

    print(

        "Maximum:",

        recovered.max().item()

    )

    print(

        "Mean:",

        recovered.mean().item()

    )

    print()

    print("=" * 60)

    print(

        "FULL PIPELINE TEST PASSED"

    )

    print("=" * 60)


if __name__ == "__main__":

    main()