"""
test_crypto_pipeline.py

End-to-end test of the Post-Quantum
Cryptography pipeline.
"""

from crypto.key_manager import KeyManager
from crypto.pqc_service import PQCService
from crypto.encrypted_package import EncryptedPackage


def main():

    # --------------------------------------------------
    # Receiver generates ML-KEM keys
    # --------------------------------------------------

    public_key, secret_key = KeyManager.generate_mlkem_keypair()

    print("=" * 60)
    print("POST-QUANTUM CRYPTOGRAPHY PIPELINE TEST")
    print("=" * 60)

    message = (
        "Hello! This message is protected using "
        "ML-KEM + AES-256-GCM."
    )

    print("\nOriginal Message:")
    print(message)

    # --------------------------------------------------
    # Sender encrypts
    # --------------------------------------------------

    package = PQCService.encrypt(
        message,
        public_key
    )

    print("\nEncryption Complete")

    print(package)

    print()

    print("Protocol Version:", package.version)
    print("KEM Algorithm:", package.kem_algorithm)
    print("Cipher Algorithm:", package.cipher_algorithm)

    # --------------------------------------------------
    # Serialize
    # --------------------------------------------------

    serialized = package.to_bytes()

    print(
        "\nSerialized Package Size:",
        len(serialized),
        "bytes"
    )

    # --------------------------------------------------
    # Simulate transmission
    # --------------------------------------------------

    received_package = EncryptedPackage.from_bytes(
        serialized
    )

    print()

    print("Recovered Header")

    print("Version:", received_package.version)
    print("KEM Algorithm:", received_package.kem_algorithm)
    print("Cipher Algorithm:", received_package.cipher_algorithm)

    # --------------------------------------------------
    # Receiver decrypts
    # --------------------------------------------------

    recovered_message = PQCService.decrypt(
        received_package,
        secret_key
    )

    print("\nRecovered Message:")
    print(recovered_message)

    print(
        "\nMessage Match:",
        recovered_message == message
    )

    print("\nPackage Integrity:")

    print(
        package.kem_ciphertext ==
        received_package.kem_ciphertext
    )

    print(
        package.nonce ==
        received_package.nonce
    )

    print(
        package.tag ==
        received_package.tag
    )

    print(
        package.ciphertext ==
        received_package.ciphertext
    )

    print("\nPipeline Test Successful!")


if __name__ == "__main__":
    main()