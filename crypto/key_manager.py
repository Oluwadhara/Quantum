"""
key_manager.py

Handles all cryptographic key operations.

Responsibilities
----------------
1. Generate ML-KEM key pairs.
2. Encapsulate a shared secret.
3. Decapsulate a shared secret.
4. Derive an AES-256 session key from the shared secret using HKDF.
5. Generate AES-GCM nonces.
"""

from secrets import token_bytes
from typing import Tuple

import oqs

from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes

from utils.config import (
    NONCE_SIZE,
    AES_KEY_SIZE,
    MLKEM_ALGORITHM
)


class KeyManager:

    @staticmethod
    def generate_mlkem_keypair() -> Tuple[bytes, bytes]:
        """
        Generate ML-KEM public/private key pair.
        """

        kem = oqs.KeyEncapsulation(MLKEM_ALGORITHM)

        public_key = kem.generate_keypair()
        secret_key = kem.export_secret_key()

        return public_key, secret_key

    @staticmethod
    def encapsulate(public_key: bytes) -> Tuple[bytes, bytes]:
        """
        Generate a shared secret using the receiver's public key.
        """

        kem = oqs.KeyEncapsulation(MLKEM_ALGORITHM)

        kem_ciphertext, shared_secret = kem.encap_secret(public_key)

        return kem_ciphertext, shared_secret

    @staticmethod
    def decapsulate(
        kem_ciphertext: bytes,
        secret_key: bytes
    ) -> bytes:
        """
        Recover the shared secret.
        """

        kem = oqs.KeyEncapsulation(
            MLKEM_ALGORITHM,
            secret_key
        )

        shared_secret = kem.decap_secret(
            kem_ciphertext
        )

        return shared_secret

    @staticmethod
    def derive_aes_key(
        shared_secret: bytes,
        info: bytes = b"QuantumSafeStegoAES"
    ) -> bytes:
        """
        Derive a 256-bit AES key using HKDF-SHA256.
        """

        hkdf = HKDF(
            algorithm=hashes.SHA256(),
            length=AES_KEY_SIZE,
            salt=None,
            info=info,
        )

        return hkdf.derive(shared_secret)

    @staticmethod
    def generate_nonce() -> bytes:
        """
        Generate a 96-bit AES-GCM nonce.
        """

        return token_bytes(NONCE_SIZE)