"""
pqc_service.py

High-level post-quantum cryptography service.

This is the ONLY interface that the
steganography module will communicate with.
"""

from crypto.key_manager import KeyManager
from crypto.aes_encrypt import AESEncryptor
from crypto.aes_decrypt import AESDecryptor
from crypto.encrypted_package import EncryptedPackage


class PQCService:

    @staticmethod
    def encrypt(
        plaintext: str,
        receiver_public_key: bytes
    ) -> EncryptedPackage:
        """
        Encrypt a plaintext message.
        """

        kem_ciphertext, shared_secret = \
            KeyManager.encapsulate(receiver_public_key)

        package = AESEncryptor.encrypt(
            plaintext,
            shared_secret,
            kem_ciphertext
        )

        package.kem_ciphertext = kem_ciphertext

        return package

    @staticmethod
    def decrypt(
        package: EncryptedPackage,
        receiver_secret_key: bytes
    ) -> str:
        """
        Decrypt an encrypted package.
        """

        shared_secret = KeyManager.decapsulate(
            package.kem_ciphertext,
            receiver_secret_key
        )

        return AESDecryptor.decrypt(
            package,
            shared_secret
        )