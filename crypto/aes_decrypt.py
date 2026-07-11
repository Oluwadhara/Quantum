"""
aes_decrypt.py

AES-256-GCM decryption module.
"""

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from crypto.key_manager import KeyManager
from crypto.encrypted_package import EncryptedPackage


class AESDecryptor:
    """
    Handles AES-256-GCM decryption.
    """

    @staticmethod
    def decrypt(
        package: EncryptedPackage,
        shared_secret: bytes
    ) -> str:
        """
        Decrypt an encrypted package.

        Parameters
        ----------
        package : EncryptedPackage

        shared_secret : bytes
            Shared secret recovered from ML-KEM.

        Returns
        -------
        str
            Original plaintext.
        """

        aes_key = KeyManager.derive_aes_key(shared_secret)

        aesgcm = AESGCM(aes_key)

        encrypted = package.ciphertext + package.tag

        plaintext = aesgcm.decrypt(
            package.nonce,
            encrypted,
            None
        )

        return plaintext.decode("utf-8")