"""
aes_encrypt.py

AES-256-GCM encryption module.

Responsibilities
----------------
1. Encrypt plaintext using AES-256-GCM.
2. Generate a random nonce.
3. Return a complete encrypted package that will later
   be hidden inside the cover image.
"""

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from crypto.key_manager import KeyManager


class AESEncryptor:
    """
    Handles AES-256-GCM encryption.
    """

    @staticmethod
    def encrypt(
        plaintext: str,
        shared_secret: bytes,
        kem_ciphertext
    ) -> dict:
        """
        Encrypt plaintext using AES-256-GCM.

        Parameters
        ----------
        plaintext : str

        shared_secret : bytes
            Shared secret produced by ML-KEM.

        Returns
        -------
        dict
            {
                "nonce": bytes,
                "ciphertext": bytes,
                "tag": bytes
            }
        """

        # Derive AES-256 key
        aes_key = KeyManager.derive_aes_key(shared_secret)

        aesgcm = AESGCM(aes_key)

        nonce = KeyManager.generate_nonce()

        encrypted = aesgcm.encrypt(
            nonce,
            plaintext.encode("utf-8"),
            None
        )

        # AESGCM returns:
        # ciphertext || authentication tag

        ciphertext = encrypted[:-16]
        tag = encrypted[-16:]

        from crypto.encrypted_package import EncryptedPackage

        return EncryptedPackage(
            kem_ciphertext=kem_ciphertext,
            nonce=nonce,
            tag=tag,
            ciphertext=ciphertext
        )