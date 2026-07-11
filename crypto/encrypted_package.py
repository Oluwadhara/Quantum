"""
encrypted_package.py

Defines the encrypted payload exchanged between the
cryptography layer and the steganography layer.
"""

from dataclasses import dataclass
import struct


MAGIC = b"QSG1"

VERSION = 1

KEM_MLKEM768 = 1

AES_256_GCM = 1


@dataclass
class EncryptedPackage:

    kem_ciphertext: bytes
    nonce: bytes
    tag: bytes
    ciphertext: bytes

    version: int = VERSION
    kem_algorithm: int = KEM_MLKEM768
    cipher_algorithm: int = AES_256_GCM

    def to_bytes(self) -> bytes:

        blob = bytearray()

        # ----------------------------
        # Header
        # ----------------------------

        blob.extend(MAGIC)

        blob.extend(struct.pack(
            ">BBBB",
            self.version,
            self.kem_algorithm,
            self.cipher_algorithm,
            0  # Reserved
        ))

        # ----------------------------
        # Payload
        # ----------------------------

        for field in (
            self.kem_ciphertext,
            self.nonce,
            self.tag,
            self.ciphertext,
        ):

            blob.extend(struct.pack(">I", len(field)))

            blob.extend(field)

        return bytes(blob)

    @classmethod
    def from_bytes(cls, blob: bytes):

        offset = 0

        # ----------------------------
        # Verify protocol
        # ----------------------------

        magic = blob[offset:offset + 4]

        if magic != MAGIC:
            raise ValueError("Invalid package format.")

        offset += 4

        version, kem_alg, cipher_alg, _ = struct.unpack(
            ">BBBB",
            blob[offset:offset + 4]
        )

        offset += 4

        values = []

        for _ in range(4):

            length = struct.unpack(
                ">I",
                blob[offset:offset + 4]
            )[0]

            offset += 4

            value = blob[offset:offset + length]

            values.append(value)

            offset += length

        return cls(
            *values,
            version=version,
            kem_algorithm=kem_alg,
            cipher_algorithm=cipher_alg
        )

    def size(self):

        return len(self.to_bytes())

    def __str__(self):

        return (
            f"EncryptedPackage("
            f"Version={self.version}, "
            f"KEM={len(self.kem_ciphertext)} bytes, "
            f"Nonce={len(self.nonce)} bytes, "
            f"Tag={len(self.tag)} bytes, "
            f"Ciphertext={len(self.ciphertext)} bytes)"
        )