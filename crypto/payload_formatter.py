"""
payload_formatter.py

Converts EncryptedPackage objects into
fixed-length payloads for the CNN.

Every payload is exactly PAYLOAD_SIZE bytes.
"""

import struct

from crypto.encrypted_package import EncryptedPackage
from utils.config import PAYLOAD_SIZE



class PayloadFormatter:
    """
    Converts encrypted packages into a fixed-size
    payload for the CNN encoder.

    Payload Layout

    +-----------------------------+
    | Payload Length (4 bytes)    |
    +-----------------------------+
    | Serialized Package          |
    +-----------------------------+
    | Zero Padding                |
    +-----------------------------+

    Total Size = PAYLOAD_SIZE bytes
    """

    # Payload format version
    VERSION = 1

    # Reserved for future metadata
    HEADER_SIZE = 32

    # uint32 payload length
    LENGTH_HEADER_SIZE = 4

    @staticmethod
    def payload_capacity_bytes() -> int:
        """
        Returns the payload capacity in bytes.
        """

        return PAYLOAD_SIZE

    @staticmethod
    def payload_capacity_bits() -> int:
        """
        Returns the payload capacity in bits.
        """

        return PAYLOAD_SIZE * 8

    @staticmethod
    def required_padding(payload_length: int) -> int:
        """
        Calculates the number of padding bytes
        required to produce a fixed-size payload.
        """

        total = (
            PayloadFormatter.LENGTH_HEADER_SIZE
            + payload_length
        )

        if total > PAYLOAD_SIZE:

            raise ValueError(
                f"Encrypted payload ({total} bytes) "
                f"exceeds maximum payload size "
                f"({PAYLOAD_SIZE} bytes)."
            )

        return PAYLOAD_SIZE - total

    @staticmethod
    def validate(package: EncryptedPackage):
        """
        Validates that an encrypted package
        fits inside the payload.
        """

        payload = package.to_bytes()

        PayloadFormatter.required_padding(
            len(payload)
        )

    @staticmethod
    def format(package: EncryptedPackage) -> bytes:
        """
        Converts an EncryptedPackage into a
        fixed-length payload.

        Returns
        -------
        bytes
            Fixed-length payload.
        """

        payload = package.to_bytes()

        PayloadFormatter.validate(package)

        blob = bytearray()

        # Store payload length
        blob.extend(
            struct.pack(">I", len(payload))
        )

        # Store serialized package
        blob.extend(payload)

        # Zero padding
        padding = PayloadFormatter.required_padding(
            len(payload)
        )

        blob.extend(bytes(padding))

        return bytes(blob)

    @staticmethod
    def recover(data: bytes) -> EncryptedPackage:
        """
        Recovers an EncryptedPackage from a
        fixed-length payload.
        """

        if len(data) != PAYLOAD_SIZE:

            raise ValueError(
                f"Expected payload size "
                f"{PAYLOAD_SIZE} bytes, "
                f"received {len(data)} bytes."
            )

        payload_length = struct.unpack(
            ">I",
            data[:PayloadFormatter.LENGTH_HEADER_SIZE]
        )[0]

        payload = data[
            PayloadFormatter.LENGTH_HEADER_SIZE:
            PayloadFormatter.LENGTH_HEADER_SIZE + payload_length
        ]

        return EncryptedPackage.from_bytes(
            payload
        )

    @staticmethod
    def is_valid_payload(data: bytes) -> bool:
        """
        Checks whether the supplied bytes
        have the correct payload size.
        """

        return len(data) == PAYLOAD_SIZE