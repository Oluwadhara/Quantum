import numpy as np
import torch


class BitUtils:

    @staticmethod
    def bytes_to_bits(data: bytes):

        byte_array = np.frombuffer(data, dtype=np.uint8)

        bits = np.unpackbits(byte_array)

        return bits.astype(np.uint8)

    @staticmethod
    def bits_to_bytes(bits):

        bits = np.asarray(bits, dtype=np.uint8)

        if bits.size % 8 != 0:
            raise ValueError(
                "Bit length must be divisible by 8."
            )

        return np.packbits(bits).tobytes()

    @staticmethod
    def bytes_to_tensor(data):

        bits = BitUtils.bytes_to_bits(data)

        return torch.from_numpy(
            bits.astype(np.float32)
        )

    @staticmethod
    def tensor_to_bytes(tensor):

        bits = (
            tensor
            .round()
            .cpu()
            .numpy()
            .astype(np.uint8)
        )

        return BitUtils.bits_to_bytes(bits)

    @staticmethod
    def pad_bits(bits, target_length):

        bits = np.asarray(bits, dtype=np.uint8)

        if bits.size > target_length:
            raise ValueError(
                "Bitstream exceeds target length."
            )

        padding = target_length - bits.size

        return np.pad(bits, (0, padding))

    @staticmethod
    def remove_padding(bits, original_length):

        return bits[:original_length]