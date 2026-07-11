import numpy as np

from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity,
    mean_squared_error,
)


class Metrics:

    @staticmethod
    def mse(original, stego):

        return mean_squared_error(
            original,
            stego
        )

    @staticmethod
    def psnr(original, stego):

        return peak_signal_noise_ratio(
            original,
            stego,
            data_range=255
        )

    @staticmethod
    def ssim(original, stego):

        return structural_similarity(
            original,
            stego,
            channel_axis=-1,
            data_range=255
        )

    @staticmethod
    def bit_error_rate(bits1, bits2):

        bits1 = np.asarray(bits1)

        bits2 = np.asarray(bits2)

        errors = np.sum(bits1 != bits2)

        return errors / len(bits1)

    @staticmethod
    def bit_accuracy(bits1, bits2):

        return 1.0 - Metrics.bit_error_rate(
            bits1,
            bits2
        )

    @staticmethod
    def payload_size(package):

        return len(package.to_bytes())

    @staticmethod
    def bits_per_pixel(package, image):

        h, w = image.shape[:2]

        total_pixels = h * w

        total_bits = len(
            package.to_bytes()
        ) * 8

        return total_bits / total_pixels