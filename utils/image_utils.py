"""
image_utils.py

Utility functions for loading, preprocessing,
augmenting and converting images.
"""

from pathlib import Path

import torch

from PIL import Image

from torchvision import transforms


class ImageUtils:

    # ----------------------------------------
    # Image Loading
    # ----------------------------------------

    @staticmethod
    def load_image(path):
        """
        Loads an image.

        All images are converted to RGB so that
        PNG, JPG and PGM images all have the
        same number of channels.
        """

        return Image.open(path).convert("RGB")

    # ----------------------------------------
    # Resize
    # ----------------------------------------

    @staticmethod
    def resize(image, size):
        """
        Resize image.
        """

        return image.resize(size)

    # ----------------------------------------
    # Data Augmentation
    # ----------------------------------------

    @staticmethod
    def augment(image):
        """
        Applies light augmentations.

        Used ONLY during training.
        """

        augmentation = transforms.Compose([

            transforms.RandomHorizontalFlip(p=0.5),

            transforms.RandomRotation(
                degrees=5
            ),

            transforms.ColorJitter(
                brightness=0.10,
                contrast=0.10
            )

        ])

        return augmentation(image)

    # ----------------------------------------
    # Image -> Tensor
    # ----------------------------------------

    @staticmethod
    def image_to_tensor(image):
        """
        Converts PIL image to normalized tensor.

        Output:

        (3,H,W)

        Values in [0,1]
        """

        tensor = transforms.ToTensor()(image)

        return tensor

    # ----------------------------------------
    # Tensor -> Image
    # ----------------------------------------

    @staticmethod
    def tensor_to_image(tensor):
        """
        Converts tensor back to PIL image.
        """

        tensor = tensor.detach().cpu().clamp(0, 1)

        return transforms.ToPILImage()(tensor)

    # ----------------------------------------
    # Save Image
    # ----------------------------------------

    @staticmethod
    def save_image(image, path):
        """
        Saves PIL image.
        """

        Path(path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        image.save(path)

    # ----------------------------------------
    # Save Tensor
    # ----------------------------------------

    @staticmethod
    def save_tensor(tensor, path):
        """
        Saves tensor directly as image.
        """

        image = ImageUtils.tensor_to_image(
            tensor
        )

        ImageUtils.save_image(
            image,
            path
        )

    # ----------------------------------------
    # Get Image Size
    # ----------------------------------------

    @staticmethod
    def get_size(image):

        return image.size

    # ----------------------------------------
    # Normalize Tensor
    # ----------------------------------------

    @staticmethod
    def normalize(tensor):
        """
        ImageNet normalization.

        Can be enabled if experimenting with
        pretrained backbones.

        Currently unused by the project.
        """

        normalize = transforms.Normalize(

            mean=[0.485, 0.456, 0.406],

            std=[0.229, 0.224, 0.225]

        )

        return normalize(tensor)

    # ----------------------------------------
    # Denormalize Tensor
    # ----------------------------------------

    @staticmethod
    def denormalize(tensor):

        mean = torch.tensor(
            [0.485, 0.456, 0.406],
            device=tensor.device
        ).view(3, 1, 1)

        std = torch.tensor(
            [0.229, 0.224, 0.225],
            device=tensor.device
        ).view(3, 1, 1)

        return tensor * std + mean