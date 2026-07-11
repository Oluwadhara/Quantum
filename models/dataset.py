"""
dataset.py

PyTorch Dataset for Quantum-Safe AI Steganography.
"""

from pathlib import Path

from torch.utils.data import Dataset

from models.message_loader import MessageLoader

from crypto.key_manager import KeyManager
from crypto.pqc_service import PQCService
from crypto.payload_formatter import PayloadFormatter

from utils.bit_utils import BitUtils
from utils.image_utils import ImageUtils


class QuantumStegoDataset(Dataset):
    """
    Dataset for training and evaluating the
    Quantum-Safe AI Steganography framework.

    Pipeline

    Image
        ↓
    Resize
        ↓
    (Augment if training)
        ↓
    Tensor

    Message
        ↓
    ML-KEM
        ↓
    AES-256-GCM
        ↓
    Payload Formatter
        ↓
    Payload Tensor
    """

    SUPPORTED_EXTENSIONS = (
        "*.png",
        "*.jpg",
        "*.jpeg",
        "*.bmp",
        "*.pgm",
    )

    def __init__(
        self,
        image_folder,
        message_file,
        image_size=(256, 256),
        train=True,
        seed=None,
    ):

        self.image_folder = Path(image_folder)
        self.image_size = image_size
        self.train = train

        # ----------------------------------------
        # Load every supported image recursively
        # ----------------------------------------

        self.images = []

        for extension in self.SUPPORTED_EXTENSIONS:
            self.images.extend(
                self.image_folder.rglob(extension)
            )

        self.images = sorted(self.images)

        if len(self.images) == 0:
            raise ValueError(
                f"No supported images found in {self.image_folder}"
            )

        # ----------------------------------------
        # Message Loader
        # ----------------------------------------

        self.message_loader = MessageLoader(
            message_file,
            seed
        )

        # ----------------------------------------
        # Generate one ML-KEM keypair
        # Reused throughout training.
        # Each sample still performs a fresh
        # encapsulation.
        # ----------------------------------------

        self.public_key, self.secret_key = (
            KeyManager.generate_mlkem_keypair()
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image_path = self.images[index]

        # ----------------------------------------
        # Load Image
        # (ImageUtils converts every image
        # to RGB automatically)
        # ----------------------------------------

        image = ImageUtils.load_image(
            image_path
        )

        cover_image = image.copy()

        # ----------------------------------------
        # Resize
        # ----------------------------------------

        image = ImageUtils.resize(
            image,
            self.image_size
        )

        # ----------------------------------------
        # Augmentation
        # Training only
        # ----------------------------------------

        if self.train:
            image = ImageUtils.augment(image)

        # ----------------------------------------
        # Convert to tensor
        # ----------------------------------------

        image_tensor = ImageUtils.image_to_tensor(
            image
        )

        # ----------------------------------------
        # Select random message
        # ----------------------------------------

        message = self.message_loader.get_random_message()

        # ----------------------------------------
        # Encrypt
        # ----------------------------------------

        package = PQCService.encrypt(
            message,
            self.public_key
        )

        # ----------------------------------------
        # Convert encrypted package into
        # fixed-length payload
        # ----------------------------------------

        payload = PayloadFormatter.format(
            package
        )

        if len(payload) != PayloadFormatter.payload_capacity_bytes():
            raise ValueError(
                "Payload size mismatch."
            )

        # ----------------------------------------
        # Payload → Tensor
        # ----------------------------------------

        payload_tensor = BitUtils.bytes_to_tensor(
            payload
        )

        # ----------------------------------------
        # Return training sample
        # ----------------------------------------

        return {

            "image": image_tensor,

            "cover_image": cover_image,

            "payload": payload_tensor,

            "message": message,

            "filename": image_path.name,

            "payload_size": len(payload),

            "image_size": tuple(image_tensor.shape),

        }