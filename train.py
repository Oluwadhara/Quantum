"""
train.py

Training entry point for the
Quantum-Safe AI Steganography System.

Responsibilities
----------------
1. Load datasets
2. Create dataloaders
3. Build the model
4. Create the trainer
5. Start training

No model logic lives here.
"""

from torch.utils.data import DataLoader

from models.dataset import QuantumStegoDataset

from models.stego_model import StegoModel
from models.trainer import Trainer

# --------------------------------------------------
# Dataset
# --------------------------------------------------

TRAIN_IMAGES = (
    "data/train"
)

VALIDATION_IMAGES = (
    "data/validation"
)

MESSAGE_FILE = (
    "data/secret_messages/messages.txt"
)

# --------------------------------------------------
# Training
# --------------------------------------------------

IMAGE_SIZE = (
    64,
    64
)

# BATCH_SIZE = 8

# EPOCHS = 100

BATCH_SIZE = 2

EPOCHS = 2

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-5

# NUM_WORKERS = 4

NUM_WORKERS = 0

DEVICE = (
    "cuda"
    if __import__("torch").cuda.is_available()
    else "cpu"
)

# --------------------------------------------------
# Training Dataset
# --------------------------------------------------

train_dataset = QuantumStegoDataset(

    image_folder=TRAIN_IMAGES,

    message_file=MESSAGE_FILE,

    image_size=IMAGE_SIZE,

    train=True

)

# --------------------------------------------------
# Validation Dataset
# --------------------------------------------------

validation_dataset = QuantumStegoDataset(

    image_folder=VALIDATION_IMAGES,

    message_file=MESSAGE_FILE,

    image_size=IMAGE_SIZE,

    train=False

)

# --------------------------------------------------
# DataLoaders
# --------------------------------------------------

train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    num_workers=NUM_WORKERS,

    pin_memory=True

)

validation_loader = DataLoader(

    validation_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=NUM_WORKERS,

    pin_memory=True

)

# --------------------------------------------------
# Dataset Summary
# --------------------------------------------------

print("=" * 60)

print("Dataset Summary")

print("=" * 60)

print()

print(

    "Training Images:",

    len(train_dataset)

)

print(

    "Validation Images:",

    len(validation_dataset)

)

print()

print("=" * 60)

# --------------------------------------------------
# Training Dataset
# --------------------------------------------------

train_dataset = QuantumStegoDataset(

    image_folder=TRAIN_IMAGES,

    message_file=MESSAGE_FILE,

    image_size=IMAGE_SIZE,

    train=True

)

# --------------------------------------------------
# Validation Dataset
# --------------------------------------------------

validation_dataset = QuantumStegoDataset(

    image_folder=VALIDATION_IMAGES,

    message_file=MESSAGE_FILE,

    image_size=IMAGE_SIZE,

    train=False

)

# --------------------------------------------------
# DataLoaders
# --------------------------------------------------

train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    num_workers=NUM_WORKERS,

    pin_memory=True

)

validation_loader = DataLoader(

    validation_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=NUM_WORKERS,

    pin_memory=True

)

# --------------------------------------------------
# Dataset Summary
# --------------------------------------------------

print("=" * 60)

print("Dataset Summary")

print("=" * 60)

print()

print(

    "Training Images:",

    len(train_dataset)

)

print(

    "Validation Images:",

    len(validation_dataset)

)

print()

print("=" * 60)

# --------------------------------------------------
    # Build Model
    # --------------------------------------------------

model = StegoModel()

    # --------------------------------------------------
    # Trainer
    # --------------------------------------------------

trainer = Trainer(

        model=model,

        train_loader=train_loader,

        val_loader=validation_loader,

        device=DEVICE,

        learning_rate=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY

    )

trainer.summary()

    # --------------------------------------------------
    # Train
    # --------------------------------------------------

trainer.fit(

        epochs=EPOCHS

    )

print()

print("=" * 60)

print("Training Finished")

print("=" * 60)