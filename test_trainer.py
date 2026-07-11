"""
test_trainer.py

Unit test for the Quantum-Safe
Trainer.
"""

import torch
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader

from models.stego_model import StegoModel
from models.trainer import Trainer


def main():

    print("=" * 60)
    print("TRAINER TEST")
    print("=" * 60)

    # --------------------------------------------------
    # Dummy Dataset
    # --------------------------------------------------

    covers = torch.rand(

        8,

        3,

        256,

        256

    )

    payloads = torch.randint(

        0,

        2,

        (

            8,

            16384

        ),

        dtype=torch.float32

    )

    dataset = TensorDataset(

        covers,

        payloads

    )

    train_loader = DataLoader(

        dataset,

        batch_size=2,

        shuffle=True

    )

    val_loader = DataLoader(

        dataset,

        batch_size=2,

        shuffle=False

    )

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = StegoModel()

    # --------------------------------------------------
    # Trainer
    # --------------------------------------------------

    trainer = Trainer(

        model=model,

        train_loader=train_loader,

        val_loader=val_loader,

        device="cpu"

    )

    trainer.summary()

    # --------------------------------------------------
    # Train One Epoch
    # --------------------------------------------------

    print()

    print("Training One Epoch...")

    train_metrics = trainer.train_epoch()

    print()

    print("Training Metrics")

    for key, value in train_metrics.items():

        print(

            f"{key}: {value:.6f}"

        )

    # --------------------------------------------------
    # Validate
    # --------------------------------------------------

    print()

    print("Validation...")

    validation_metrics = trainer.validate()

    print()

    print("Validation Metrics")

    for key, value in validation_metrics.items():

        print(

            f"{key}: {value:.6f}"

        )

    # --------------------------------------------------
    # Save Checkpoint
    # --------------------------------------------------

    trainer.save_checkpoint(

        epoch=1,

        validation_loss=validation_metrics["total_loss"],

        filename="trainer_test_checkpoint.pth"

    )

    # --------------------------------------------------
    # Load Checkpoint
    # --------------------------------------------------

    trainer.load_checkpoint(

        filename="trainer_test_checkpoint.pth"

    )

    print()

    print("=" * 60)

    print("Trainer Test Successful!")

    print("=" * 60)


if __name__ == "__main__":

    main()