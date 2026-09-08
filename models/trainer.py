"""
trainer.py

Training utilities for the
Quantum-Safe AI Steganography Network.

Responsibilities
----------------
1. Configure optimizer.
2. Configure scheduler.
3. Compute losses.
4. Train the model.
5. Validate the model.
6. Save checkpoints.
"""


from pathlib import Path

import torch
import torch.nn as nn

from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from pathlib import Path

class Trainer:
    """
    Handles training and validation
    of the complete steganography model.
    """

    def __init__(

        self,

        model,

        train_loader,

        val_loader,

        device,

        learning_rate=1e-4,

        weight_decay=1e-5,

        checkpoint_dir="checkpoints"

    ):

        Path("checkpoints").mkdir(
            exist_ok=True
        )

        self.model = model

        self.train_loader = train_loader

        self.val_loader = val_loader

        self.device = torch.device(device)

        self.model.to(self.device)
        # ---------------------------------
        # Optimizer
        # ---------------------------------

        self.optimizer = AdamW(

            self.model.parameters(),

            lr=learning_rate,

            weight_decay=weight_decay

        )

        # ---------------------------------
        # Scheduler
        # ---------------------------------

        self.scheduler = CosineAnnealingLR(

            self.optimizer,

            T_max=50

        )

        # ---------------------------------
        # Checkpoints
        # ---------------------------------

        self.checkpoint_dir = Path(

            checkpoint_dir

        )

        self.checkpoint_dir.mkdir(

            parents=True,

            exist_ok=True

        )

        # ---------------------------------
        # Tracking
        # ---------------------------------

        self.current_epoch = 0

        self.best_validation_loss = float("inf")

        # ---------------------------------
        # Loss Functions
        # ---------------------------------

        self.image_loss = nn.MSELoss()

        self.payload_loss = nn.BCEWithLogitsLoss()

    @property
    def num_parameters(self):

        return sum(

            parameter.numel()

            for parameter in self.model.parameters()

            if parameter.requires_grad

        )
    
    def summary(self):

        print("=" * 60)

        print("Quantum-Safe Trainer")

        print("=" * 60)

        print()

        print(

            "Device:",

            self.device

        )

        print(

            "Trainable Parameters:",

            f"{self.num_parameters:,}"

        )

        print()

        print(

            "Optimizer: AdamW"

        )

        print(

            "Scheduler: CosineAnnealingLR"

        )

        print(

            "Image Loss: MSE"

        )

        print(

            "Payload Loss: BCEWithLogits"

        )

        print()

        print("=" * 60)

# ----------------------------------------------------
# Loss Computation
# ----------------------------------------------------

    def compute_loss(

        self,

        outputs,

        cover_images,

        payloads

    ):
        """
        Compute the total training loss.

        Returns
        -------
        dict

            image_loss

            payload_loss

            total_loss
        """

        # ----------------------------------
        # Image Reconstruction Loss
        # ----------------------------------

        image_loss = self.image_loss(

            outputs.stego_image,

            cover_images

        )

        # ----------------------------------
        # Payload Recovery Loss
        # ----------------------------------

        payload_loss = self.payload_loss(

            outputs.recovered_payload_logits,

            payloads

        )

        # ----------------------------------
        # Total Loss
        # ----------------------------------

        total_loss = (

            image_loss +

            payload_loss

        )

        return {

            "image_loss": image_loss,

            "payload_loss": payload_loss,

            "total_loss": total_loss

        }
    
# ----------------------------------------------------
# Batch Preparation
# ----------------------------------------------------

    def prepare_batch(

        self,

        batch

    ):
        """
        Move a batch onto the selected device.

        Expected batch format

        (

            cover_image,

            payload

        )
        """

        cover_images = batch["image"]

        payloads = batch["payload"]

        cover_images = cover_images.to(

            self.device

        )

        payloads = payloads.to(

            self.device

        )

        return cover_images, payloads
    
# ----------------------------------------------------
# One Training Step
# ----------------------------------------------------

    def training_step(

        self,

        batch

    ):

        self.model.train()

        cover_images, payloads = self.prepare_batch(

            batch

        )

        self.optimizer.zero_grad()

        outputs = self.model(

            cover_images,

            payloads

        )

        losses = self.compute_loss(

            outputs,

            cover_images,

            payloads

        )

        import time

        start = time.time()

        outputs = self.model(
            cover_images,
            payloads
        )

        print(f"Forward: {time.time() - start:.2f}s")

        start = time.time()

        losses["total_loss"].backward()

        print(f"Backward: {time.time() - start:.2f}s")

        self.optimizer.step()

        

        return {

            "outputs": outputs,

            **losses

        }
    
# ----------------------------------------------------
# One Validation Step
# ----------------------------------------------------

    @torch.no_grad()

    def validation_step(

        self,

        batch

    ):

        self.model.eval()

        cover_images, payloads = self.prepare_batch(

            batch

        )

        outputs = self.model(

            cover_images,

            payloads

        )

        losses = self.compute_loss(

            outputs,

            cover_images,

            payloads

        )

        return {

            "outputs": outputs,

            **losses

        }
    
# ----------------------------------------------------
# Train One Epoch
# ----------------------------------------------------

    def train_epoch(self):
        """
        Train the model for one epoch.
        """

        self.model.train()

        total_loss = 0.0
        total_image_loss = 0.0
        total_payload_loss = 0.0

        num_batches = len(self.train_loader)

        for batch in self.train_loader:

            results = self.training_step(
                batch
            )

            total_loss += results[
                "total_loss"
            ].item()

            total_image_loss += results[
                "image_loss"
            ].item()

            total_payload_loss += results[
                "payload_loss"
            ].item()

        return {

            "total_loss":
                total_loss / num_batches,

            "image_loss":
                total_image_loss / num_batches,

            "payload_loss":
                total_payload_loss / num_batches

        }
    
# ----------------------------------------------------
# Validate
# ----------------------------------------------------

    @torch.no_grad()

    def validate(self):
        """
        Evaluate the model on the
        validation dataset.
        """

        self.model.eval()

        total_loss = 0.0
        total_image_loss = 0.0
        total_payload_loss = 0.0

        num_batches = len(self.val_loader)

        for batch in self.val_loader:

            results = self.validation_step(
                batch
            )

            total_loss += results[
                "total_loss"
            ].item()

            total_image_loss += results[
                "image_loss"
            ].item()

            total_payload_loss += results[
                "payload_loss"
            ].item()

        return {

            "total_loss":
                total_loss / num_batches,

            "image_loss":
                total_image_loss / num_batches,

            "payload_loss":
                total_payload_loss / num_batches

        }
    
# ----------------------------------------------------
# Epoch Summary
# ----------------------------------------------------

    @staticmethod
    def log_epoch(
        epoch,
        train_metrics,
        validation_metrics
    ):

        print()

        print("=" * 60)

        print(
            f"Epoch {epoch}"
        )

        print("=" * 60)

        print()

        print("Training")

        print(
            "Total Loss:",
            f"{train_metrics['total_loss']:.6f}"
        )

        print(
            "Image Loss:",
            f"{train_metrics['image_loss']:.6f}"
        )

        print(
            "Payload Loss:",
            f"{train_metrics['payload_loss']:.6f}"
        )

        print()

        print("Validation")

        print(
            "Total Loss:",
            f"{validation_metrics['total_loss']:.6f}"
        )

        print(
            "Image Loss:",
            f"{validation_metrics['image_loss']:.6f}"
        )

        print(
            "Payload Loss:",
            f"{validation_metrics['payload_loss']:.6f}"
        )

        print()

        print("=" * 60)

# ----------------------------------------------------
# Save Checkpoint
# ----------------------------------------------------

    def save_checkpoint(

        self,

        epoch,

        validation_loss,

        filename="best_model.pth"

    ):
        """
        Save the complete training state.
        """

        checkpoint = {

            "epoch": epoch,

            "model_state_dict":

                self.model.state_dict(),

            "optimizer_state_dict":

                self.optimizer.state_dict(),

            "scheduler_state_dict":

                self.scheduler.state_dict(),

            "validation_loss":

                validation_loss

        }

        torch.save(

            checkpoint,

            self.checkpoint_dir / filename

        )

        print()

        print(

            "Checkpoint Saved:",

            filename

        )

# ----------------------------------------------------
# Load Checkpoint
# ----------------------------------------------------

    def load_checkpoint(

        self,

        filename="best_model.pth"

    ):
        """
        Restore a saved checkpoint.
        """

        path = self.checkpoint_dir / filename

        checkpoint = torch.load(

            path,

            map_location=self.device

        )

        self.model.load_state_dict(

            checkpoint["model_state_dict"]

        )

        self.optimizer.load_state_dict(

            checkpoint["optimizer_state_dict"]

        )

        self.scheduler.load_state_dict(

            checkpoint["scheduler_state_dict"]

        )

        self.current_epoch = checkpoint["epoch"]

        self.best_validation_loss = checkpoint[

            "validation_loss"

        ]

        print()

        print(

            "Checkpoint Loaded:",

            filename

        )

# ----------------------------------------------------
# Training Loop
# ----------------------------------------------------

    def fit(

        self,

        epochs

    ):
        """
        Train the model for the
        specified number of epochs.
        """

        print()

        print("=" * 60)

        print(

            "Starting Training"

        )

        print("=" * 60)

        for epoch in range(

            1,

            epochs + 1

        ):

            self.current_epoch = epoch

            train_metrics = self.train_epoch()

            validation_metrics = self.validate()

            self.scheduler.step()

            self.log_epoch(

                epoch,

                train_metrics,

                validation_metrics

            )

            validation_loss = validation_metrics[

                "total_loss"

            ]

            if (

                validation_loss

                <

                self.best_validation_loss

            ):

                self.best_validation_loss = (

                    validation_loss

                )

                self.save_checkpoint(

                    epoch,

                    validation_loss

                )

            # -----------------------------
            # Save latest checkpoint
            # -----------------------------

            torch.save(

                {

                    "epoch": epoch,

                    "model_state_dict": self.model.state_dict(),

                    "optimizer_state_dict": self.optimizer.state_dict(),

                },

                "checkpoints/latest.pt"

            )

        print()

        print("=" * 60)

        print(

            "Training Complete"

        )

        print("=" * 60)