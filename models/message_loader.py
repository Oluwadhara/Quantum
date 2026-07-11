"""
message_loader.py

Loads secret messages for training.

The dataset requests a random message
whenever it needs a new payload.
"""

from pathlib import Path
import random


class MessageLoader:

    def __init__(
        self,
        message_file,
        seed=None
    ):

        self.message_file = Path(message_file)

        if not self.message_file.exists():

            raise FileNotFoundError(
                f"Message file not found: {message_file}"
            )

        self.messages = self._load_messages()

        if len(self.messages) == 0:

            raise ValueError(
                "No messages found."
            )

        self.random = random.Random(seed)

    def _load_messages(self):

        with open(
            self.message_file,
            "r",
            encoding="utf-8"
        ) as f:

            messages = [
                line.strip()
                for line in f
                if line.strip()
            ]

        return messages

    def get_random_message(self):

        return self.random.choice(
            self.messages
        )

    def __len__(self):

        return len(self.messages)