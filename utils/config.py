"""
config.py

Central configuration for the project.
"""

# ============================
# Cryptography
# ============================

AES_KEY_SIZE = 32          # 256 bits
NONCE_SIZE = 12            # AES-GCM standard
TAG_SIZE = 16              # AES-GCM authentication tag

MLKEM_ALGORITHM = "ML-KEM-768"

# ============================
# Payload Configuration
# ============================

# Fixed payload size (bytes)
PAYLOAD_SIZE = 2048

# Same payload expressed in bits
PAYLOAD_BITS = PAYLOAD_SIZE * 8

# ============================
# Image Configuration
# ============================

IMAGE_SIZE = (256, 256)

IMAGE_CHANNELS = 3

# ============================
# Training
# ============================

BATCH_SIZE = 8

LEARNING_RATE = 1e-4

NUM_EPOCHS = 100