"""
test.py

Inference script for the
Quantum-Safe AI Steganography System.

Pipeline

Load Trained Model
        ↓
Load Cover Image
        ↓
Encrypt Message
        ↓
Create Payload
        ↓
Embed Payload
        ↓
Recover Payload
        ↓
Decrypt Message
        ↓
Compute Metrics
        ↓
Save Stego Image
"""

from pathlib import Path

import torch

from models.stego_model import StegoModel

from crypto.pqc_service import PQCService
from crypto.payload_formatter import PayloadFormatter

from utils.bit_utils import BitUtils
from utils.image_utils import ImageUtils
from utils.metrics import Metrics
from crypto.key_manager import KeyManager
from crypto.pqc_service import PQCService
from crypto.payload_formatter import PayloadFormatter

# ----------------------------------------------------
# Configuration
# ----------------------------------------------------

DEVICE = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else

    "cpu"

)

CHECKPOINT = "checkpoints/best_model.pth"

IMAGE_PATH = "demo/cover.png"

OUTPUT_IMAGE = "demo/stego.png"

MESSAGE = (

    "Quantum-Safe AI Steganography"

)

# ----------------------------------------------------
# Load Model
# ----------------------------------------------------

print("=" * 60)

print("QUANTUM-SAFE AI STEGANOGRAPHY")

print("=" * 60)

print()

print("Loading Model...")

model = StegoModel().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=False
)

model.eval()

print("Model Loaded Successfully")

print()

# ----------------------------------------------------
# Load Cover Image
# ----------------------------------------------------

print("Loading Cover Image...")

cover_image = ImageUtils.load_image(

    IMAGE_PATH

)

cover_image = ImageUtils.resize(

    cover_image,

    (256, 256)

)

cover_tensor = ImageUtils.image_to_tensor(

    cover_image

).unsqueeze(0).to(DEVICE)

print("Cover Image Loaded")

print()

# ----------------------------------------------------
# Encrypt Message
# ----------------------------------------------------

print("Encrypting Message...")

# Generate receiver ML-KEM keypair
public_key, secret_key = (

    KeyManager.generate_mlkem_keypair()

)

# Encrypt the message
encrypted_package = PQCService.encrypt(

    MESSAGE,

    public_key

)

print("Encryption Complete")

print()

# ----------------------------------------------------
# Format Payload
# ----------------------------------------------------

print("Formatting Payload...")

payload_bytes = PayloadFormatter.format(

    encrypted_package

)

payload_tensor = BitUtils.bytes_to_tensor(

    payload_bytes

).unsqueeze(0).to(DEVICE)

print(

    "Payload Shape:",

    payload_tensor.shape

)

print()

# ----------------------------------------------------
# Display Information
# ----------------------------------------------------

print("Input Summary")

print(

    "Message:",

    MESSAGE

)

print(

    "Payload Size:",

    len(payload_bytes),

    "bytes"

)

print(

    "Payload Bits:",

    payload_tensor.numel()

)

print()

# ----------------------------------------------------
# Run Inference
# ----------------------------------------------------

print("Running Inference...")

with torch.no_grad():

    output = model(

        cover_tensor,

        payload_tensor

    )

print("Inference Complete")

print()

# ----------------------------------------------------
# Extract Outputs
# ----------------------------------------------------

stego_image = output.stego_image

recovered_probability = (

    output.recovered_payload_probability

)

print("Stego Image Shape:")

print(

    stego_image.shape

)

print()

print("Recovered Payload Shape:")

print(

    recovered_probability.shape

)

print()

# ----------------------------------------------------
# Save Stego Image
# ----------------------------------------------------

print("Saving Stego Image...")

ImageUtils.tensor_to_image(

    stego_image.squeeze(0)

).save(

    OUTPUT_IMAGE

)

print(

    "Saved:",

    OUTPUT_IMAGE

)

print()

# ----------------------------------------------------
# Recover Payload Bits
# ----------------------------------------------------

print("Recovering Payload...")

recovered_bits = (

    recovered_probability > 0.5

).float()

print(

    "Recovered Bits:",

    recovered_bits.shape

)

print()

# ----------------------------------------------------
# Bits → Bytes
# ----------------------------------------------------

recovered_payload = (

    BitUtils.tensor_to_bytes(

        recovered_bits.squeeze(0)

    )

)

print(

    "Recovered Payload Size:",

    len(recovered_payload),

    "bytes"

)

print()

# ----------------------------------------------------
# Recover Encrypted Package
# ----------------------------------------------------

print("\nPayload Match:")
print(torch.equal(payload_tensor.cpu(), recovered_bits.cpu()))

num_errors = (payload_tensor.cpu() != recovered_bits.cpu()).sum()

print("Bit Errors:", num_errors.item())

print("Recovering Encrypted Package...")

recovered_package = (

    PayloadFormatter.recover(

        recovered_payload

    )

)

print("Encrypted Package Recovered")

print()

# ----------------------------------------------------
# Decrypt Message
# ----------------------------------------------------

print("Decrypting Message...")

recovered_message = PQCService.decrypt(

    recovered_package,

    secret_key

)

print("Recovered Message:")

print(

    recovered_message

)

print()

print(

    "Message Match:",

    recovered_message == MESSAGE

)

print()

# ----------------------------------------------------
# Compute Metrics
# ----------------------------------------------------

print("Computing Metrics...")

psnr = Metrics.psnr(

    cover_tensor,

    stego_image

)

ssim = Metrics.ssim(

    cover_tensor,

    stego_image

)

ber = Metrics.ber(

    payload_tensor,

    recovered_bits

)

print()

print("PSNR:")

print(psnr)

print()

print("SSIM:")

print(ssim)

print()

print("BER:")

print(ber)

print()

# ----------------------------------------------------
# Convert Images to NumPy
# ----------------------------------------------------

cover_np = (

    cover_tensor.squeeze(0)
    .permute(1, 2, 0)
    .cpu()
    .numpy()

)

stego_np = (

    stego_image.squeeze(0)
    .permute(1, 2, 0)
    .cpu()
    .numpy()

)

cover_np = (

    cover_np * 255

).astype("uint8")

stego_np = (

    stego_np * 255

).astype("uint8")

# ----------------------------------------------------
# Compute Metrics
# ----------------------------------------------------

psnr = Metrics.psnr(

    cover_np,

    stego_np

)

ssim = Metrics.ssim(

    cover_np,

    stego_np

)

ber = Metrics.bit_error_rate(

    payload_tensor.squeeze(0)
    .cpu()
    .numpy(),

    recovered_bits.squeeze(0)
    .cpu()
    .numpy()

)

# ----------------------------------------------------
# Final Report
# ----------------------------------------------------

print("=" * 60)

print("INFERENCE RESULTS")

print("=" * 60)

print()

print(

    "Recovered Message:"

)

print(

    recovered_message

)

print()

print(

    "Message Match:",

    recovered_message == MESSAGE

)

print()

print(

    f"PSNR : {psnr:.4f} dB"

)

print(

    f"SSIM : {ssim:.6f}"

)

print(

    f"BER  : {ber:.8f}"

)

print()

print(

    "Stego Image Saved To:"

)

print(

    OUTPUT_IMAGE

)

print()

print("=" * 60)

print(

    "Inference Complete"

)

print("=" * 60)