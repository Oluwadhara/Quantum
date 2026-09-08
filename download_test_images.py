from io import BytesIO
import os
import random
import requests
from PIL import Image

# Configuration
OUTPUT_DIR = "cnn_test_images"
TOTAL_IMAGES = 200
FORMATS = [".png", ".jpg", ".jpeg", ".bmp", ".pgm"]
MIN_SIZE = 150  # Minimum width/height in pixels
MAX_SIZE = 800  # Maximum width/height in pixels


def download_random_images():
  os.makedirs(OUTPUT_DIR, exist_ok=True)
  print(f"Downloading {TOTAL_IMAGES} random images to '{OUTPUT_DIR}'...\n")

  success_count = 0
  while success_count < TOTAL_IMAGES:
    # 1. Generate random dimensions for each image
    width = random.randint(MIN_SIZE, MAX_SIZE)
    height = random.randint(MIN_SIZE, MAX_SIZE)

    # 2. Pick a random file extension from your list
    ext = random.choice(FORMATS)
    filename = f"image_{success_count + 1:03d}{ext}"
    filepath = os.path.join(OUTPUT_DIR, filename)

    try:
      # 3. Fetch real photographic data at the generated dimensions
      url = f"https://picsum.photos/{width}/{height}"
      response = requests.get(url, timeout=10)
      response.raise_for_status()

      # Load byte stream into PIL Image
      img = Image.open(BytesIO(response.content))

      # 4. Handle format-specific color mode conversions
      if ext == ".pgm":
        # PGM strictly requires 8-bit grayscale ('L') or 1-bit ('1')
        img = img.convert("L")
      elif ext in [".jpg", ".jpeg", ".bmp"] and img.mode in ("RGBA", "P"):
        # Strip transparency alpha channels to prevent JPEG/BMP encoding errors
        img = img.convert("RGB")

      # 5. Save in the targeted format
      img.save(filepath)
      success_count += 1
      print(
          f"[{success_count:03d}/{TOTAL_IMAGES}] Saved {filename} ({width}x{height})"
      )

    except Exception as e:
      print(f"Network or decoding glitch ({e}). Retrying new image...")

  print(
      f"\nSuccess! All {TOTAL_IMAGES} images are ready for testing in"
      f" '{OUTPUT_DIR}'."
  )


if __name__ == "__main__":
  download_random_images()