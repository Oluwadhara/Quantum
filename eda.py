from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import random

# -----------------------------
# Dataset Paths
# -----------------------------

DIV2K_TRAIN = Path("data/train/DIV2K_train_HR")
BOSSBASE = Path("data/train/BOSSbase_1.01")
DIV2K_VALID = Path("data/validation")
TEST = Path("data/test")

OUTPUT = Path("eda_results")
OUTPUT.mkdir(exist_ok=True)

# -----------------------------
# Collect Images
# -----------------------------

extensions = (".png", ".jpg", ".jpeg", ".bmp", ".pgm")

datasets = {
    "DIV2K Train": [
        f for f in DIV2K_TRAIN.rglob("*")
        if f.suffix.lower() in extensions
    ],

    "BOSSBase": [
        f for f in BOSSBASE.rglob("*")
        if f.suffix.lower() in extensions
    ],

    "Validation": [
        f for f in DIV2K_VALID.rglob("*")
        if f.suffix.lower() in extensions
    ],

    "Test": [
        f for f in TEST.rglob("*")
        if f.suffix.lower() in extensions
    ]
}

# -----------------------------
# Collect Images
# -----------------------------

extensions = (".png", ".jpg", ".jpeg", ".bmp", ".pgm")

datasets = {
    "DIV2K Train": [
        f for f in DIV2K_TRAIN.rglob("*")
        if f.suffix.lower() in extensions
    ],

    "BOSSBase": [
        f for f in BOSSBASE.rglob("*")
        if f.suffix.lower() in extensions
    ],

    "Validation": [
        f for f in DIV2K_VALID.rglob("*")
        if f.suffix.lower() in extensions
    ],

    "Test": [
        f for f in TEST.rglob("*")
        if f.suffix.lower() in extensions
    ]
}

for k in datasets:
    datasets[k] = [
        x for x in datasets[k]
        if x.suffix.lower() in extensions
    ]

# -----------------------------
# Counts
# -----------------------------

counts = {k: len(v) for k, v in datasets.items()}

print(counts)

print("Preparing random sample for EDA...")

MAX_IMAGES = 500

sampled_datasets = {}

for name, files in datasets.items():

    if len(files) > MAX_IMAGES:
        sampled_datasets[name] = random.sample(files, MAX_IMAGES)
    else:
        sampled_datasets[name] = files

plt.figure(figsize=(7,7))

plt.pie(
    counts.values(),
    labels=counts.keys(),
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Dataset Composition")

plt.savefig(
    OUTPUT/"dataset_pie.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

plt.figure(figsize=(8,5))

plt.bar(
    counts.keys(),
    counts.values()
)

plt.ylabel("Number of Images")
plt.title("Images Per Dataset")

plt.savefig(
    OUTPUT/"dataset_bar.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

widths = []
heights = []

print("Computing image resolutions...")

for files in sampled_datasets.values():

    for img_path in files:

        img = cv2.imread(str(img_path))

        if img is None:
            continue

        h, w = img.shape[:2]

        widths.append(w)
        heights.append(h)

plt.figure(figsize=(8,5))

plt.hist(
    widths,
    bins=20,
    alpha=0.6,
    label="Width"
)

plt.hist(
    heights,
    bins=20,
    alpha=0.6,
    label="Height"
)

plt.legend()

plt.xlabel("Pixels")
plt.ylabel("Frequency")

plt.title("Image Resolution Distribution")

plt.savefig(
    OUTPUT/"resolution_histogram.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Computing RGB distributions...")

hist_r = np.zeros(256)
hist_g = np.zeros(256)
hist_b = np.zeros(256)

for files in sampled_datasets.values():

    for img_path in files:

        img = cv2.imread(str(img_path))

        if img is None:
            continue

        img = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        # Downsample for speed
        img = img[::20, ::20]

        hist_r += np.histogram(
            img[:, :, 0],
            bins=256,
            range=(0,255)
        )[0]

        hist_g += np.histogram(
            img[:, :, 1],
            bins=256,
            range=(0,255)
        )[0]

        hist_b += np.histogram(
            img[:, :, 2],
            bins=256,
            range=(0,255)
        )[0]

plt.figure(figsize=(8,5))

plt.plot(hist_r, label="Red")
plt.plot(hist_g, label="Green")
plt.plot(hist_b, label="Blue")

plt.legend()

plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")

plt.title("RGB Channel Distribution")

plt.legend()

plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")

plt.title("RGB Channel Distribution")

plt.savefig(
    OUTPUT/"rgb_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

def save_samples(files, title, filename):

    plt.figure(figsize=(10,6))

    for i, img_path in enumerate(files[:6]):

        img = cv2.imread(str(img_path))

        img = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        plt.subplot(2,3,i+1)

        plt.imshow(img)

        plt.axis("off")

    plt.suptitle(title)

    plt.savefig(
        OUTPUT/filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

save_samples(
    datasets["DIV2K Train"],
    "DIV2K Samples",
    "div2k_samples.png"
)

save_samples(
    datasets["BOSSBase"],
    "BOSSBase Samples",
    "bossbase_samples.png"
)

save_samples(
    datasets["Validation"],
    "Validation Samples",
    "validation_samples.png"
)