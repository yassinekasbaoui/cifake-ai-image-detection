import ast
import json
from pathlib import Path


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def code_cell(source: str) -> dict:
    cleaned = source.strip()
    # Validate Python syntax (ignoring Colab shell/magic lines starting with ! or %)
    non_magic_lines = [
        line if not (line.lstrip().startswith("!") or line.lstrip().startswith("%")) else "pass"
        for line in cleaned.splitlines()
    ]
    ast.parse("\n".join(non_magic_lines))
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in cleaned.splitlines()],
    }


cells = [
    md_cell(
        """
# Deep Learning Project: Detecting AI-Generated Images (CIFAKE) — PyTorch

**Course Requirement Checklist (Cahier des Charges 1):**
- **Framework:** PyTorch (`torch`, `torchvision`) with Mixed Precision (`AMP`)
- **Dataset:** CIFAKE (`100,000` train images, `20,000` test images, balanced `REAL` vs `FAKE`)
- **Reproducibility:** Fixed global seed (`42`), deterministic splits, checkpoints & plots saved to Google Drive
- **Baseline:** Custom 3-Block Convolutional Neural Network trained from scratch
- **Transfer Learning:** `MobileNetV2` (Phase 1: frozen feature extractor; Phase 2: fine-tuning top blocks at `1e-5`)
- **Robustness Stress-Testing:** JPEG Compression (`Q=90, 70, 50`), Gaussian Blur, Downscale/Upscale
- **Extension:** Probability Calibration (Reliability Diagram & Brier Score)
- **Error Analysis & Explainability:** 20 misclassified test samples + custom PyTorch **Grad-CAM** heatmaps
- **Critical & Ethical Analysis:** Failure modes, domain shift, and societal risks

> **Pro Tip for Colab Speed:** We store the **120,000 small image files** on Colab's fast local SSD (`/content/data`) so data loading doesn't bottleneck the GPU, while saving all **model weights, metrics, and plots permanently** to your Google Drive (`/content/drive/MyDrive/DL_CIFAKE_Project`).
"""
    ),
    md_cell(
        """
## 0. Environment Setup & Google Drive Connection
Run the cell below to link your Google Drive and create the project folders.
"""
    ),
    code_cell(
        """
import os
from pathlib import Path

# Detect Google Colab environment
IN_COLAB = False
try:
    import google.colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    PROJECT_DIR = Path('/content/drive/MyDrive/DL_CIFAKE_Project')
    DATA_WORKDIR = Path('/content/data')
else:
    PROJECT_DIR = Path('./DL_CIFAKE_Project')
    DATA_WORKDIR = Path('./data')

CHECKPOINT_DIR = PROJECT_DIR / 'checkpoints'
RESULTS_DIR = PROJECT_DIR / 'results'

for folder in [PROJECT_DIR, CHECKPOINT_DIR, RESULTS_DIR, DATA_WORKDIR]:
    folder.mkdir(parents=True, exist_ok=True)

print(f"Running in Colab : {IN_COLAB}")
print(f"Project Drive Dir: {PROJECT_DIR}")
print(f"Fast Data Dir    : {DATA_WORKDIR}")
"""
    ),
    code_cell(
        """
# Ensure required packages are available (mostly pre-installed on Colab)
!pip install -q kagglehub scikit-learn tqdm pillow matplotlib seaborn
"""
    ),
    code_cell(
        """
import io
import json
import time
import copy
import random
import hashlib
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageFilter
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms, models

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, brier_score_loss
)
from sklearn.calibration import calibration_curve

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

SEED = 42
seed_everything(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"PyTorch version : {torch.__version__}")
print(f"Compute device  : {device}")
if device.type == 'cuda':
    print(f"GPU Name        : {torch.cuda.get_device_name(0)}")
else:
    print("WARNING: No GPU detected! In Colab, go to Runtime -> Change runtime type -> T4 GPU.")
"""
    ),
    md_cell(
        """
## 1. Data Acquisition & Exploratory Data Analysis (EDA)

We download the **CIFAKE** dataset (`birdy654/cifake-real-and-ai-generated-synthetic-images`) using `kagglehub`.
- If `kagglehub` asks for authentication, you can upload your `kaggle.json` file (from *Kaggle -> Account Settings -> Create New Token*) when prompted, or place it in `MyDrive/DL_CIFAKE_Project/kaggle.json`.
"""
    ),
    code_cell(
        """
import shutil
import zipfile
import kagglehub

DATASET_SLUG = "birdy654/cifake-real-and-ai-generated-synthetic-images"

def find_cifake_root(search_dir: Path):
    for root, dirs, _ in os.walk(search_dir):
        lower_dirs = {d.lower(): d for d in dirs}
        if "train" in lower_dirs and "test" in lower_dirs:
            return Path(root)
    return None

DATA_ROOT = find_cifake_root(DATA_WORKDIR)

if DATA_ROOT is None:
    print("Downloading CIFAKE dataset via kagglehub...")
    # Check if user placed kaggle.json inside their Drive project folder
    drive_kaggle = PROJECT_DIR / "kaggle.json"
    kaggle_home = Path.home() / ".kaggle"
    if drive_kaggle.exists() and not (kaggle_home / "kaggle.json").exists():
        kaggle_home.mkdir(parents=True, exist_ok=True)
        shutil.copy(drive_kaggle, kaggle_home / "kaggle.json")
        os.chmod(kaggle_home / "kaggle.json", 0o600)

    try:
        downloaded_path = Path(kagglehub.dataset_download(DATASET_SLUG))
    except Exception as e:
        print(f"kagglehub download failed ({e}).")
        if IN_COLAB:
            from google.colab import files
            print("Please upload your kaggle.json token to authenticate with Kaggle:")
            uploaded = files.upload()
            kaggle_home.mkdir(parents=True, exist_ok=True)
            for fname in uploaded:
                shutil.move(fname, kaggle_home / "kaggle.json")
                os.chmod(kaggle_home / "kaggle.json", 0o600)
            downloaded_path = Path(kagglehub.dataset_download(DATASET_SLUG))
        else:
            raise

    DATA_ROOT = find_cifake_root(downloaded_path)
    if DATA_ROOT is None:
        raise FileNotFoundError(f"Could not locate train/test folders inside {downloaded_path}")

print(f"Dataset ready at: {DATA_ROOT}")
"""
    ),
    code_cell(
        """
# Explicit label mapping: 0 = REAL (photograph), 1 = FAKE (AI-generated)
CLASS_TO_IDX = {"REAL": 0, "FAKE": 1}
IDX_TO_CLASS = {0: "REAL", 1: "FAKE"}

def collect_image_paths(split_dir: Path):
    samples = []
    for class_name, label in CLASS_TO_IDX.items():
        # Match directory case-insensitively
        matched_dir = next((d for d in split_dir.iterdir() if d.is_dir() and d.name.upper() == class_name), None)
        if matched_dir is None:
            raise FileNotFoundError(f"Missing class folder '{class_name}' in {split_dir}")
        for img_path in sorted(matched_dir.iterdir()):
            if img_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                samples.append((str(img_path), label))
    return samples

train_dir = next(d for d in DATA_ROOT.iterdir() if d.is_dir() and d.name.lower() == "train")
test_dir  = next(d for d in DATA_ROOT.iterdir() if d.is_dir() and d.name.lower() == "test")

all_train_samples = collect_image_paths(train_dir)
test_samples = collect_image_paths(test_dir)

print(f"Total Train/Val pool : {len(all_train_samples):,} images")
print(f"Untouched Test set   : {len(test_samples):,} images")

train_counts = Counter(label for _, label in all_train_samples)
test_counts = Counter(label for _, label in test_samples)
print("Train class balance  :", {IDX_TO_CLASS[k]: v for k, v in train_counts.items()})
print("Test class balance   :", {IDX_TO_CLASS[k]: v for k, v in test_counts.items()})
"""
    ),
    code_cell(
        """
# Visualize class distribution and sample 32x32 images
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].bar([IDX_TO_CLASS[k] for k in train_counts.keys()], train_counts.values(), color=["#4C72B0", "#DD8452"])
axes[0].set_title("Train Pool Class Balance")
axes[0].set_ylabel("Number of Images")

axes[1].bar([IDX_TO_CLASS[k] for k in test_counts.keys()], test_counts.values(), color=["#4C72B0", "#DD8452"])
axes[1].set_title("Test Set Class Balance")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "class_balance.png", dpi=150)
plt.show()

# Sample grid: 8 REAL and 8 FAKE images
real_examples = [p for p, l in all_train_samples if l == 0][:8]
fake_examples = [p for p, l in all_train_samples if l == 1][:8]

fig, axes = plt.subplots(2, 8, figsize=(14, 4))
for idx, p in enumerate(real_examples):
    img = Image.open(p)
    axes[0, idx].imshow(img)
    axes[0, idx].set_title(f"REAL ({img.size[0]}x{img.size[1]})", fontsize=8)
    axes[0, idx].axis("off")

for idx, p in enumerate(fake_examples):
    img = Image.open(p)
    axes[1, idx].imshow(img)
    axes[1, idx].set_title(f"FAKE ({img.size[0]}x{img.size[1]})", fontsize=8)
    axes[1, idx].axis("off")

plt.suptitle("CIFAKE Sample Images (Original Resolution: 32x32)", fontsize=12)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "sample_images.png", dpi=150)
plt.show()
"""
    ),
    code_cell(
        """
# Exact-Byte MD5 Duplicate & Data Leakage Check
def compute_md5(file_path: str) -> str:
    with open(file_path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

print("Checking for exact-byte duplicates (train internal & train-vs-test leakage)...")
train_hashes = {}
train_internal_dups = 0
for p, _ in tqdm(all_train_samples, desc="Hashing Train"):
    h = compute_md5(p)
    if h in train_hashes:
        train_internal_dups += 1
    else:
        train_hashes[h] = p

test_hashes = set()
test_internal_dups = 0
leakage_count = 0
for p, _ in tqdm(test_samples, desc="Hashing Test"):
    h = compute_md5(p)
    if h in test_hashes:
        test_internal_dups += 1
    test_hashes.add(h)
    if h in train_hashes:
        leakage_count += 1

print(f"Internal duplicates in Train : {train_internal_dups}")
print(f"Internal duplicates in Test  : {test_internal_dups}")
print(f"Exact Train <-> Test leakage : {leakage_count}")
"""
    ),
    md_cell(
        """
### 1.2 Stratified 90/10 Split & PyTorch DataLoaders

- **Split:** Fixed stratified `90% Train` (`90,000` images) / `10% Validation` (`10,000` images) using `seed=42`. The `20,000` test images are kept strictly untouched.
- **Resolution Note:** Pretrained ImageNet backbones (like MobileNetV2) require larger spatial inputs (`96x96` or `128x128`). Upscaling `32x32 -> 96x96` adapts the images to the backbone's receptive field; **note that interpolation does not create new information**.
- **PyTorch Normalization:** `MobileNetV2` weights in `torchvision` expect ImageNet channel statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`). Using the exact matching preprocessing is critical to avoid degraded transfer learning performance.
"""
    ),
    code_cell(
        """
IMG_SIZE = 96
BATCH_SIZE = 128
NUM_WORKERS = 2 if IN_COLAB else 0

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

class CIFAKEDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, float(label)

# Stratified 90/10 split on all_train_samples
labels_array = np.array([label for _, label in all_train_samples])
splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=SEED)
train_idx, val_idx = next(splitter.split(np.zeros(len(labels_array)), labels_array))

train_samples = [all_train_samples[i] for i in train_idx]
val_samples   = [all_train_samples[i] for i in val_idx]

train_dataset = CIFAKEDataset(train_samples, transform=train_transform)
val_dataset   = CIFAKEDataset(val_samples, transform=eval_transform)
test_dataset  = CIFAKEDataset(test_samples, transform=eval_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

print(f"Train batches : {len(train_loader)} ({len(train_dataset):,} images)")
print(f"Val batches   : {len(val_loader)} ({len(val_dataset):,} images)")
print(f"Test batches  : {len(test_loader)} ({len(test_dataset):,} images)")
"""
    ),
    md_cell(
        """
## 2. PyTorch Training & Evaluation Pipeline

We build a clean, reusable PyTorch training loop with:
- **`BCEWithLogitsLoss`** (combines Sigmoid + Binary Cross Entropy for numerical stability)
- **Automatic Mixed Precision (`AMP`)** for fast execution on the T4 GPU
- **Best Validation Checkpoint Saving** directly to your Google Drive
"""
    ),
    code_cell(
        """
def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (np.array(y_prob) >= threshold).astype(int)
    y_true = np.array(y_true).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }

@torch.no_grad()
def evaluate_model(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []
    use_amp = (device.type == 'cuda')

    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(inputs).squeeze(1)
            loss = criterion(logits, labels)

        probs = torch.sigmoid(logits)
        total_loss += loss.item() * inputs.size(0)
        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    metrics = compute_metrics(all_labels, all_probs)
    metrics["loss"] = avg_loss
    return metrics, np.array(all_labels), np.array(all_probs)

def train_model(model, train_loader, val_loader, optimizer, criterion, epochs, device, save_path, scheduler=None):
    use_amp = (device.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp) if use_amp else None

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_auc": []}
    best_val_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{epochs:02d}", leave=False)
        for inputs, labels in pbar:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(inputs).squeeze(1)
                loss = criterion(logits, labels)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == labels).sum().item()
            running_loss += loss.item() * inputs.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / len(train_loader.dataset)
        train_acc = correct / len(train_loader.dataset)

        val_metrics, _, _ = evaluate_model(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_auc"].append(val_metrics["roc_auc"])

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']:.4f} AUC: {val_metrics['roc_auc']:.4f}"
        )

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, save_path)

    elapsed = time.time() - start_time
    print(f"Training completed in {elapsed/60:.2f} min | Best Val Acc: {best_val_acc:.4f}")
    model.load_state_dict(best_weights)
    return model, history

def plot_history(history, title, save_name):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="s")
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Train Acc", marker="o")
    axes[1].plot(epochs, history["val_acc"], label="Val Acc", marker="s")
    axes[1].set_title(f"{title} — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / save_name, dpi=150)
    plt.show()
"""
    ),
    md_cell(
        """
## 3. Baseline Model: 3-Block CNN Built From Scratch

Before using any pretrained network, we train a lightweight **3-block CNN** from scratch (`Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d` × 3). This sets our scientific reference point.
"""
    ),
    code_cell(
        """
class BaselineCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 96x96 -> 48x48
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: 48x48 -> 24x24
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3: 24x24 -> 12x12
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

baseline_model = BaselineCNN().to(device)
total_params = sum(p.numel() for p in baseline_model.parameters())
print(f"BaselineCNN total parameters: {total_params:,}")
"""
    ),
    code_cell(
        """
criterion = nn.BCEWithLogitsLoss()
baseline_optimizer = optim.AdamW(baseline_model.parameters(), lr=1e-3, weight_decay=1e-4)

baseline_model, baseline_history = train_model(
    model=baseline_model,
    train_loader=train_loader,
    val_loader=val_loader,
    optimizer=baseline_optimizer,
    criterion=criterion,
    epochs=10,
    device=device,
    save_path=CHECKPOINT_DIR / "baseline_cnn_best.pth",
)

plot_history(baseline_history, "Baseline 3-Block CNN", "baseline_curves.png")
"""
    ),
    md_cell(
        """
## 4. Transfer Learning: MobileNetV2 (Two-Phase Strategy)

We load `MobileNetV2` pretrained on ImageNet and replace its classification head with `Dropout(0.2) -> Linear(1280, 1)`.
- **Phase 1 (Feature Extraction — 5 epochs):** Freeze all convolutional layers (`features`) and train only the classification head at `lr=1e-3`.
- **Phase 2 (Fine-Tuning — 8 epochs):** Unfreeze the upper convolutional blocks (`features[14:]`) and fine-tune with a low learning rate (`lr=1e-5`) so the pretrained filters adapt gently to synthetic AI artifacts without catastrophic forgetting.

*(Total epochs = 13, respecting the `<= 15` epoch constraint.)*
"""
    ),
    code_cell(
        """
def create_mobilenet_v2():
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
    model = models.mobilenet_v2(weights=weights)
    in_features = model.last_channel
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, 1),
    )
    return model

mobilenet = create_mobilenet_v2().to(device)

# Phase 1: Freeze backbone, train classifier head only
for param in mobilenet.features.parameters():
    param.requires_grad = False

trainable_p1 = sum(p.numel() for p in mobilenet.parameters() if p.requires_grad)
print(f"Phase 1 trainable parameters (head only): {trainable_p1:,}")

optimizer_p1 = optim.AdamW(mobilenet.classifier.parameters(), lr=1e-3, weight_decay=1e-4)

mobilenet, history_p1 = train_model(
    model=mobilenet,
    train_loader=train_loader,
    val_loader=val_loader,
    optimizer=optimizer_p1,
    criterion=criterion,
    epochs=5,
    device=device,
    save_path=CHECKPOINT_DIR / "mobilenet_phase1_best.pth",
)
plot_history(history_p1, "MobileNetV2 Phase 1 (Feature Extraction)", "mobilenet_p1_curves.png")
"""
    ),
    code_cell(
        """
# Phase 2: Unfreeze top convolutional blocks (blocks 14..18) for gentle fine-tuning
for idx, block in enumerate(mobilenet.features):
    if idx >= 14:
        for param in block.parameters():
            param.requires_grad = True

trainable_p2 = sum(p.numel() for p in mobilenet.parameters() if p.requires_grad)
print(f"Phase 2 trainable parameters (top blocks + head): {trainable_p2:,}")

optimizer_p2 = optim.AdamW(
    filter(lambda p: p.requires_grad, mobilenet.parameters()),
    lr=1e-5,
    weight_decay=1e-4,
)

mobilenet, history_p2 = train_model(
    model=mobilenet,
    train_loader=train_loader,
    val_loader=val_loader,
    optimizer=optimizer_p2,
    criterion=criterion,
    epochs=8,
    device=device,
    save_path=CHECKPOINT_DIR / "mobilenet_phase2_best.pth",
)

# Combine Phase 1 + Phase 2 histories for full visualization
combined_history = {
    k: history_p1[k] + history_p2[k]
    for k in history_p1
}
plot_history(combined_history, "MobileNetV2 Full (Phase 1 + Phase 2 Fine-Tuning)", "mobilenet_full_curves.png")
"""
    ),
    md_cell(
        """
## 5. Final Evaluation on Untouched Test Set (20,000 Images)

We evaluate the Baseline CNN, MobileNetV2 (Phase 1), and MobileNetV2 (Phase 2) **once** on the untouched test set to compare them fairly without tuning hyperparameters on test data.
"""
    ),
    code_cell(
        """
# Load saved best checkpoints for clean evaluation
baseline_eval = BaselineCNN().to(device)
baseline_eval.load_state_dict(torch.load(CHECKPOINT_DIR / "baseline_cnn_best.pth", map_location=device))

mobilenet_p1_eval = create_mobilenet_v2().to(device)
mobilenet_p1_eval.load_state_dict(torch.load(CHECKPOINT_DIR / "mobilenet_phase1_best.pth", map_location=device))

mobilenet_p2_eval = create_mobilenet_v2().to(device)
mobilenet_p2_eval.load_state_dict(torch.load(CHECKPOINT_DIR / "mobilenet_phase2_best.pth", map_location=device))

models_to_compare = {
    "Baseline 3-Block CNN": baseline_eval,
    "MobileNetV2 (Phase 1 - Frozen)": mobilenet_p1_eval,
    "MobileNetV2 (Phase 2 - Fine-Tuned)": mobilenet_p2_eval,
}

test_results = []
test_predictions = {}

for name, mdl in models_to_compare.items():
    metrics, y_true, y_prob = evaluate_model(mdl, test_loader, criterion, device)
    metrics["Model"] = name
    test_results.append(metrics)
    test_predictions[name] = (y_true, y_prob)

results_df = pd.DataFrame(test_results)[["Model", "accuracy", "precision", "recall", "f1", "roc_auc", "loss"]]
results_df.to_csv(RESULTS_DIR / "test_comparison.csv", index=False)
display(results_df.style.format({c: "{:.4f}" for c in results_df.columns if c != "Model"}))
"""
    ),
    code_cell(
        """
# Confusion Matrices & ROC Curves
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, (y_true, y_prob)) in zip(axes, test_predictions.items()):
    cm = confusion_matrix(y_true, (y_prob >= 0.5).astype(int))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["REAL", "FAKE"], yticklabels=["REAL", "FAKE"], ax=ax)
    ax.set_title(name, fontsize=10)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

plt.tight_layout()
plt.savefig(RESULTS_DIR / "confusion_matrices.png", dpi=150)
plt.show()

plt.figure(figsize=(7, 5))
for name, (y_true, y_prob) in test_predictions.items():
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_val = roc_auc_score(y_true, y_prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.4f})")

plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
plt.title("ROC Curves on Clean Test Set")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(RESULTS_DIR / "roc_curves.png", dpi=150)
plt.show()
"""
    ),
    md_cell(
        """
## 6. Robustness Stress-Testing (Perturbations)

Social media platforms compress, blur, and resize images. Does our AI detector rely on fragile pixel-level artifacts that vanish under compression?
We evaluate the **Fine-Tuned MobileNetV2** and **Baseline CNN** under:
1. **JPEG Compression:** Quality `90`, `70`, `50`
2. **Gaussian Blur:** Radius `0.5`, `1.0`, `1.5`
3. **Downscale & Upscale:** `32 -> 16 -> 32` and `32 -> 8 -> 32` before resizing to `96x96`
"""
    ),
    code_cell(
        """
from functools import partial

def apply_jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")

def apply_blur(img: Image.Image, radius: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=radius))

def apply_downscale_upscale(img: Image.Image, factor: int) -> Image.Image:
    w, h = img.size
    small = img.resize((max(1, w // factor), max(1, h // factor)), resample=Image.Resampling.BILINEAR)
    return small.resize((w, h), resample=Image.Resampling.BICUBIC)

class PerturbedCIFAKEDataset(Dataset):
    def __init__(self, samples, perturbation_fn=None, transform=None):
        self.samples = samples
        self.perturbation_fn = perturbation_fn
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.perturbation_fn is not None:
            img = self.perturbation_fn(img)
        if self.transform is not None:
            img = self.transform(img)
        return img, float(label)

perturbations = [
    ("Clean (Reference)", None),
    ("JPEG Q=90", partial(apply_jpeg, quality=90)),
    ("JPEG Q=70", partial(apply_jpeg, quality=70)),
    ("JPEG Q=50", partial(apply_jpeg, quality=50)),
    ("Gaussian Blur r=0.5", partial(apply_blur, radius=0.5)),
    ("Gaussian Blur r=1.0", partial(apply_blur, radius=1.0)),
    ("Gaussian Blur r=1.5", partial(apply_blur, radius=1.5)),
    ("Resize 2x down/up", partial(apply_downscale_upscale, factor=2)),
    ("Resize 4x down/up", partial(apply_downscale_upscale, factor=4)),
]

robust_rows = []
for p_name, p_fn in tqdm(perturbations, desc="Robustness Eval"):
    p_ds = PerturbedCIFAKEDataset(test_samples, perturbation_fn=p_fn, transform=eval_transform)
    p_loader = DataLoader(p_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    m_base, _, _ = evaluate_model(baseline_eval, p_loader, criterion, device)
    m_mob, _, _  = evaluate_model(mobilenet_p2_eval, p_loader, criterion, device)

    robust_rows.append({
        "Perturbation": p_name,
        "Baseline_Acc": m_base["accuracy"],
        "Baseline_AUC": m_base["roc_auc"],
        "MobileNetV2_Acc": m_mob["accuracy"],
        "MobileNetV2_AUC": m_mob["roc_auc"],
    })

robust_df = pd.DataFrame(robust_rows)
clean_mob_acc = robust_df.loc[0, "MobileNetV2_Acc"]
robust_df["MobileNetV2_Drop"] = robust_df["MobileNetV2_Acc"] - clean_mob_acc
robust_df.to_csv(RESULTS_DIR / "robustness_table.csv", index=False)
display(robust_df.style.format({c: "{:.4f}" for c in robust_df.columns if c != "Perturbation"}))
"""
    ),
    code_cell(
        """
# Plot Robustness Curves by Perturbation Family
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

jpeg_sub = robust_df[robust_df["Perturbation"].str.contains("Clean|JPEG")]
axes[0].plot(jpeg_sub["Perturbation"], jpeg_sub["Baseline_Acc"], marker="o", label="Baseline CNN")
axes[0].plot(jpeg_sub["Perturbation"], jpeg_sub["MobileNetV2_Acc"], marker="s", label="MobileNetV2 FT")
axes[0].set_title("JPEG Compression Robustness")
axes[0].tick_params(axis="x", rotation=20)
axes[0].grid(alpha=0.3)
axes[0].legend()

blur_sub = robust_df[robust_df["Perturbation"].str.contains("Clean|Blur")]
axes[1].plot(blur_sub["Perturbation"], blur_sub["Baseline_Acc"], marker="o", label="Baseline CNN")
axes[1].plot(blur_sub["Perturbation"], blur_sub["MobileNetV2_Acc"], marker="s", label="MobileNetV2 FT")
axes[1].set_title("Gaussian Blur Robustness")
axes[1].tick_params(axis="x", rotation=20)
axes[1].grid(alpha=0.3)

res_sub = robust_df[robust_df["Perturbation"].str.contains("Clean|Resize")]
axes[2].plot(res_sub["Perturbation"], res_sub["Baseline_Acc"], marker="o", label="Baseline CNN")
axes[2].plot(res_sub["Perturbation"], res_sub["MobileNetV2_Acc"], marker="s", label="MobileNetV2 FT")
axes[2].set_title("Downscale/Upscale Robustness")
axes[2].tick_params(axis="x", rotation=20)
axes[2].grid(alpha=0.3)

axes[0].set_ylabel("Test Accuracy")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "robustness_curves.png", dpi=150)
plt.show()
"""
    ),
    md_cell(
        """
## 7. Extension: Probability Calibration (Reliability Diagram)

Are the model's predicted probabilities well-calibrated (e.g., when it predicts 80% confidence, is it right 80% of the time)? We measure this with a **Reliability Diagram** and the **Brier Score** (lower is better).
"""
    ),
    code_cell(
        """
plt.figure(figsize=(6, 6))
plt.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")

for name in ["Baseline 3-Block CNN", "MobileNetV2 (Phase 2 - Fine-Tuned)"]:
    y_true, y_prob = test_predictions[name]
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")
    brier = brier_score_loss(y_true, y_prob)
    plt.plot(prob_pred, prob_true, marker="o", label=f"{name} (Brier={brier:.4f})")

plt.title("Probability Calibration (Reliability Diagram)")
plt.xlabel("Mean Predicted Probability (FAKE)")
plt.ylabel("Fraction of Positives (Actual FAKE)")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(RESULTS_DIR / "calibration_curve.png", dpi=150)
plt.show()
"""
    ),
    md_cell(
        """
## 8. Error Analysis & Grad-CAM Explainability (20 Misclassified Images)

To understand **what visual cues** the Fine-Tuned MobileNetV2 relies on—and why it fails—we implement **Grad-CAM** in pure PyTorch on the final convolutional layer (`features[-1]`) and inspect **10 False Positives** (Real images flagged as AI) and **10 False Negatives** (AI images missed as Real).
"""
    ),
    code_cell(
        """
class PyTorchGradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        self.fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self.bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor, target_class: int):
        self.model.eval()
        self.model.zero_grad()

        logit = self.model(input_tensor).squeeze()
        # Positive logit pushes toward class 1 (FAKE); negative logit pushes toward class 0 (REAL)
        score = logit if target_class == 1 else -logit
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(
            cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False
        )
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, torch.sigmoid(logit).item()

    def remove(self):
        self.fwd_hook.remove()
        self.bwd_hook.remove()

# Ensure top conv layer has gradients enabled
for param in mobilenet_p2_eval.features[-1].parameters():
    param.requires_grad = True

y_true_mob, y_prob_mob = test_predictions["MobileNetV2 (Phase 2 - Fine-Tuned)"]
y_pred_mob = (y_prob_mob >= 0.5).astype(int)

fp_indices = np.where((y_true_mob == 0) & (y_pred_mob == 1))[0]
fn_indices = np.where((y_true_mob == 1) & (y_pred_mob == 0))[0]

# Sort by highest confidence errors
fp_sorted = fp_indices[np.argsort(-y_prob_mob[fp_indices])][:10]
fn_sorted = fn_indices[np.argsort(y_prob_mob[fn_indices])][:10]
selected_errors = list(fp_sorted) + list(fn_sorted)

print(f"Total False Positives: {len(fp_indices)} | Total False Negatives: {len(fn_indices)}")
print(f"Visualizing top {len(selected_errors)} misclassified test images with Grad-CAM...")

def unnormalize_image(tensor_img):
    mean = np.array(IMAGENET_MEAN).reshape(3, 1, 1)
    std  = np.array(IMAGENET_STD).reshape(3, 1, 1)
    img = tensor_img.cpu().numpy() * std + mean
    return np.clip(img.transpose(1, 2, 0), 0, 1)

grad_cam = PyTorchGradCAM(mobilenet_p2_eval, mobilenet_p2_eval.features[-1])

fig, axes = plt.subplots(4, 10, figsize=(20, 8))
for col, idx in enumerate(selected_errors):
    row_offset = 0 if col < 10 else 2
    col_pos = col % 10

    img_tensor, true_lbl = test_dataset[idx]
    pred_lbl = int(y_pred_mob[idx])
    cam_map, prob_fake = grad_cam.generate(img_tensor.unsqueeze(0).to(device), target_class=pred_lbl)
    orig_np = unnormalize_image(img_tensor)

    axes[row_offset, col_pos].imshow(orig_np)
    axes[row_offset, col_pos].set_title(
        f"T:{IDX_TO_CLASS[int(true_lbl)]} P:{IDX_TO_CLASS[pred_lbl]}\\np(FAKE)={prob_fake:.2f}",
        fontsize=8,
    )
    axes[row_offset, col_pos].axis("off")

    axes[row_offset + 1, col_pos].imshow(orig_np)
    axes[row_offset + 1, col_pos].imshow(cam_map, cmap="jet", alpha=0.45)
    axes[row_offset + 1, col_pos].set_title("Grad-CAM", fontsize=8)
    axes[row_offset + 1, col_pos].axis("off")

grad_cam.remove()
plt.suptitle("Top 10 False Positives (Top 2 Rows) & Top 10 False Negatives (Bottom 2 Rows)", fontsize=13)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "error_analysis_gradcam.png", dpi=150)
plt.show()
"""
    ),
    md_cell(
        """
## 9. Critical Analysis, Limitations & Ethical Discussion

*(Update this section with your observed metrics after running the notebook, ready for your 10-minute presentation!)*

### 1. Model Comparison & Value of Transfer Learning
- **Baseline 3-Block CNN vs. MobileNetV2:** Quantify the jump in Accuracy and ROC-AUC achieved by ImageNet feature reuse and phase-2 fine-tuning.
- **Optimization & Calibration:** Discuss whether fine-tuning improved probability calibration (Brier score) alongside classification accuracy.

### 2. Why Did Robustness Drop Under Perturbations?
- **JPEG Compression & Gaussian Blur:** Diffusion models leave subtle high-frequency spectral/noise artifacts. When JPEG quantization (`Q=70, Q=50`) or Gaussian blur removes high-frequency details, detectors often lose accuracy—proving that the classifier partially relies on compression/generation fingerprints rather than pure semantic geometry.
- **Downscaling/Upscaling:** Resizing destroys fine texture patterns. Note also that our initial upscaling from `32x32` to `96x96` only interpolates existing pixels without creating true high-resolution signal.

### 3. Error Analysis Observations (Grad-CAM)
- Examine the 20 Grad-CAM overlays saved in `error_analysis_gradcam.png`:
  - Did the model focus on the main object (e.g., faces, textures, edges) or on uniform backgrounds / sky?
  - Are False Positives often blurry or heavily textured natural CIFAR-10 images?

### 4. Dataset Limitations & Generalization Risk
- **Low Resolution (`32x32`):** Real-world AI images (Midjourney v6, FLUX, SDXL) are typically `1024x1024+`. A detector trained on `32x32` thumbnails cannot directly generalize to modern high-resolution media without retraining.
- **Single Generator Bias:** CIFAKE synthetic images come from a specific Stable Diffusion v1.4 pipeline. Without testing on external generators (e.g., DALL-E 3, Midjourney), we must **not** claim universal AI detection capability.

### 5. Ethical & Societal Risks
- **False Accusations:** A False Positive (flagging a real photograph or human artwork as "AI-generated") can unfairly penalize students, journalists, or artists.
- **Adversarial Evasion:** Knowing that simple JPEG re-saving or light blurring degrades detector confidence shows how easily automated detection tools can be bypassed in practice.
- **Responsible Use:** AI detectors should serve as probabilistic decision-support signals alongside provenance standards (e.g., C2PA / cryptographic watermarking), never as standalone proof.
"""
    ),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0",
        },
        "accelerator": "GPU",
    },
    "cells": cells,
}

out_path = Path(r"C:\Users\yassi\.gemini\antigravity\scratch\cifake_project\cifake_detection_pytorch.ipynb")
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2, ensure_ascii=False)

print(f"Successfully generated and validated: {out_path} ({len(cells)} cells)")
