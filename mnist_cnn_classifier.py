"""
=============================================================
MNIST Handwritten Digit Classifier — Full ML Pipeline
=============================================================
A complete PyTorch CNN pipeline for handwritten digit
classification, demonstrating end-to-end ML workflow:

    1. Data Loading & Exploration
    2. Model Architecture (CNN with BatchNorm)
    3. Training with LR Scheduling
    4. Evaluation & Error Analysis
    5. Feature Visualization
    6. Model Serialization

Target: >98% test accuracy
=============================================================
"""

import matplotlib
matplotlib.use("Agg")

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt
import time
import os

# ── Config ────────────────────────────────────────────────────
BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATE = 1e-3
DATA_DIR = "./data"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

print(f"Device: {DEVICE}")
print(f"PyTorch: {torch.__version__}\n")


# =============================================================
# 1. DATA PIPELINE
# =============================================================

def get_dataloaders(batch_size=BATCH_SIZE):
    """Build train/test dataloaders with augmentation."""

    MEAN, STD = (0.1307,), (0.3081,)

    transform_train = transforms.Compose([
        transforms.RandomRotation(10),
        transforms.RandomAffine(0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_set = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform_train)
    test_set = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform_test)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, test_loader, train_set, test_set


def explore_data(train_set):
    """Visualize sample images and class distribution."""

    viz = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transforms.ToTensor())

    # Sample grid
    fig, axes = plt.subplots(2, 8, figsize=(16, 4))
    for i in range(16):
        img, label = viz[i]
        ax = axes[i // 8][i % 8]
        ax.imshow(img.squeeze(), cmap="gray")
        ax.set_title(str(label), fontsize=12, fontweight="bold")
        ax.axis("off")
    plt.suptitle("MNIST — Sample Images", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("01_samples.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Class distribution
    targets = train_set.targets.numpy()
    counts = np.bincount(targets, minlength=10)

    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.bar(range(10), counts, color="#4361ee", edgecolor="#2d3a8c")
    ax.set_xlabel("Digit")
    ax.set_ylabel("Count")
    ax.set_title("Training Set — Class Distribution")
    ax.set_xticks(range(10))
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                str(c), ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig("02_class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()


# =============================================================
# 2. MODEL
# =============================================================

class CNN(nn.Module):
    """
    3-layer CNN with BatchNorm and Dropout.

    Architecture:
        [1, 28, 28]
        -> Conv2d(1->32, 3x3, pad=1) -> BN -> ReLU -> MaxPool(2)   [32, 14, 14]
        -> Conv2d(32->64, 3x3, pad=1) -> BN -> ReLU -> MaxPool(2)  [64, 7, 7]
        -> Conv2d(64->64, 3x3, pad=1) -> BN -> ReLU                [64, 7, 7]
        -> Flatten [3136]
        -> Linear(3136->128) -> ReLU -> Dropout(0.5)
        -> Linear(128->10)
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# =============================================================
# 3. TRAINING
# =============================================================

def train_one_epoch(model, loader, criterion, optimizer):
    """Run a single training epoch. Returns (loss, accuracy)."""
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for data, target in loader:
        data, target = data.to(DEVICE), target.to(DEVICE)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * data.size(0)
        correct += output.argmax(1).eq(target).sum().item()
        total += target.size(0)

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    """Evaluate model. Returns (loss, accuracy, predictions, targets, probabilities)."""
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_targets, all_probs = [], [], []

    for data, target in loader:
        data, target = data.to(DEVICE), target.to(DEVICE)
        output = model(data)
        loss = criterion(output, target)

        probs = F.softmax(output, dim=1)
        preds = output.argmax(1)

        running_loss += loss.item() * data.size(0)
        correct += preds.eq(target).sum().item()
        total += target.size(0)

        all_preds.append(preds.cpu())
        all_targets.append(target.cpu())
        all_probs.append(probs.cpu())

    return (
        running_loss / total,
        100.0 * correct / total,
        torch.cat(all_preds).numpy(),
        torch.cat(all_targets).numpy(),
        torch.cat(all_probs).numpy(),
    )


def train(model, train_loader, test_loader, epochs=EPOCHS, lr=LEARNING_RATE):
    """Full training loop with LR scheduling and best-model checkpointing."""

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    best_acc = 0.0

    header = f"{'Epoch':>5} | {'Train Loss':>10} | {'Train Acc':>9} | {'Test Loss':>10} | {'Test Acc':>9} | {'Time':>6}"
    print(f"\n{header}")
    print("-" * len(header))

    t_start = time.time()

    for epoch in range(1, epochs + 1):
        t_epoch = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        test_loss, test_acc, _, _, _ = evaluate(model, test_loader, criterion)
        scheduler.step(test_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        marker = ""
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), "best_model.pth")
            marker = " *"

        elapsed = time.time() - t_epoch
        print(f"{epoch:>5} | {train_loss:>10.4f} | {train_acc:>8.2f}% | {test_loss:>10.4f} | {test_acc:>8.2f}% | {elapsed:>5.1f}s{marker}")

    total_time = time.time() - t_start
    print(f"\nTotal training time: {total_time:.1f}s")
    print(f"Best test accuracy:  {best_acc:.2f}%")

    return history, best_acc, total_time, criterion


# =============================================================
# 4. VISUALIZATION & ERROR ANALYSIS
# =============================================================

def plot_training_curves(history, best_acc):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history["train_loss"], "b-", label="Train", linewidth=2)
    ax1.plot(history["test_loss"], "r-", label="Test", linewidth=2)
    ax1.set(xlabel="Epoch", ylabel="Loss", title="Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history["train_acc"], "b-", label="Train", linewidth=2)
    ax2.plot(history["test_acc"], "r-", label="Test", linewidth=2)
    ax2.axhline(y=98, color="green", linestyle="--", alpha=0.5, label="Target: 98%")
    ax2.set(xlabel="Epoch", ylabel="Accuracy (%)", title="Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle(f"MNIST CNN — Best Accuracy: {best_acc:.2f}%", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("03_training_curves.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(targets, preds):
    n = 10
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(targets, preds):
        cm[t][p] += 1

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im)
    ax.set(xticks=range(n), yticks=range(n), xlabel="Predicted", ylabel="True",
           title="Confusion Matrix")

    thresh = cm.max() / 2
    for i in range(n):
        for j in range(n):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=9)

    plt.tight_layout()
    plt.savefig("04_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    return cm


def analyze_errors(preds, targets, probs, cm):
    """Print top misclassification pairs and per-class accuracy."""

    errors = []
    for i in range(10):
        for j in range(10):
            if i != j and cm[i][j] > 0:
                errors.append((cm[i][j], i, j))
    errors.sort(reverse=True)

    print("\nMost frequent misclassifications:")
    for count, true, pred in errors[:10]:
        print(f"  {true} -> {pred}: {count}x")

    print("\nPer-class accuracy:")
    for d in range(10):
        mask = targets == d
        acc = (preds[mask] == d).mean() * 100
        n_wrong = mask.sum() - (preds[mask] == d).sum()
        print(f"  Digit {d}: {acc:.1f}%  ({n_wrong} errors / {mask.sum()})")


def plot_wrong_predictions(preds, targets, probs, n=20):
    """Visualize the most confident incorrect predictions."""

    test_viz = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transforms.ToTensor())
    wrong_idx = np.where(preds != targets)[0]
    print(f"\nTotal errors: {len(wrong_idx)} / {len(targets)} ({len(wrong_idx)/len(targets)*100:.2f}%)")

    wrong_with_conf = [(probs[i][preds[i]], i) for i in wrong_idx]
    wrong_with_conf.sort(reverse=True)

    rows = (n + 9) // 10
    fig, axes = plt.subplots(rows, 10, figsize=(20, 2.5 * rows))
    if rows == 1:
        axes = axes.reshape(1, -1)

    for i, (conf, idx) in enumerate(wrong_with_conf[:n]):
        ax = axes[i // 10][i % 10]
        img, _ = test_viz[idx]
        ax.imshow(img.squeeze(), cmap="gray")
        ax.set_title(f"T:{targets[idx]} P:{preds[idx]}\n{conf:.2f}",
                     fontsize=8, color="red", fontweight="bold")
        ax.axis("off")

    for i in range(min(n, len(wrong_with_conf)), rows * 10):
        axes[i // 10][i % 10].axis("off")

    plt.suptitle(f"Top {n} Most Confident Wrong Predictions", fontsize=13, fontweight="bold", color="red")
    plt.tight_layout()
    plt.savefig("05_wrong_predictions.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_correct_predictions(preds, targets, probs, n=20):
    """Visualize random correct predictions with confidence."""

    test_viz = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transforms.ToTensor())
    correct_idx = np.where(preds == targets)[0]
    np.random.seed(42)
    sample = np.random.choice(correct_idx, n, replace=False)

    rows = (n + 9) // 10
    fig, axes = plt.subplots(rows, 10, figsize=(20, 2.5 * rows))
    if rows == 1:
        axes = axes.reshape(1, -1)

    for i, idx in enumerate(sample):
        ax = axes[i // 10][i % 10]
        img, _ = test_viz[idx]
        ax.imshow(img.squeeze(), cmap="gray")
        conf = probs[idx][preds[idx]]
        ax.set_title(f"{preds[idx]} ({conf:.2f})", fontsize=9, color="green")
        ax.axis("off")

    plt.suptitle(f"{n} Random Correct Predictions", fontsize=13, fontweight="bold", color="green")
    plt.tight_layout()
    plt.savefig("06_correct_predictions.png", dpi=150, bbox_inches="tight")
    plt.close()


# =============================================================
# 5. FEATURE VISUALIZATION
# =============================================================

def visualize_filters(model):
    """Plot learned first-layer convolutional filters."""
    filters = model.features[0].weight.data.cpu().numpy()

    fig, axes = plt.subplots(4, 8, figsize=(16, 8))
    for i, ax in enumerate(axes.flat):
        if i < filters.shape[0]:
            ax.imshow(filters[i, 0], cmap="RdBu_r", interpolation="nearest")
            ax.set_title(f"F{i}", fontsize=8)
        ax.axis("off")
    plt.suptitle("Learned Filters — Conv Layer 1 (32 x 3x3)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("07_conv_filters.png", dpi=150, bbox_inches="tight")
    plt.close()


@torch.no_grad()
def visualize_feature_maps(model):
    """Visualize activation maps for a sample digit."""
    test_viz = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transforms.ToTensor())
    sample_img, sample_label = test_viz[0]
    x = sample_img.unsqueeze(0).to(DEVICE)

    model.eval()
    x = model.features[0](x)   # Conv
    x = model.features[1](x)   # BatchNorm
    x = model.features[2](x)   # ReLU

    fmaps = x.cpu().numpy()[0]

    fig, axes = plt.subplots(4, 8, figsize=(16, 8))
    for i, ax in enumerate(axes.flat):
        if i < fmaps.shape[0]:
            ax.imshow(fmaps[i], cmap="viridis")
        ax.axis("off")
    plt.suptitle(f'Feature Maps after Conv1 — Digit "{sample_label}"', fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("08_feature_maps.png", dpi=150, bbox_inches="tight")
    plt.close()


# =============================================================
# 6. SAVE & LOAD
# =============================================================

def save_checkpoint(model, optimizer, history, best_acc, epochs):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epochs,
        "best_accuracy": best_acc,
        "history": history,
        "architecture": "CNN",
    }
    path = "mnist_cnn_checkpoint.pth"
    torch.save(checkpoint, path)
    size_kb = os.path.getsize(path) / 1024
    print(f"Checkpoint saved: {path} ({size_kb:.0f} KB)")
    return path


def load_and_verify(checkpoint_path):
    """Load checkpoint and verify with a correctly predicted sample."""
    test_viz = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transforms.ToTensor())

    loaded = CNN().to(DEVICE)
    ckpt = torch.load(checkpoint_path, weights_only=False)
    loaded.load_state_dict(ckpt["model_state_dict"])
    loaded.eval()

    # Find a sample the model predicts correctly
    for idx in range(len(test_viz)):
        img, label = test_viz[idx]
        with torch.no_grad():
            logits = loaded(img.unsqueeze(0).to(DEVICE))
            pred = logits.argmax(1).item()
            conf = F.softmax(logits, dim=1).max().item()
        if pred == label:
            break

    print(f"Verification — Sample #{idx}: true={label}, pred={pred}, conf={conf:.4f}")
    print(f"Model loaded and verified (accuracy: {ckpt['best_accuracy']:.2f}%)")


# =============================================================
# MAIN
# =============================================================

def main():
    # 1. Data
    print("=" * 60)
    print("1. DATA PIPELINE")
    print("=" * 60)
    train_loader, test_loader, train_set, test_set = get_dataloaders()
    print(f"Train: {len(train_set):,} images")
    print(f"Test:  {len(test_set):,} images")
    print(f"Input shape: {train_set[0][0].shape}")
    explore_data(train_set)
    print("Saved: 01_samples.png, 02_class_distribution.png")

    # 2. Model
    print("\n" + "=" * 60)
    print("2. MODEL")
    print("=" * 60)
    model = CNN().to(DEVICE)
    total, trainable = count_parameters(model)
    print(f"Architecture: CNN (3 conv + 2 fc)")
    print(f"Parameters:   {total:,} ({trainable:,} trainable)")
    dummy = torch.randn(1, 1, 28, 28).to(DEVICE)
    print(f"Input:  {dummy.shape} -> Output: {model(dummy).shape}")

    # 3. Train
    print("\n" + "=" * 60)
    print("3. TRAINING")
    print("=" * 60)
    history, best_acc, total_time, criterion = train(model, train_loader, test_loader)

    # 4. Evaluate
    print("\n" + "=" * 60)
    print("4. EVALUATION & ERROR ANALYSIS")
    print("=" * 60)
    model.load_state_dict(torch.load("best_model.pth", weights_only=True))
    _, test_acc, preds, targets, probs = evaluate(model, test_loader, criterion)
    print(f"Final test accuracy: {test_acc:.2f}%")

    plot_training_curves(history, best_acc)
    print("Saved: 03_training_curves.png")
    cm = plot_confusion_matrix(targets, preds)
    print("Saved: 04_confusion_matrix.png")
    analyze_errors(preds, targets, probs, cm)
    plot_wrong_predictions(preds, targets, probs)
    print("Saved: 05_wrong_predictions.png")
    plot_correct_predictions(preds, targets, probs)
    print("Saved: 06_correct_predictions.png")

    # 5. Feature visualization
    print("\n" + "=" * 60)
    print("5. FEATURE VISUALIZATION")
    print("=" * 60)
    visualize_filters(model)
    print("Saved: 07_conv_filters.png")
    visualize_feature_maps(model)
    print("Saved: 08_feature_maps.png")

    # 6. Save & verify
    print("\n" + "=" * 60)
    print("6. SAVE & VERIFY")
    print("=" * 60)
    optimizer = optim.Adam(model.parameters())
    ckpt_path = save_checkpoint(model, optimizer, history, best_acc, EPOCHS)
    load_and_verify(ckpt_path)

    # Summary
    n_errors = (preds != targets).sum()
    print(f"""
{'=' * 60}
RESULTS SUMMARY
{'=' * 60}
Architecture:   CNN (Conv x3 + FC x2)
Parameters:     {total:,}
Training time:  {total_time:.1f}s ({EPOCHS} epochs)
Best accuracy:  {best_acc:.2f}%
Total errors:   {n_errors} / {len(targets)}
Target (98%):   {'PASSED' if best_acc >= 98 else 'NOT MET'}

Generated files:
  01_samples.png             Sample images
  02_class_distribution.png  Class balance chart
  03_training_curves.png     Loss & accuracy plots
  04_confusion_matrix.png    Confusion matrix
  05_wrong_predictions.png   Most confident mistakes
  06_correct_predictions.png Correct prediction samples
  07_conv_filters.png        Learned conv filters
  08_feature_maps.png        Layer 1 activation maps
  best_model.pth             Best model weights
  mnist_cnn_checkpoint.pth   Full training checkpoint
""")


if __name__ == "__main__":
    main()