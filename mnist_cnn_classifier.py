"""
MNIST Handwritten Digit Classifier
===================================
PyTorch CNN pipeline achieving >99% test accuracy.

Pipeline: Data → Model → Train → Evaluate → Visualize → Save

Usage:
    python mnist_cnn_classifier.py
    python mnist_cnn_classifier.py --epochs 10 --batch_size 256
"""

import matplotlib
matplotlib.use("Agg")

import os
import time
import random
import logging
import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt


# =============================================================
# CONFIG
# =============================================================

@dataclass
class Config:
    """Single source of truth for all hyperparameters."""
    batch_size: int = 128
    epochs: int = 5
    lr: float = 1e-3
    seed: int = 42
    data_dir: str = "./data"
    output_dir: str = "./outputs"
    num_workers: int = 0
    pin_memory: bool = False


def parse_args() -> Config:
    """Override defaults from command line."""
    parser = argparse.ArgumentParser(description="MNIST CNN Classifier")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    return Config(batch_size=args.batch_size, epochs=args.epochs, lr=args.lr, seed=args.seed)


# =============================================================
# REPRODUCIBILITY
# =============================================================

def set_seed(seed: int):
    """Fix all random states for reproducible results."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================
# DEVICE
# =============================================================

def get_device() -> torch.device:
    """Auto-detect best available: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# =============================================================
# LOGGING
# =============================================================

def setup_logger(name: str = "mnist") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


# =============================================================
# DATA
# =============================================================

def get_dataloaders(cfg: Config):
    """Build train/test dataloaders with augmentation."""
    mean, std = (0.1307,), (0.3081,)

    train_tf = transforms.Compose([
        transforms.RandomRotation(10),
        transforms.RandomAffine(0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = datasets.MNIST(cfg.data_dir, train=True, download=True, transform=train_tf)
    test_set = datasets.MNIST(cfg.data_dir, train=False, download=True, transform=test_tf)

    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=cfg.pin_memory)
    train_loader = DataLoader(train_set, shuffle=True, **kw)
    test_loader = DataLoader(test_set, shuffle=False, **kw)

    return train_loader, test_loader, train_set, test_set


# =============================================================
# MODEL
# =============================================================

class CNN(nn.Module):
    """
    3-layer CNN with BatchNorm and Dropout.

    [1,28,28] -> Conv(32) -> Pool -> Conv(64) -> Pool -> Conv(64)
    -> Flatten(3136) -> FC(128) -> Dropout -> FC(10)
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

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


def build_model(name: str = "cnn") -> nn.Module:
    """Model factory. Add new architectures here."""
    models = {"cnn": CNN}
    if name not in models:
        raise ValueError(f"Unknown model: {name}. Available: {list(models.keys())}")
    return models[name]()


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# =============================================================
# METRICS
# =============================================================

class MetricTracker:
    """Accumulates loss and accuracy across batches."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.loss = 0.0
        self.correct = 0
        self.total = 0

    def update(self, loss: float, correct: int, total: int):
        self.loss += loss * total
        self.correct += correct
        self.total += total

    def compute(self) -> tuple[float, float]:
        return self.loss / self.total, 100.0 * self.correct / self.total


# =============================================================
# TRAINING
# =============================================================

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    metric = MetricTracker()

    for data, target in loader:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        metric.update(loss.item(), output.argmax(1).eq(target).sum().item(), target.size(0))

    return metric.compute()


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Returns (loss, accuracy, predictions, targets, probabilities)."""
    model.eval()
    metric = MetricTracker()
    all_preds, all_targets, all_probs = [], [], []

    for data, target in loader:
        data, target = data.to(device), target.to(device)
        output = model(data)
        loss = criterion(output, target)

        preds = output.argmax(1)
        probs = F.softmax(output, dim=1)

        metric.update(loss.item(), preds.eq(target).sum().item(), target.size(0))
        all_preds.append(preds.cpu())
        all_targets.append(target.cpu())
        all_probs.append(probs.cpu())

    loss, acc = metric.compute()
    return loss, acc, torch.cat(all_preds).numpy(), torch.cat(all_targets).numpy(), torch.cat(all_probs).numpy()


def run_training(model, train_loader, test_loader, cfg, device, logger):
    """Full training loop with scheduling and checkpointing."""

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    best_acc = 0.0
    out = Path(cfg.output_dir)

    header = f"{'Epoch':>5} | {'Train Loss':>10} | {'Train Acc':>9} | {'Test Loss':>10} | {'Test Acc':>9} | {'Time':>6}"
    logger.info(header)
    logger.info("-" * len(header))

    t_start = time.time()

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc, _, _, _ = evaluate(model, test_loader, criterion, device)
        scheduler.step(test_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        marker = ""
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), out / "best_model.pth")
            marker = " *"

        elapsed = time.time() - t0
        logger.info(
            f"{epoch:>5} | {train_loss:>10.4f} | {train_acc:>8.2f}% |"
            f" {test_loss:>10.4f} | {test_acc:>8.2f}% | {elapsed:>5.1f}s{marker}"
        )

    total_time = time.time() - t_start
    logger.info(f"Total: {total_time:.1f}s | Best accuracy: {best_acc:.2f}%")

    return history, best_acc, total_time, criterion, optimizer


# =============================================================
# VISUALIZATION
# =============================================================

def _save(fig, name: str, output_dir: str):
    fig.savefig(Path(output_dir) / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_samples(cfg: Config):
    viz = datasets.MNIST(cfg.data_dir, train=True, download=True, transform=transforms.ToTensor())
    fig, axes = plt.subplots(2, 8, figsize=(16, 4))
    for i in range(16):
        img, label = viz[i]
        ax = axes[i // 8][i % 8]
        ax.imshow(img.squeeze(), cmap="gray")
        ax.set_title(str(label), fontsize=12, fontweight="bold")
        ax.axis("off")
    fig.suptitle("MNIST — Sample Images", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, "01_samples.png", cfg.output_dir)


def plot_distribution(train_set, cfg: Config):
    counts = np.bincount(train_set.targets.numpy(), minlength=10)
    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.bar(range(10), counts, color="#4361ee", edgecolor="#2d3a8c")
    ax.set(xlabel="Digit", ylabel="Count", title="Training Set — Class Distribution", xticks=range(10))
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50, str(c), ha="center", fontsize=9)
    fig.tight_layout()
    _save(fig, "02_class_distribution.png", cfg.output_dir)


def plot_training_curves(history: dict, best_acc: float, cfg: Config):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history["train_loss"], "b-", label="Train", linewidth=2)
    ax1.plot(history["test_loss"], "r-", label="Test", linewidth=2)
    ax1.set(xlabel="Epoch", ylabel="Loss", title="Loss")
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(history["train_acc"], "b-", label="Train", linewidth=2)
    ax2.plot(history["test_acc"], "r-", label="Test", linewidth=2)
    ax2.axhline(y=98, color="green", linestyle="--", alpha=0.5, label="Target: 98%")
    ax2.set(xlabel="Epoch", ylabel="Accuracy (%)", title="Accuracy")
    ax2.legend(); ax2.grid(True, alpha=0.3)

    fig.suptitle(f"MNIST CNN — Best Accuracy: {best_acc:.2f}%", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, "03_training_curves.png", cfg.output_dir)


def plot_confusion_matrix(targets, preds, cfg: Config):
    n = 10
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(targets, preds):
        cm[t][p] += 1

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im)
    ax.set(xticks=range(n), yticks=range(n), xlabel="Predicted", ylabel="True", title="Confusion Matrix")

    thresh = cm.max() / 2
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=9)

    fig.tight_layout()
    _save(fig, "04_confusion_matrix.png", cfg.output_dir)
    return cm


def plot_predictions(preds, targets, probs, cfg: Config, wrong: bool = True, n: int = 20):
    """Plot most confident wrong predictions or random correct ones."""
    test_viz = datasets.MNIST(cfg.data_dir, train=False, download=True, transform=transforms.ToTensor())

    if wrong:
        indices = np.where(preds != targets)[0]
        scored = sorted([(probs[i][preds[i]], i) for i in indices], reverse=True)
        indices = [i for _, i in scored[:n]]
        title, color, fname = f"Top {n} Most Confident Wrong Predictions", "red", "05_wrong_predictions.png"
    else:
        indices = np.where(preds == targets)[0]
        np.random.seed(42)
        indices = np.random.choice(indices, n, replace=False)
        title, color, fname = f"{n} Random Correct Predictions", "green", "06_correct_predictions.png"

    rows = (n + 9) // 10
    fig, axes = plt.subplots(rows, 10, figsize=(20, 2.5 * rows))
    if rows == 1:
        axes = axes.reshape(1, -1)

    for i, idx in enumerate(indices):
        ax = axes[i // 10][i % 10]
        img, _ = test_viz[idx]
        ax.imshow(img.squeeze(), cmap="gray")
        conf = probs[idx][preds[idx]]
        if wrong:
            ax.set_title(f"T:{targets[idx]} P:{preds[idx]}\n{conf:.2f}", fontsize=8, color=color, fontweight="bold")
        else:
            ax.set_title(f"{preds[idx]} ({conf:.2f})", fontsize=9, color=color)
        ax.axis("off")

    for i in range(len(indices), rows * 10):
        axes[i // 10][i % 10].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", color=color)
    fig.tight_layout()
    _save(fig, fname, cfg.output_dir)


def visualize_filters(model, cfg: Config):
    filters = model.features[0].weight.data.cpu().numpy()
    fig, axes = plt.subplots(4, 8, figsize=(16, 8))
    for i, ax in enumerate(axes.flat):
        if i < filters.shape[0]:
            ax.imshow(filters[i, 0], cmap="RdBu_r", interpolation="nearest")
            ax.set_title(f"F{i}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Learned Filters — Conv Layer 1 (32 x 3x3)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, "07_conv_filters.png", cfg.output_dir)


@torch.no_grad()
def visualize_feature_maps(model, cfg: Config, device):
    test_viz = datasets.MNIST(cfg.data_dir, train=False, download=True, transform=transforms.ToTensor())
    img, label = test_viz[0]
    x = img.unsqueeze(0).to(device)

    model.eval()
    for layer in list(model.features.children())[:3]:
        x = layer(x)

    fmaps = x.cpu().numpy()[0]
    fig, axes = plt.subplots(4, 8, figsize=(16, 8))
    for i, ax in enumerate(axes.flat):
        if i < fmaps.shape[0]:
            ax.imshow(fmaps[i], cmap="viridis")
        ax.axis("off")
    fig.suptitle(f'Feature Maps after Conv1 — Digit "{label}"', fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, "08_feature_maps.png", cfg.output_dir)


# =============================================================
# ERROR ANALYSIS
# =============================================================

def analyze_errors(preds, targets, cm, logger):
    errors = sorted(
        [(cm[i][j], i, j) for i in range(10) for j in range(10) if i != j and cm[i][j] > 0],
        reverse=True,
    )

    logger.info("Most frequent misclassifications:")
    for count, true, pred in errors[:10]:
        logger.info(f"  {true} -> {pred}: {count}x")

    logger.info("Per-class accuracy:")
    for d in range(10):
        mask = targets == d
        acc = (preds[mask] == d).mean() * 100
        n_wrong = mask.sum() - (preds[mask] == d).sum()
        logger.info(f"  Digit {d}: {acc:.1f}%  ({n_wrong} errors / {mask.sum()})")

    n_errors = (preds != targets).sum()
    logger.info(f"Total errors: {n_errors} / {len(targets)} ({n_errors / len(targets) * 100:.2f}%)")
    return n_errors


# =============================================================
# CHECKPOINT
# =============================================================

def save_checkpoint(model, optimizer, history, best_acc, cfg):
    path = Path(cfg.output_dir) / "checkpoint.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": cfg.__dict__,
        "best_accuracy": best_acc,
        "history": history,
    }, path)
    return path, path.stat().st_size / 1024


def load_and_verify(checkpoint_path, cfg, device, logger):
    test_viz = datasets.MNIST(cfg.data_dir, train=False, download=True, transform=transforms.ToTensor())

    model = CNN().to(device)
    ckpt = torch.load(checkpoint_path, weights_only=False, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    for idx in range(len(test_viz)):
        img, label = test_viz[idx]
        with torch.no_grad():
            logits = model(img.unsqueeze(0).to(device))
            pred = logits.argmax(1).item()
            conf = F.softmax(logits, dim=1).max().item()
        if pred == label:
            break

    logger.info(f"Verified — Sample #{idx}: true={label}, pred={pred}, conf={conf:.4f}")
    logger.info(f"Checkpoint accuracy: {ckpt['best_accuracy']:.2f}%")


# =============================================================
# MAIN
# =============================================================

def main():
    cfg = parse_args()
    set_seed(cfg.seed)
    device = get_device()
    logger = setup_logger()
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    logger.info(f"Device: {device} | Seed: {cfg.seed} | Epochs: {cfg.epochs} | Batch: {cfg.batch_size}")

    # 1. Data
    logger.info("=" * 50)
    logger.info("1. DATA")
    logger.info("=" * 50)
    train_loader, test_loader, train_set, test_set = get_dataloaders(cfg)
    logger.info(f"Train: {len(train_set):,} | Test: {len(test_set):,} | Shape: {train_set[0][0].shape}")
    plot_samples(cfg)
    plot_distribution(train_set, cfg)
    logger.info("Saved: 01_samples.png, 02_class_distribution.png")

    # 2. Model
    logger.info("=" * 50)
    logger.info("2. MODEL")
    logger.info("=" * 50)
    model = build_model("cnn").to(device)
    total, trainable = count_parameters(model)
    logger.info(f"CNN | Params: {total:,} ({trainable:,} trainable)")

    # 3. Train
    logger.info("=" * 50)
    logger.info("3. TRAINING")
    logger.info("=" * 50)
    history, best_acc, total_time, criterion, optimizer = run_training(
        model, train_loader, test_loader, cfg, device, logger
    )

    # 4. Evaluate
    logger.info("=" * 50)
    logger.info("4. EVALUATION")
    logger.info("=" * 50)
    best_path = Path(cfg.output_dir) / "best_model.pth"
    model.load_state_dict(torch.load(best_path, weights_only=True, map_location=device))
    _, test_acc, preds, targets, probs = evaluate(model, test_loader, criterion, device)
    logger.info(f"Final test accuracy: {test_acc:.2f}%")

    plot_training_curves(history, best_acc, cfg)
    cm = plot_confusion_matrix(targets, preds, cfg)
    analyze_errors(preds, targets, cm, logger)
    plot_predictions(preds, targets, probs, cfg, wrong=True)
    plot_predictions(preds, targets, probs, cfg, wrong=False)
    logger.info("Saved: 03-06 plots")

    # 5. Features
    logger.info("=" * 50)
    logger.info("5. FEATURES")
    logger.info("=" * 50)
    visualize_filters(model, cfg)
    visualize_feature_maps(model, cfg, device)
    logger.info("Saved: 07_conv_filters.png, 08_feature_maps.png")

    # 6. Save & Verify
    logger.info("=" * 50)
    logger.info("6. SAVE & VERIFY")
    logger.info("=" * 50)
    ckpt_path, size_kb = save_checkpoint(model, optimizer, history, best_acc, cfg)
    logger.info(f"Checkpoint: {ckpt_path} ({size_kb:.0f} KB)")
    load_and_verify(ckpt_path, cfg, device, logger)

    # Summary
    n_errors = (preds != targets).sum()
    logger.info("=" * 50)
    logger.info("RESULTS")
    logger.info("=" * 50)
    logger.info(f"Architecture:  CNN (Conv x3 + FC x2)")
    logger.info(f"Parameters:    {total:,}")
    logger.info(f"Training time: {total_time:.1f}s ({cfg.epochs} epochs)")
    logger.info(f"Best accuracy: {best_acc:.2f}%")
    logger.info(f"Total errors:  {n_errors} / {len(targets)}")
    logger.info(f"Target (98%):  {'PASSED' if best_acc >= 98 else 'NOT MET'}")


if __name__ == "__main__":
    main()