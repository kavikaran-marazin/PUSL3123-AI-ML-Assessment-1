"""
Exercise 4: Training & Evaluation Script for Width and Depth Experiments
PUSL3123 - AI and Machine Learning

Runs all six CNN architectures (3 width variations, 3 depth variations) on
CIFAR-10 under identical dataset splits and training hyperparameters, saving
checkpoints, metrics, CSV summaries, JSON histories, and comparison plots.
"""

import json
import os
import random
import time
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
import torchvision
import torchvision.transforms as transforms

from model import EXPERIMENT_CONFIGS, build_model, count_trainable_parameters


SEED = 42
BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 0.001
VAL_SIZE = 5000
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def set_seed(seed: int = SEED) -> None:
    """Fix random seeds for reproducible splits, initialisations, and shuffling."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _dataset_to_tensor_dataset(dataset) -> TensorDataset:
    """Pre-transform a deterministic torchvision dataset into an in-memory TensorDataset."""
    images = torch.stack([dataset[i][0] for i in range(len(dataset))])
    labels = torch.tensor(dataset.targets, dtype=torch.long)
    return TensorDataset(images, labels)


def get_dataloaders(
    data_dir: str = "../data",
    batch_size: int = BATCH_SIZE,
    val_size: int = VAL_SIZE,
    seed: int = SEED,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Load CIFAR-10 and create deterministic 45,000 / 5,000 / 10,000 partitions."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    raw_train = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform
    )
    raw_test = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform
    )

    full_train_tensor = _dataset_to_tensor_dataset(raw_train)
    test_tensor = _dataset_to_tensor_dataset(raw_test)

    train_size = len(full_train_tensor) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(
        full_train_tensor, [train_size, val_size], generator=generator
    )

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_tensor, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(targets).sum().item()
        total += targets.size(0)

    return running_loss / total, 100.0 * correct / total


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * inputs.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(targets).sum().item()
            total += targets.size(0)

    return running_loss / total, 100.0 * correct / total


def run_single_experiment(
    config: Dict,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    results_dir: str,
    epochs: int = EPOCHS,
    lr: float = LEARNING_RATE,
    seed: int = SEED,
) -> Dict:
    """Train and evaluate one architecture variation under controlled settings."""
    set_seed(seed)
    model = build_model(config).to(device)
    params = count_trainable_parameters(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }

    print(f"\nStarting: {config['label']} (Params: {params:,})")
    print("=" * 68)
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(tr_loss)
        history["train_accuracy"].append(tr_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] | "
            f"Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%"
        )

    elapsed_sec = time.time() - start_time
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    ckpt_path = os.path.join(results_dir, f"{config['key']}.pth")
    result_path = os.path.join(results_dir, f"{config['key']}_result.json")
    torch.save(model.state_dict(), ckpt_path)

    payload = {
        "config": config,
        "parameters": params,
        "training_time_sec": round(elapsed_sec, 2),
        "history": history,
        "test_loss": round(test_loss, 4),
        "test_accuracy": round(test_acc, 2),
    }
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)

    print("=" * 68)
    print(
        f"Completed {config['label']} in {elapsed_sec:.1f}s | "
        f"Best Val Acc: {max(history['val_accuracy']):.2f}% | "
        f"Final Val Acc: {history['val_accuracy'][-1]:.2f}% | "
        f"Test Acc: {test_acc:.2f}%"
    )

    return payload


def generate_plots(all_results: Dict[str, Dict], graphs_dir: str) -> None:
    """Generate and save all Exercise 4 comparison graphs."""
    os.makedirs(graphs_dir, exist_ok=True)
    width_items = [r for r in all_results.values() if r["config"]["group"] == "width"]
    depth_items = [r for r in all_results.values() if r["config"]["group"] == "depth"]

    # 1. Validation Accuracy vs Width & Depth (2-panel)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    w_labels = [r["config"]["level"] for r in width_items]
    w_final_val = [r["history"]["val_accuracy"][-1] for r in width_items]
    w_best_val = [max(r["history"]["val_accuracy"]) for r in width_items]
    axes[0].plot(w_labels, w_final_val, marker="o", linewidth=2, label="Final Val Accuracy (Epoch 15)")
    axes[0].plot(w_labels, w_best_val, marker="s", linestyle="--", linewidth=2, label="Best Val Accuracy")
    for x, y in zip(w_labels, w_final_val):
        axes[0].annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    axes[0].set_title("Validation Accuracy vs Model Width (2 Conv Layers)")
    axes[0].set_xlabel("Network Width (Kernels per Conv Layer)")
    axes[0].set_ylabel("Validation Accuracy (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    d_labels = [r["config"]["level"] for r in depth_items]
    d_final_val = [r["history"]["val_accuracy"][-1] for r in depth_items]
    d_best_val = [max(r["history"]["val_accuracy"]) for r in depth_items]
    axes[1].plot(d_labels, d_final_val, marker="o", linewidth=2, color="darkorange", label="Final Val Accuracy (Epoch 15)")
    axes[1].plot(d_labels, d_best_val, marker="s", linestyle="--", linewidth=2, color="green", label="Best Val Accuracy")
    for x, y in zip(d_labels, d_final_val):
        axes[1].annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    axes[1].set_title("Validation Accuracy vs Model Depth (32 Kernels/Layer)")
    axes[1].set_xlabel("Network Depth")
    axes[1].set_ylabel("Validation Accuracy (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(graphs_dir, "val_accuracy_vs_width_depth.png"), dpi=300)
    plt.close(fig)

    # 2. Training Loss Curves (Width vs Depth)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    epochs_range = range(1, EPOCHS + 1)
    for r in width_items:
        axes[0].plot(epochs_range, r["history"]["train_loss"], marker="o", markersize=4, label=r["config"]["label"])
    axes[0].set_title("Training Loss – Width Variations")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Training Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    for r in depth_items:
        axes[1].plot(epochs_range, r["history"]["train_loss"], marker="s", markersize=4, label=r["config"]["label"])
    axes[1].set_title("Training Loss – Depth Variations")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Training Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(graphs_dir, "training_loss_comparison.png"), dpi=300)
    plt.close(fig)

    # 3. Training & Validation Accuracy Curves for All 6 Models
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for r in width_items:
        axes[0].plot(epochs_range, r["history"]["train_accuracy"], linestyle="-", label=f"{r['config']['level']} (Train)")
        axes[0].plot(epochs_range, r["history"]["val_accuracy"], linestyle="--", marker="o", markersize=3, label=f"{r['config']['level']} (Val)")
    axes[0].set_title("Train & Val Accuracy – Width Variations")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    for r in depth_items:
        axes[1].plot(epochs_range, r["history"]["train_accuracy"], linestyle="-", label=f"{r['config']['level']} (Train)")
        axes[1].plot(epochs_range, r["history"]["val_accuracy"], linestyle="--", marker="s", markersize=3, label=f"{r['config']['level']} (Val)")
    axes[1].set_title("Train & Val Accuracy – Depth Variations")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(graphs_dir, "accuracy_curves_all.png"), dpi=300)
    plt.close(fig)

    # 4. Model Complexity (Trainable Parameters) vs Validation Accuracy & Generalisation Gap
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for grp, marker, color, title_lbl in [
        (width_items, "o", "tab:blue", "Width Variations"),
        (depth_items, "s", "tab:orange", "Depth Variations"),
    ]:
        xs = [r["parameters"] for r in grp]
        ys = [r["history"]["val_accuracy"][-1] for r in grp]
        gaps = [r["history"]["train_accuracy"][-1] - r["history"]["val_accuracy"][-1] for r in grp]
        axes[0].plot(xs, ys, marker=marker, linewidth=2, color=color, label=title_lbl)
        axes[1].plot(xs, gaps, marker=marker, linewidth=2, color=color, label=title_lbl)
        for r, x, y, g in zip(grp, xs, ys, gaps):
            axes[0].annotate(r["config"]["level"], (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
            axes[1].annotate(r["config"]["level"], (x, g), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

    axes[0].set_title("Trainable Parameters vs Final Validation Accuracy")
    axes[0].set_xlabel("Trainable Parameters")
    axes[0].set_ylabel("Validation Accuracy (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Trainable Parameters vs Generalisation Gap (Train - Val)")
    axes[1].set_xlabel("Trainable Parameters")
    axes[1].set_ylabel("Generalisation Gap (pp)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(graphs_dir, "complexity_vs_accuracy.png"), dpi=300)
    plt.close(fig)


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(base_dir)
    data_dir = os.path.join(project_root, "data")
    results_dir = os.path.join(base_dir, "results")
    graphs_dir = os.path.join(base_dir, "graphs")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(graphs_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Active Device: {device}")

    train_loader, val_loader, test_loader = get_dataloaders(data_dir=data_dir)
    print("DataLoaders ready (45,000 train / 5,000 val / 10,000 test).")

    all_results: Dict[str, Dict] = {}
    summary_rows = []

    for cfg in EXPERIMENT_CONFIGS:
        res = run_single_experiment(
            config=cfg,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            results_dir=results_dir,
        )
        all_results[cfg["key"]] = res
        hist = res["history"]
        summary_rows.append({
            "Experiment": cfg["label"],
            "Group": cfg["group"].capitalize(),
            "Conv Layers": cfg["conv_layers"],
            "Trainable Layers": cfg["trainable_layers"],
            "Channels": str(cfg["stage1_channels"] + cfg["stage2_channels"]),
            "Parameters": res["parameters"],
            "Final Train Loss": round(hist["train_loss"][-1], 4),
            "Final Val Loss": round(hist["val_loss"][-1], 4),
            "Final Train Acc (%)": round(hist["train_accuracy"][-1], 2),
            "Final Val Acc (%)": round(hist["val_accuracy"][-1], 2),
            "Best Val Acc (%)": round(max(hist["val_accuracy"]), 2),
            "Test Acc (%)": res["test_accuracy"],
            "Test Loss": res["test_loss"],
            "Generalisation Gap (%)": round(hist["train_accuracy"][-1] - hist["val_accuracy"][-1], 2),
            "Train Time (s)": res["training_time_sec"],
        })

    df = pd.DataFrame(summary_rows)
    df.to_csv(os.path.join(results_dir, "exercise_4_comparison.csv"), index=False)

    with open(os.path.join(results_dir, "experiment_histories.json"), "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=4)

    config_payload = {
        "dataset": "CIFAR-10",
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "loss_function": "CrossEntropyLoss",
        "training_samples": 45000,
        "validation_samples": 5000,
        "test_samples": 10000,
        "variations": EXPERIMENT_CONFIGS,
    }
    with open(os.path.join(results_dir, "experiment_config.json"), "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=4)

    generate_plots(all_results, graphs_dir)
    print("\n=== EXERCISE 4 SUMMARY ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
