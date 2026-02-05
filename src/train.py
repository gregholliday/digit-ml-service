from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

from .models.cnn import SimpleCNN, SimpleMLP
from .tracking import RunConfig, create_run_dir, log_metric, write_report


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_loaders(batch_size: int, augment: bool) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    # MNIST normalization commonly used
    base = [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]

    if augment:
        # Very light augmentation; MNIST doesn’t need much
        train_tfms = transforms.Compose([
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
            *base,
        ])
    else:
        train_tfms = transforms.Compose(base)

    test_tfms = transforms.Compose(base)

    train_ds = datasets.MNIST(root=str(Path(__file__).parent / "data"), train=True, download=True, transform=train_tfms)
    val_ds = datasets.MNIST(root=str(Path(__file__).parent / "data"), train=False, download=True, transform=test_tfms)

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, val_loader


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        loss_sum += loss.item() * x.size(0)

        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()

    return loss_sum / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mlp", "cnn"], default="cnn")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)

    cfg = RunConfig(
        model=args.model,
        lr=args.lr,
        batch_size=args.batch,
        epochs=args.epochs,
        seed=args.seed,
        augment=bool(args.augment),
        device=str(device),
    )
    run_dir = create_run_dir(cfg)
    print(f"Run: {cfg.run_id}")
    print(f"Artifacts: {run_dir}")

    train_loader, val_loader = get_loaders(args.batch, args.augment)

    if args.model == "cnn":
        model = SimpleCNN(num_classes=10)
    else:
        model = SimpleMLP(num_classes=10)

    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    start = time.time()
    best_val_acc = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()

        train_loss = epoch_loss / total
        train_acc = correct / total
        val_loss, val_acc = evaluate(model, val_loader, device)

        if val_acc > best_val_acc:
            best_val_acc = val_acc

        log_metric(run_dir, {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })

        print(f"Epoch {epoch}/{args.epochs}  train_loss={train_loss:.4f} train_acc={train_acc:.4f}  val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

    train_seconds = time.time() - start

    # Save model + labels
    model_path = run_dir / "model.pt"
    torch.save(model.state_dict(), model_path)
    (run_dir / "labels.json").write_text(json.dumps({"classes": list(range(10))}, indent=2), encoding="utf-8")

    # Post-run metrics: model size
    model_size_kb = model_path.stat().st_size / 1024.0

    # Quick CPU latency benchmark (single batch)
    cpu_latency_ms = benchmark_cpu_latency(model, batch_size=1)

    # Append final summary line
    log_metric(run_dir, {
        "epoch": args.epochs,
        "val_acc": best_val_acc,
        "train_seconds": train_seconds,
        "model_size_kb": model_size_kb,
        "cpu_latency_ms": cpu_latency_ms,
        "final": True,
    })

    write_report(run_dir, f"""# Run Report: {cfg.run_id}

- Model: **{cfg.model}**
- LR: **{cfg.lr}**
- Batch: **{cfg.batch_size}**
- Epochs: **{cfg.epochs}**
- Augment: **{cfg.augment}**
- Device: **{cfg.device}**
- Best Val Acc: **{best_val_acc:.4f}**
- Train Time (s): **{train_seconds:.2f}**
- CPU Latency (ms, batch=1): **{cpu_latency_ms:.3f}**
- Model Size (KB): **{model_size_kb:.1f}**
""")

    print("\nFinal:")
    print(f"  best_val_acc={best_val_acc:.4f}")
    print(f"  train_seconds={train_seconds:.2f}")
    print(f"  cpu_latency_ms={cpu_latency_ms:.3f}")
    print(f"  model_size_kb={model_size_kb:.1f}")


@torch.no_grad()
def benchmark_cpu_latency(model: nn.Module, batch_size: int = 1, iters: int = 200) -> float:
    """
    Rough CPU latency in milliseconds for forward pass.
    """
    device = torch.device("cpu")
    model_cpu = model.to(device)
    model_cpu.eval()
    x = torch.randn(batch_size, 1, 28, 28, device=device)

    # warmup
    for _ in range(20):
        _ = model_cpu(x)

    t0 = time.time()
    for _ in range(iters):
        _ = model_cpu(x)
    t1 = time.time()

    return ((t1 - t0) / iters) * 1000.0


if __name__ == "__main__":
    main()
