# src/plot_runs.py
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
RUNS_DIR = ARTIFACTS_DIR / "runs"


def read_metrics(run_dir: Path) -> List[Dict[str, Any]]:
    p = run_dir / "metrics.jsonl"
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    # Keep epoch records; drop final summary-only records if they don't have train_loss
    return [r for r in rows if "epoch" in r and ("train_loss" in r or "val_loss" in r or "train_acc" in r or "val_acc" in r)]


def plot_loss_acc(run_dir: Path) -> List[Path]:
    rows = read_metrics(run_dir)
    if not rows:
        return []

    epochs = [int(r["epoch"]) for r in rows]
    train_loss = [r.get("train_loss") for r in rows]
    val_loss = [r.get("val_loss") for r in rows]
    train_acc = [r.get("train_acc") for r in rows]
    val_acc = [r.get("val_acc") for r in rows]

    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    out_paths: List[Path] = []

    # Loss plot
    plt.figure()
    if any(v is not None for v in train_loss):
        plt.plot(epochs, train_loss, label="train_loss")
    if any(v is not None for v in val_loss):
        plt.plot(epochs, val_loss, label="val_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title(f"Loss: {run_dir.name}")
    plt.legend()
    loss_path = plots_dir / "loss.png"
    plt.savefig(loss_path, bbox_inches="tight", dpi=150)
    plt.close()
    out_paths.append(loss_path)

    # Accuracy plot
    plt.figure()
    if any(v is not None for v in train_acc):
        plt.plot(epochs, train_acc, label="train_acc")
    if any(v is not None for v in val_acc):
        plt.plot(epochs, val_acc, label="val_acc")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.title(f"Accuracy: {run_dir.name}")
    plt.legend()
    acc_path = plots_dir / "accuracy.png"
    plt.savefig(acc_path, bbox_inches="tight", dpi=150)
    plt.close()
    out_paths.append(acc_path)

    return out_paths


def update_report(run_dir: Path, plot_paths: List[Path]) -> None:
    report = run_dir / "report.md"
    if not report.exists():
        return

    text = report.read_text(encoding="utf-8")

    marker = "\n\n## Plots\n"
    # Remove old plots section if present (simple approach)
    if marker in text:
        text = text.split(marker)[0].rstrip()

    rels = []
    for p in plot_paths:
        rel = p.relative_to(run_dir)
        rels.append(rel.as_posix())

    plot_md = marker + "\n".join([f"![{Path(r).stem}]({r})" for r in rels]) + "\n"
    report.write_text(text + plot_md, encoding="utf-8")


def plot_one(run_id: str) -> None:
    run_dir = RUNS_DIR / run_id
    if not run_dir.exists():
        raise FileNotFoundError(f"Run not found: {run_id}")
    paths = plot_loss_acc(run_dir)
    if paths:
        update_report(run_dir, paths)
        print(f"Generated plots for {run_id}:")
        for p in paths:
            print(f"  {p}")
    else:
        print(f"No epoch metrics found for {run_id}.")


def plot_all(limit: Optional[int] = None) -> None:
    run_dirs = sorted([p for p in RUNS_DIR.iterdir() if p.is_dir()])
    if limit is not None:
        run_dirs = run_dirs[-limit:]
    for rd in run_dirs:
        paths = plot_loss_acc(rd)
        if paths:
            update_report(rd, paths)
            print(f"{rd.name}: ok")
        else:
            print(f"{rd.name}: no metrics")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=str, help="Run ID to plot (e.g., 2026..._cnn_abc123)")
    ap.add_argument("--all", action="store_true", help="Plot all runs")
    ap.add_argument("--limit", type=int, default=None, help="If --all, plot only last N runs")
    args = ap.parse_args()

    if args.all:
        plot_all(limit=args.limit)
    elif args.run:
        plot_one(args.run)
    else:
        ap.error("Provide --run <run_id> or --all")

if __name__ == "__main__":
    main()
