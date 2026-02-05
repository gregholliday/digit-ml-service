from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
RUNS_DIR = ARTIFACTS_DIR / "runs"
BEST_DIR = ARTIFACTS_DIR / "best"


def _utc_now_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _short_hash(n: int = 6) -> str:
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789"
    return "".join(random.choice(alphabet) for _ in range(n))


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        return out
    except Exception:
        return None


def ensure_dirs() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    BEST_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class RunConfig:
    model: str
    lr: float
    batch_size: int
    epochs: int
    seed: int
    augment: bool
    device: str
    dataset: str = "MNIST"
    created_utc: str = ""
    run_id: str = ""
    git_commit: Optional[str] = None
    python: str = ""
    platform: str = ""


def create_run_dir(cfg: RunConfig) -> Path:
    ensure_dirs()
    run_id = f"{_utc_now_compact()}_{cfg.model}_{_short_hash()}"
    cfg.run_id = run_id
    cfg.created_utc = _utc_now_compact()
    cfg.git_commit = _git_commit()
    cfg.python = platform.python_version()
    cfg.platform = platform.platform()
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    # metrics.jsonl is append-only; create empty file
    (run_dir / "metrics.jsonl").write_text("", encoding="utf-8")
    return run_dir


def log_metric(run_dir: Path, record: Dict[str, Any]) -> None:
    path = run_dir / "metrics.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def write_report(run_dir: Path, text: str) -> None:
    (run_dir / "report.md").write_text(text, encoding="utf-8")


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _iter_runs() -> Iterable[Path]:
    ensure_dirs()
    for p in RUNS_DIR.iterdir():
        if p.is_dir() and (p / "config.json").exists():
            yield p


def _final_metrics(run_dir: Path) -> Dict[str, Any]:
    """
    Returns the last line from metrics.jsonl (if any), otherwise empty dict.
    """
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.exists():
        return {}
    lines = [ln for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return {}
    return json.loads(lines[-1])


def leaderboard(limit: int = 20) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for run_dir in _iter_runs():
        cfg = _read_json(run_dir / "config.json")
        fin = _final_metrics(run_dir)
        row = {
            "run_id": cfg.get("run_id") or run_dir.name,
            "model": cfg.get("model"),
            "lr": cfg.get("lr"),
            "batch": cfg.get("batch_size"),
            "epochs": cfg.get("epochs"),
            "augment": cfg.get("augment"),
            "val_acc": fin.get("val_acc"),
            "cpu_latency_ms": fin.get("cpu_latency_ms"),
            "model_size_kb": fin.get("model_size_kb"),
            "train_seconds": fin.get("train_seconds"),
        }
        rows.append(row)

    # Sort per your rule:
    # 1) highest val_acc
    # 2) lowest cpu_latency_ms
    # 3) lowest model_size_kb
    def key(r: Dict[str, Any]):
        va = r["val_acc"]
        lat = r["cpu_latency_ms"]
        size = r["model_size_kb"]
        # None-safe defaults
        va = -1.0 if va is None else float(va)
        lat = 1e12 if lat is None else float(lat)
        size = 1e12 if size is None else float(size)
        return (-va, lat, size)

    rows.sort(key=key)
    return rows[:limit]


def promote(run_id: str) -> None:
    run_dir = RUNS_DIR / run_id
    if not run_dir.exists():
        raise FileNotFoundError(f"Run not found: {run_id}")

    needed = ["model.pt", "config.json", "labels.json"]
    for f in needed:
        if not (run_dir / f).exists():
            raise FileNotFoundError(f"Missing {f} in {run_dir}")

    BEST_DIR.mkdir(parents=True, exist_ok=True)
    for f in needed:
        shutil.copy2(run_dir / f, BEST_DIR / f)

    # Also record which run was promoted
    (BEST_DIR / "promoted_from.txt").write_text(run_id + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_lb = sub.add_parser("leaderboard", help="Show sorted runs")
    p_lb.add_argument("--limit", type=int, default=20)

    p_promote = sub.add_parser("promote", help="Promote a run_id to artifacts/best/")
    p_promote.add_argument("run_id", type=str)

    args = parser.parse_args()

    if args.cmd == "leaderboard":
        rows = leaderboard(limit=args.limit)
        if not rows:
            print("No runs found yet.")
            return
        # Simple console table
        headers = ["run_id", "model", "lr", "batch", "epochs", "augment", "val_acc", "cpu_latency_ms", "model_size_kb"]
        print(" | ".join(headers))
        print("-" * 140)
        for r in rows:
            print(" | ".join(str(r.get(h)) for h in headers))

    elif args.cmd == "promote":
        promote(args.run_id)
        print(f"Promoted: {args.run_id} -> {BEST_DIR}")


if __name__ == "__main__":
    main()
