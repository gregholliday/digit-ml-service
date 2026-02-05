from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException

from api.schemas import PredictRequest, PredictResponse
from src.models.cnn import SimpleCNN, SimpleMLP

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
BEST_DIR = ROOT / "src" / "artifacts" / "best"

app = FastAPI(title="Digit ML Service", version="0.1.0")

model = None
labels = None
config = None


def load_best():
    global model, labels, config
    cfg_path = BEST_DIR / "config.json"
    model_path = BEST_DIR / "model.pt"
    labels_path = BEST_DIR / "labels.json"

    if not cfg_path.exists() or not model_path.exists() or not labels_path.exists():
        raise RuntimeError("Best model artifacts not found. Promote a run into src/artifacts/best/ first.")

    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    labels = json.loads(labels_path.read_text(encoding="utf-8"))

    mtype = config.get("model", "cnn")
    if mtype == "mlp":
        net = SimpleMLP(num_classes=10)
    else:
        net = SimpleCNN(num_classes=10)

    net.load_state_dict(torch.load(model_path, map_location="cpu"))
    net.eval()
    model = net


@app.on_event("startup")
def _startup():
    load_best()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    promoted_from = None
    p = BEST_DIR / "promoted_from.txt"
    if p.exists():
        promoted_from = p.read_text(encoding="utf-8").strip()
    return {
        "promoted_from": promoted_from,
        "config": config,
        "labels": labels,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    if len(req.pixels) != 28 * 28:
        raise HTTPException(status_code=400, detail="pixels must be length 784 (28x28)")

    x = np.array(req.pixels, dtype=np.float32).reshape(1, 1, 28, 28)
    xt = torch.from_numpy(x)

    t0 = time.time()
    with torch.no_grad():
        logits = model(xt)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0].tolist()
    t1 = time.time()

    pred = int(np.argmax(probs))
    conf = float(probs[pred])

    # Minimal log to stdout (docker logs)
    print(f"predict pred={pred} conf={conf:.4f} latency_ms={(t1-t0)*1000.0:.3f}")

    return PredictResponse(prediction=pred, confidence=conf, probs=probs)
