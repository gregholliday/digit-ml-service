# Digit ML Service  
**PyTorch Experiment Tracking + FastAPI Inference (Dockerized)**

This project is a practical, end-to-end machine learning service that goes beyond “the model trains”.

It demonstrates:
- repeatable experiment tracking
- explicit model selection criteria
- automated reporting with plots
- promotion of a “best” model
- serving that model via a FastAPI inference API
- clean Docker packaging

The goal is to mirror **real ML engineering workflows**, not just notebooks or one-off scripts.

---

## Key Features

- **Multiple model types**
  - MLP baseline
  - CNN (with optional data augmentation)
- **Experiment tracking**
  - `config.json` per run
  - `metrics.jsonl` (epoch-by-epoch logging)
  - auto-generated `report.md`
- **Leaderboard**
  - ranks runs by accuracy, latency, and size
- **Plots**
  - loss and accuracy curves per run
- **Model promotion**
  - explicitly select and promote the best run
- **Inference API**
  - FastAPI service loading the promoted model
- **Dockerized**
  - reproducible runtime using `python:3.14-slim`

---

## Repository Layout

```text
digit-ml-service/
  README.md
  requirements.txt
  docker-compose.yml
  docker/
    Dockerfile
  src/
    __init__.py
    train.py
    tracking.py
    plot_runs.py
    models/
      __init__.py
      cnn.py
    artifacts/
      runs/        # experiment outputs (gitignored)
      best/        # promoted model artifacts (gitignored)
  api/
    __init__.py
    app.py
    schemas.py
```

> ⚠️ **Note**  
> `src/artifacts/` is intentionally **not committed to Git**.  
> Training outputs and models are considered generated artifacts.

---

## Requirements

### Local development
- Python **3.11+** (tested with Python **3.14**)
- Linux / macOS / Windows (Linux recommended)

### Container runtime
- Docker
- Docker Compose

---

## Setup (Local)

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Training Experiments

Run training as a **module** (important for imports):

### MLP baseline
```bash
python -m src.train --model mlp --lr 0.001 --batch 128 --epochs 6
```

### CNN baseline
```bash
python -m src.train --model cnn --lr 0.001 --batch 128 --epochs 6
```

### CNN with augmentation
```bash
python -m src.train --model cnn --lr 0.0003 --batch 128 --epochs 8 --augment
```

Each run creates a folder under:

```text
src/artifacts/runs/<run_id>/
```

containing:
- `config.json`
- `metrics.jsonl`
- `model.pt`
- `labels.json`
- `report.md`

---

## Leaderboard

View and rank all runs:

```bash
python -m src.tracking leaderboard --limit 10
```

### Ranking criteria
1. **Highest validation accuracy**
2. **Lowest CPU inference latency**
3. **Smallest model size**

This enforces realistic, production-style decision making.

---

## Plots & Reports

Generate loss / accuracy plots and update the run report.

### Single run
```bash
python -m src.plot_runs --run <run_id>
```

### All runs
```bash
python -m src.plot_runs --all
```

Plots are saved to:

```text
src/artifacts/runs/<run_id>/plots/
  loss.png
  accuracy.png
```

and embedded automatically into `report.md`.

---

## Promote the Best Model

Once you’ve selected the winning run:

```bash
python -m src.tracking promote <run_id>
```

This copies the required files into:

```text
src/artifacts/best/
  model.pt
  config.json
  labels.json
  promoted_from.txt
```

Only **one** model is considered “production-ready” at a time.

---

## Inference API (Docker)

### Build and run
```bash
docker compose up --build
```

The service starts on port **8000**.

---

## API Endpoints

### Health check
```bash
curl http://localhost:8000/health
```

Response:
```json
{ "status": "ok" }
```

---

### Model info
```bash
curl http://localhost:8000/model-info
```

Returns the promoted run and its config.

---

### Predict
Example using a dummy 28×28 image (all zeros):

```bash
python - <<'PY'
import requests
pixels = [0.0]*784
r = requests.post(
    "http://localhost:8000/predict",
    json={"pixels": pixels}
)
print(r.json())
PY
```

Response:
```json
{
  "prediction": 0,
  "confidence": 0.91,
  "probs": [ ... ]
}
```

---

## Import & Packaging Notes

- Always run training / tools as modules:
  ```bash
  python -m src.train
  python -m src.tracking
  python -m src.plot_runs
  ```
- `src/` and `api/` are **top-level Python packages**
- Inside `src/`, use **relative imports**
- Docker sets `PYTHONPATH=/app` for clean resolution

---

## Why This Project Exists

This repo intentionally avoids:
- notebooks as the primary interface
- hard-coded “best” models
- magical experiment tracking

Instead, it demonstrates:
- explicit decisions
- auditable runs
- clean separation of training vs inference
- portability into enterprise systems later (databases, schedulers, dashboards)

---

## Roadmap / Next Steps

- Image upload endpoint (`/predict-file`)
- Batch inference
- Persistent prediction logging
- Database-backed experiment metadata
- Integration with external schedulers / pipelines

---

## License

MIT License. See `LICENSE` file for details.
