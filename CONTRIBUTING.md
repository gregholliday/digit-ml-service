# Contributing

Thanks for your interest in contributing to **Digit ML Service**.

This project is intended to demonstrate clean, realistic ML engineering practices.
Contributions that improve clarity, correctness, or extensibility are welcome.

---

## Development Setup

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> Python 3.11+ is supported (tested with Python 3.14).

---

## Project Conventions

### Running Code

Always run project tools as modules:

```bash
python -m src.train
python -m src.tracking
python -m src.plot_runs
```

This ensures imports resolve correctly.

---

### Imports

- `src/` and `api/` are **top-level packages**
- Inside `src/`, use **relative imports**:
  ```python
  from .tracking import RunConfig
  from .models.cnn import SimpleCNN
  ```
- Inside `api/`, use absolute imports:
  ```python
  from api.schemas import PredictRequest
  from src.models.cnn import SimpleCNN
  ```

Avoid manipulating `sys.path`.

---

## Experiment Artifacts

Generated outputs are written to:

```text
src/artifacts/
```

These directories are **gitignored by default**:

- `runs/` – training experiments
- `best/` – promoted model artifacts

Do not commit artifacts unless the repository explicitly decides to version models.

---

## Adding a New Model

1. Add the model under:
   ```text
   src/models/
   ```
2. Expose it in `train.py`
3. Ensure it logs:
   - validation accuracy
   - CPU inference latency
   - model size
4. Verify it appears correctly in the leaderboard

---

## Plotting & Reporting

Plots should be generated via:

```bash
python -m src.plot_runs
```

Avoid embedding plotting logic directly in training loops.

---

## API Changes

- Keep the API stateless
- Load the model once at startup
- Avoid retraining or mutation inside request handlers
- Log latency and predictions minimally

---

## Docker Guidelines

- Base image: `python:3.14-slim`
- Set `PYTHONPATH=/app`
- Do not bake large artifacts into the image unless explicitly required

---

## Commit Guidelines

- Keep commits focused and small
- Prefer descriptive commit messages:
  - `Add CNN augmentation option`
  - `Improve leaderboard sorting`
- Avoid committing generated files

---

## Questions / Discussion

If you are unsure about a change:
- open an issue
- or document assumptions clearly in the PR

The goal is clarity and reproducibility over cleverness.

Thanks for contributing!

