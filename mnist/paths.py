"""Shared locations for source files, bundled models and generated outputs."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
CHECKPOINTS = MODELS / "checkpoints"
RESULTS = ROOT / "results"
DEMOS = ROOT / "demos"
MEDIA = DEMOS / "media"
WEB = ROOT / "mnist/demos/web"
