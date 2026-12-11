"""Bundled Antimony (.ant) physiological & adaptation models and standalone group priors."""
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent
PRIORS_PATH = MODELS_DIR / "priors.yaml"
