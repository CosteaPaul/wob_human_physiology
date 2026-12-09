"""Antimony / libRoadRunner physiological & training adaptation model loaders."""

import os
from pathlib import Path
import tellurium as te

SEGMENTS = ("legs", "lower_back", "upper_back", "arms")


def get_models_dir() -> Path:
    """Return the directory containing bundled ``*.ant`` and ``priors.yaml`` files."""
    candidate = Path(__file__).resolve().parent.parent / "models"
    if candidate.is_dir():
        return candidate
    import models as _models_pkg
    return Path(_models_pkg.__file__).resolve().parent


def load_global_model(models_dir=None):
    """Load the fast-timescale modular Antimony metabolic model from ``main.ant`` (time unit = 1 min)."""
    if models_dir is None:
        models_dir = str(get_models_dir())

    current_dir = os.getcwd()
    try:
        os.chdir(models_dir)
        r = te.loada("main.ant")
        cls = type(r)
        if not getattr(cls, "_safe_setattr_installed", False):
            orig_setattr = cls.__setattr__

            def _safe_setattr(self, name, value):
                if not name.startswith("_") and name != "this":
                    try:
                        self[name] = value
                        if name == "athlete_mito_scale":
                            for _m in ("M", "M_legs", "M_lower_back", "M_upper_back", "M_arms"):
                                self[f"{_m}_mito_scale"] = value
                        return
                    except Exception:
                        pass
                orig_setattr(self, name, value)

            cls.__setattr__ = _safe_setattr
            cls._safe_setattr_installed = True
        return r
    finally:
        os.chdir(current_dir)


def load_adaptation_model(models_dir=None):
    """Load the slow-timescale (day-by-day / multi-week) Antimony training adaptation
    model from ``adaptation.ant`` in an isolated RoadRunner instance (time unit = 1 day).
    """
    import roadrunner

    if models_dir is None:
        models_dir = str(get_models_dir())

    current_dir = os.getcwd()
    try:
        os.chdir(models_dir)
        sbml = te.antimonyToSBML("adaptation.ant")
        return roadrunner.RoadRunner(sbml)
    finally:
        os.chdir(current_dir)
