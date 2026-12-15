"""Antimony / libRoadRunner physiological & training adaptation model loaders."""

import os
from pathlib import Path
import tellurium as te

SEGMENTS = ("legs", "lower_back", "upper_back", "arms")


MUSCLE_POOLS = ("Slow", "Fast")


# A comparison run must use the same mode for every model, including cached fits.
_ACTIVATION = os.environ.get("WOB_PHYSIO_ACTIVATION", "calcium")
if _ACTIVATION not in ("calcium", "reduced"):
    raise ValueError("WOB_PHYSIO_ACTIVATION must be 'calcium' or 'reduced'")


def get_models_dir() -> Path:
    """Return the directory containing bundled ``*.ant`` and ``priors.yaml`` files."""
    candidate = Path(__file__).resolve().parent.parent / "models"
    if candidate.is_dir():
        return candidate
    import models as _models_pkg
    return Path(_models_pkg.__file__).resolve().parent


def load_global_model(models_dir=None, *, reduced_activation: bool | None = None,
                      energy_budget: bool = False):
    if reduced_activation is None:
        reduced_activation = energy_budget or _ACTIVATION == "reduced"
    if energy_budget and not reduced_activation:
        raise ValueError("The energy budget requires reduced activation to isolate myosin ATP")
    if models_dir is None:
        models_dir = str(get_models_dir())

    current_dir = os.getcwd()
    try:
        os.chdir(models_dir)
        r = te.loada("main.ant")
        if not reduced_activation:
            r["init(UseReducedActivation)"] = 0.0
        if reduced_activation:
            # Retain the resting concentrations for compatibility but remove
            # free and stored calcium from the integrated state vector.
            for muscle in ("M", *(f"M_{seg}" for seg in SEGMENTS)):
                for pool in MUSCLE_POOLS:
                    for species in ("Ca", "Ca_SR"):
                        r.setBoundary(f"{muscle}_{pool}_{species}", True, False)
            r.regenerateModel()
            r["init(UseReducedActivation)"] = 1.0
            if energy_budget:
                r["init(UseEnergyBudget)"] = 1.0
        cls = type(r)
        if not getattr(cls, "_safe_setattr_installed", False):
            orig_setattr = cls.__setattr__

            def _safe_setattr(self, name, value):
                if not name.startswith("_") and name != "this":
                    try:
                        self[name] = value
                        return
                    except Exception:
                        pass
                orig_setattr(self, name, value)

            cls.__setattr__ = _safe_setattr
            cls._safe_setattr_installed = True
        return r
    finally:
        os.chdir(current_dir)


def load_adaptation_model(models_dir=None, sync_from_muscle: bool = True):
    """Load the slow-timescale (day-by-day / multi-week) Antimony training adaptation
    model from ``adaptation.ant`` in an isolated RoadRunner instance (time unit = 1 day).

    When ``sync_from_muscle=True`` (default), automatically injects the cached cellular
    surrogate parameters derived from ``muscle.ant`` via ``wob_physio.multiscale``.
    """
    import roadrunner

    if models_dir is None:
        models_dir = str(get_models_dir())

    current_dir = os.getcwd()
    try:
        os.chdir(models_dir)
        r_adapt = roadrunner.RoadRunner(te.antimonyToSBML("adaptation.ant"))
    finally:
        os.chdir(current_dir)

    if sync_from_muscle:
        from wob_physio.multiscale import apply_multiscale_fit, get_cached_multiscale_fit

        fit = get_cached_multiscale_fit(models_dir=models_dir)
        apply_multiscale_fit(r_adapt, fit)
        r_adapt._multiscale_fit = fit
    return r_adapt
