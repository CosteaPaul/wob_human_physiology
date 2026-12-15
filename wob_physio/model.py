"""Antimony / libRoadRunner physiological & training adaptation model loaders."""

import os
from pathlib import Path
import tellurium as te

SEGMENTS = ("legs", "lower_back", "upper_back", "arms")


def muscle_pools(compressed: bool) -> tuple[str, ...]:
    return ("Whole",) if compressed else ("Slow", "Fast")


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
                      energy_budget: bool = False, compressed: bool | None = None,
                      closed_loop: bool = False, mrs_baseline: bool | None = None):
    """Load acute physiology. Closed-loop runs default to the MRS resting pools."""
    if compressed is None:
        compressed = closed_loop or bool(mrs_baseline)
    if mrs_baseline is None:
        mrs_baseline = closed_loop
    if mrs_baseline and not compressed:
        raise ValueError("The MRS baseline requires compressed muscle")
    if closed_loop and (not compressed or energy_budget):
        raise ValueError("Closed-loop power requires compressed muscle without the energy budget")
    if reduced_activation is None:
        reduced_activation = compressed or energy_budget or _ACTIVATION == "reduced"
    if compressed and not reduced_activation:
        raise ValueError("Compressed muscle requires reduced activation")
    if energy_budget and not reduced_activation:
        raise ValueError("The energy budget requires reduced activation to isolate myosin ATP")
    if models_dir is None:
        models_dir = str(get_models_dir())

    current_dir = os.getcwd()
    try:
        os.chdir(models_dir)
        source = "main.ant"
        if not compressed:
            source = Path(source).read_text()
            if source.count("MuscleModule()") != len(SEGMENTS) + 1:
                raise ValueError("Expected a reference muscle and one module per segment")
            source = source.replace("MuscleModule()", "PairedMuscleModule()")
        r = te.loada(source)
        r._compressed = compressed
        if not reduced_activation:
            r["init(UseReducedActivation)"] = 0.0
        if reduced_activation:
            # Retain the resting concentrations for compatibility but remove
            # free and stored calcium from the integrated state vector.
            for muscle in ("M", *(f"M_{seg}" for seg in SEGMENTS)):
                for pool in muscle_pools(compressed):
                    for species in ("Ca", "Ca_SR"):
                        r.setBoundary(f"{muscle}_{pool}_{species}", True, False)
            r.regenerateModel()
            r["init(UseReducedActivation)"] = 1.0
            if energy_budget:
                r["init(UseEnergyBudget)"] = 1.0
            for muscle in ("M", *(f"M_{seg}" for seg in SEGMENTS)):
                if closed_loop:
                    r[f"init({muscle}_closed_loop)"] = 1.0
                if mrs_baseline:
                    r[f"init({muscle}_Whole_mrs_baseline)"] = 1.0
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


def load_adaptation_model(models_dir=None, sync_from_muscle: bool = True, *, compressed: bool = False):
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
        source = "adaptation.ant"
        if not compressed:
            before, layout = Path(source).read_text().split("// BEGIN fibre layout")
            _, after = layout.split("// END fibre layout")
            source = before + Path("paired_tissue.ant").read_text() + after
        sbml = te.antimonyToSBML(source)
        r_adapt = roadrunner.RoadRunner(sbml)
        r_adapt._compressed = compressed
    finally:
        os.chdir(current_dir)

    if sync_from_muscle:
        from wob_physio.multiscale import apply_multiscale_fit, get_cached_multiscale_fit

        fit = get_cached_multiscale_fit(models_dir=models_dir, compressed=compressed)
        apply_multiscale_fit(r_adapt, fit)
        r_adapt._multiscale_fit = fit
    elif not compressed:
        fallback = {"theta_cp": 0.8186507, "aero_to_max_power": 0.4856953, "int_exp_central": 1.2677}
        for segment in SEGMENTS:
            prefix = f"M_{segment}_"
            fallback[prefix + "theta_cp"] = fallback["theta_cp"]
            fallback[prefix + "aero_to_max_power"] = fallback["aero_to_max_power"]
            fallback[prefix + "theta_lt1"] = 0.6922
            fallback[prefix + "gamma_mito_dim"] = 1.3004
            fallback[prefix + "int_exp_ampk"] = fallback["int_exp_central"]
        for key, value in fallback.items():
            r_adapt[f"init({key})"] = value
    return r_adapt
