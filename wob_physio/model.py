"""Antimony / libRoadRunner physiological & training adaptation model loaders."""

import hashlib
import os
from pathlib import Path
import platform
import sys
from typing import Callable, Dict, Optional, Sequence, Tuple
import roadrunner

SEGMENTS = ("legs", "lower_back", "upper_back", "arms")


MUSCLE_POOLS = ("Slow", "Fast")

_CACHE_SCHEMA = "rr_state_v1"
_STATE_BLOB_CACHE: Dict[Tuple[str, str, str], bytes] = {}


def get_models_dir() -> Path:
    """Return the directory containing bundled ``*.ant`` and ``priors.yaml`` files."""
    candidate = Path(__file__).resolve().parent.parent / "models"
    if candidate.is_dir():
        return candidate
    import models as _models_pkg
    return Path(_models_pkg.__file__).resolve().parent


def _cache_disabled() -> bool:
    return os.environ.get("WOB_PHYSIO_NO_CACHE", "").strip().lower() in ("1", "true", "yes")


def get_cache_dir() -> Path:
    """Return the persistent disk cache directory for compiled RoadRunner snapshots."""
    override = os.environ.get("WOB_PHYSIO_CACHE_DIR", "").strip()
    if override:
        return Path(override)
    return Path.home() / ".cache" / "wob_physio"


def clear_model_cache(*, disk: bool = False) -> None:
    """Clear in-memory (and optionally on-disk) compiled RoadRunner state caches."""
    _STATE_BLOB_CACHE.clear()
    if disk:
        cache_dir = get_cache_dir()
        if cache_dir.is_dir():
            for pattern in ("*.rr", "multiscale_*.json"):
                for path in cache_dir.glob(pattern):
                    try:
                        path.unlink()
                    except OSError:
                        pass


def _configure_fast_llvm() -> None:
    """Disable heavy LLVM optimization passes that dominate compile time on large ODEs."""
    cfg = roadrunner.Config
    for attr in (
        "LOADSBMLOPTIONS_OPTIMIZE_GVN",
        "LOADSBMLOPTIONS_OPTIMIZE_CFG_SIMPLIFICATION",
        "LOADSBMLOPTIONS_OPTIMIZE_INSTRUCTION_SIMPLIFIER",
        "LOADSBMLOPTIONS_OPTIMIZE_DEAD_INST_ELIMINATION",
        "LOADSBMLOPTIONS_OPTIMIZE_DEAD_CODE_ELIMINATION",
        "LOADSBMLOPTIONS_OPTIMIZE_INSTRUCTION_COMBINING",
    ):
        if hasattr(cfg, attr):
            cfg.setValue(getattr(cfg, attr), False)


def models_content_hash(
    models_dir: Path,
    *,
    files: Optional[Sequence[str]] = None,
    extra_salt: str = "",
) -> str:
    """Compute a content-addressed SHA-256 digest over model ``*.ant`` sources & ABI."""
    h = hashlib.sha256()
    h.update(_CACHE_SCHEMA.encode("utf-8"))
    h.update(b"\0")
    h.update(str(getattr(roadrunner, "__version__", "")).encode("utf-8"))
    h.update(b"\0")
    h.update(sys.platform.encode("utf-8"))
    h.update(b"\0")
    h.update(platform.machine().encode("utf-8"))
    h.update(b"\0")
    h.update(extra_salt.encode("utf-8"))
    h.update(b"\0")

    if files is None:
        paths = sorted(models_dir.glob("*.ant"), key=lambda p: p.name)
    else:
        paths = [models_dir / name for name in sorted(files)]

    for path in paths:
        h.update(path.name.encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _install_safe_setattr(r) -> None:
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

        orig_getattr = getattr(cls, "__getattr__", None)

        def _safe_getattr(self, name):
            if not name.startswith("_") and name not in ("this", "model"):
                model = object.__getattribute__(self, "model") if hasattr(cls, "model") else None
                if model is not None and hasattr(model, name):
                    return getattr(model, name)
            if orig_getattr is not None:
                return orig_getattr(self, name)
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

        cls.__setattr__ = _safe_setattr
        cls.__getattr__ = _safe_getattr
        cls._safe_setattr_installed = True


def load_cached_roadrunner(
    cache_tag: str,
    build_fn: Callable[[], "roadrunner.RoadRunner"],
    models_dir=None,
    *,
    files: Optional[Sequence[str]] = None,
    extra_salt: str = "",
) -> "roadrunner.RoadRunner":
    """Load an isolated RoadRunner instance from an in-memory/disk SHA-256 snapshot cache."""
    mdir = Path(models_dir).resolve() if models_dir is not None else get_models_dir().resolve()
    if _cache_disabled():
        _configure_fast_llvm()
        r = build_fn()
        _install_safe_setattr(r)
        return r

    digest = models_content_hash(mdir, files=files, extra_salt=extra_salt)[:16]
    mem_key = (cache_tag, str(mdir), digest)
    blob = _STATE_BLOB_CACHE.get(mem_key)
    if blob is not None:
        r = roadrunner.RoadRunner()
        r.loadStateS(blob)
        _install_safe_setattr(r)
        return r

    cache_dir = get_cache_dir()
    cache_file = cache_dir / f"{cache_tag}_{digest}.rr"
    if cache_file.is_file():
        try:
            blob = cache_file.read_bytes()
            r = roadrunner.RoadRunner()
            r.loadStateS(blob)
            _STATE_BLOB_CACHE[mem_key] = blob
            _install_safe_setattr(r)
            return r
        except Exception:
            try:
                cache_file.unlink()
            except OSError:
                pass

    _configure_fast_llvm()
    r = build_fn()
    try:
        blob = r.saveStateS()
        _STATE_BLOB_CACHE[mem_key] = blob
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_file = cache_file.with_name(f".{cache_file.name}.{os.getpid()}.tmp")
        tmp_file.write_bytes(blob)
        os.replace(tmp_file, cache_file)
    except Exception:
        pass

    _install_safe_setattr(r)
    return r


def load_global_model(models_dir=None, *, energy_budget: bool = False):
    mdir = Path(models_dir).resolve() if models_dir is not None else get_models_dir().resolve()

    def _build():
        import tellurium as te

        current_dir = os.getcwd()
        try:
            os.chdir(str(mdir))
            m = roadrunner.RoadRunner(te.antimonyToSBML("main.ant"))
        finally:
            os.chdir(current_dir)
        if energy_budget:
            m["init(UseEnergyBudget)"] = 1.0
            m.resetToOrigin()
        return m

    tag = "main_eb" if energy_budget else "main"
    return load_cached_roadrunner(tag, _build, mdir)


def load_adaptation_model(models_dir=None, sync_from_muscle: bool = True):
    """Load the slow-timescale (day-by-day / multi-week) Antimony training adaptation
    model from ``adaptation.ant`` in an isolated RoadRunner instance (time unit = 1 day).

    When ``sync_from_muscle=True`` (default), automatically injects the cached cellular
    surrogate parameters derived from ``muscle.ant`` via ``wob_physio.multiscale``.
    """
    mdir = Path(models_dir).resolve() if models_dir is not None else get_models_dir().resolve()

    def _build():
        import tellurium as te

        current_dir = os.getcwd()
        try:
            os.chdir(str(mdir))
            return roadrunner.RoadRunner(te.antimonyToSBML("adaptation.ant"))
        finally:
            os.chdir(current_dir)

    r_adapt = load_cached_roadrunner("adaptation", _build, mdir, files=("adaptation.ant",))

    if sync_from_muscle:
        from wob_physio.multiscale import apply_multiscale_fit, get_cached_multiscale_fit

        fit = get_cached_multiscale_fit(models_dir=str(mdir))
        apply_multiscale_fit(r_adapt, fit)
        r_adapt._multiscale_fit = fit
    return r_adapt
