"""Tests for SHA-256 content-addressed RoadRunner binary snapshot caching."""

import shutil
import pytest

from wob_physio.model import (
    clear_model_cache,
    get_models_dir,
    load_adaptation_model,
    load_global_model,
    models_content_hash,
)


def test_cached_global_model_isolation_and_reset():
    """Cached load_global_model() returns isolated instances with working resetToOrigin()."""
    r1 = load_global_model()
    r2 = load_global_model()
    r_eb = load_global_model(energy_budget=True)

    assert float(r1["UseEnergyBudget"]) == pytest.approx(0.0)
    assert float(r2["UseEnergyBudget"]) == pytest.approx(0.0)
    r_eb.resetToOrigin()
    assert float(r_eb["UseEnergyBudget"]) == pytest.approx(1.0)
    assert float(r1["UseEnergyBudget"]) == pytest.approx(0.0)

    base_power = float(r1["GlobalPower"])
    r1["GlobalPower"] = base_power + 70.0
    r1["H_SV_max_mL"] = 137.5
    assert float(r2["GlobalPower"]) == pytest.approx(base_power)
    assert float(r2["H_SV_max_mL"]) == pytest.approx(110.0)

    r1.simulate(0, 10, 5)
    hr_work = float(r1["HR"])
    assert hr_work != float(r2["HR"])

    r1.resetToOrigin()
    assert float(r1["GlobalPower"]) == pytest.approx(base_power)
    assert float(r1["H_SV_max_mL"]) == pytest.approx(110.0)


def test_disk_cache_roundtrip_and_invalidation(tmp_path, monkeypatch):
    """Editing an .ant file changes the SHA-256 digest and invalidates the snapshot cache."""
    models_copy = tmp_path / "models"
    models_copy.mkdir()
    adapt_src = get_models_dir() / "adaptation.ant"
    adapt_dst = models_copy / "adaptation.ant"
    shutil.copy2(adapt_src, adapt_dst)

    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("WOB_PHYSIO_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("WOB_PHYSIO_NO_CACHE", raising=False)
    clear_model_cache(disk=False)

    h1 = models_content_hash(models_copy, files=("adaptation.ant",))
    r1 = load_adaptation_model(models_dir=str(models_copy), sync_from_muscle=False)
    cached_files = list(cache_dir.glob("adaptation_*.rr"))
    assert len(cached_files) == 1

    # Simulate a fresh process (clear in-memory cache, keep disk cache)
    clear_model_cache(disk=False)
    r2 = load_adaptation_model(models_dir=str(models_copy), sync_from_muscle=False)
    assert float(r2["base_VO2_max"]) == pytest.approx(float(r1["base_VO2_max"]))

    # Mutate adaptation.ant content -> must change digest and miss old snapshot
    adapt_dst.write_text(adapt_dst.read_text(encoding="utf-8") + "\n// cache bust\n", encoding="utf-8")
    h2 = models_content_hash(models_copy, files=("adaptation.ant",))
    assert h2 != h1

    clear_model_cache(disk=False)
    load_adaptation_model(models_dir=str(models_copy), sync_from_muscle=False)
    assert len(list(cache_dir.glob("adaptation_*.rr"))) == 2
