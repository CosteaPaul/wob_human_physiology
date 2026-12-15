# tests/test_model_linter.py
import os
import re
import tellurium as te

from wob_physio import get_models_dir


def get_all_antimony_files():
    """Helper to grab all .ant files in the models directory."""
    return [str(p) for p in sorted(get_models_dir().glob("*.ant"))]

def test_enforce_annotations_and_naming():
    """
    Scans every .ant file to verify species are explicitly annotated
    with standard database IDs (like ChEBI) to avoid naming drift.
    """
    ant_files = get_all_antimony_files()
    assert len(ant_files) > 0, "No Antimony files found to lint!"

    for file_path in ant_files:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Model comments express physiological mechanisms only; literature citations belong in wob_literature
        for line_no, line in enumerate(content.splitlines(), start=1):
            if "//" in line:
                comment = line.split("//", 1)[1]
                assert not re.search(r"\bet\s+al\.|\b(19|20)\d{2}\b", comment), (
                    f"Linter Error: {os.path.basename(file_path)}:{line_no} contains a literature citation in model comments: {comment.strip()}"
                )

        if "adaptation.ant" in file_path:
            assert "piecewise(" not in content, (
                "Linter Error: adaptation.ant must not contain piecewise() protocol switches!"
            )

        if "main.ant" in file_path:
            continue

        # Ensure that if a 'species' is declared, an 'identity' or ChEBI link follows
        if "species" in content:
            assert "identity" in content or "identifiers.org" in content, \
                f"Linter Error: {os.path.basename(file_path)} defines species but lacks standardization annotations!"


def test_multiresolution_sync_consistency_and_propagation():
    """Verify adaptation.ant standalone fallbacks match main.ant multiscale sync,
    and acute fast-model parameter changes propagate into adaptation.ant."""
    from wob_physio.model import load_adaptation_model, load_global_model
    from wob_physio.multiscale import apply_multiscale_fit, fit_surrogate_from_muscle_cell

    r_synced = load_adaptation_model(sync_from_muscle=True)
    r_standalone = load_adaptation_model(sync_from_muscle=False)

    for key in (
        "theta_cp",
        "rho_periph_o2",
        "aero_to_max_power",
        "f_ros_biogen",
        "k_antiox_quench",
        "Km_ros_scav",
        "M_legs_aero_to_max_power",
        "M_legs_theta_cp",
        "M_legs_theta_lt1",
        "M_legs_k_sig_S",
        "M_legs_k_sig_F",
        "M_legs_int_exp_ampk",
        "M_legs_gamma_mito_dim",
    ):
        assert abs(float(r_synced[key]) - float(r_standalone[key])) < 5e-3, (
            f"Standalone fallback {key}={r_standalone[key]} drifted from multiscale sync {r_synced[key]}"
        )

    # Perturbing acute ODE kinetics (e.g. glycolytic Vmax) and redox parameters propagates into adaptation.ant
    r_fast = load_global_model()
    for pool in ("Slow", "Fast"):
        r_fast[f"M_legs_{pool}_V_gly_max"] = 35.0
        r_fast[f"M_legs_{pool}_f_ros_coact"] = 0.55
    fit_perturbed = fit_surrogate_from_muscle_cell(r_fast=r_fast)
    assert fit_perturbed.theta_cp < float(r_synced["theta_cp"]) - 0.005
    assert abs(fit_perturbed.f_ros_biogen - 0.55) < 1e-9

    apply_multiscale_fit(r_standalone, fit_perturbed)
    assert abs(float(r_standalone["theta_cp"]) - fit_perturbed.theta_cp) < 1e-9
    assert abs(float(r_standalone["f_ros_biogen"]) - 0.55) < 1e-9
