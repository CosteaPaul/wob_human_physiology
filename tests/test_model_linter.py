# tests/test_model_linter.py
import os
import glob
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
        # Skip the main integration file if it only contains imports and wiring
        if "main.ant" in file_path:
            continue
            
        with open(file_path, 'r') as f:
            content = f.read()
            
        # 1. Simple text-based lint check
        # Ensure that if a 'species' is declared, an 'identity' or ChEBI link follows
        if "species" in content:
            assert "identity" in content or "identifiers.org" in content, \
                f"Linter Error: {os.path.basename(file_path)} defines species but lacks standardization annotations!"
