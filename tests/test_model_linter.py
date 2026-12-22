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

        if "main.ant" in file_path:
            continue

        # Ensure that if a 'species' is declared, an 'identity' or ChEBI link follows
        if "species" in content:
            assert "identity" in content or "identifiers.org" in content, \
                f"Linter Error: {os.path.basename(file_path)} defines species but lacks standardization annotations!"

    assert not (get_models_dir() / "adaptation.ant").exists(), (
        "Legacy models/adaptation.ant should not be re-introduced; all physiology belongs in main.ant."
    )
