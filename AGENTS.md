# Agent & Contributor Guide (`wob_human_physiology`)

## 1. Scientific Governance Rules

1. **Mechanistic Compression Only:** Never patch `models/*.ant` with non-overlapping threshold switches or unphysical high-order Hill exponents (`^9`, `^14`) to fit individual studies. Every new mechanism must compress across datasets or narrow calibrated predictive CIs.
2. **Acute-First Emergence (`adaptation.ant` Is a Temporary Surrogate, Not the Source of Truth):**
   - Long-timescale adaptations (biogenesis, hypertrophy, detraining, bed-rest atrophy, bone/tendon remodeling) and high-level observables (e.g., $\dot{V}\text{O}_{2\max}$, lactate thresholds, maintained power) should **emerge from driving the acute mechanistic tissue models** (`muscle.ant`, `heart.ant`, `bloodstream.ant`, `bone.ant`, `tendon.ant` in `main.ant`)—including running zero-excitation sessions for disuse/bed-rest decay—rather than living as standalone phenomenological equations in `adaptation.ant`.
   - Anything that exists *only* in `adaptation.ant` is a temporary approximation around a missing acute mechanism. Keep `adaptation.ant` as thin and parameter-light as possible; migrate adaptation dynamics and readouts down into the acute tissue models so high-level longitudinal data directly constrain the core biophysical parameters. In the long-run ideal, `adaptation.ant` shrinks away altogether.
3. **Deliberate Prior Governance:** `models/priors.yaml` holds frozen, model-side population group intervals (`interval_95: [lo, hi]`). Never auto-tune or widen `models/priors.yaml` just to make a failing external literature check pass—surface discrepancies and review deliberately.
4. **Zero Biomechanics / Zero Literature Coupling:** Keep this repository pure physiology (`tellurium`, `numpy`, `scipy`, `pandas`, `pyyaml`, `altair`, `marimo`). 3D MuJoCo twins belong in `wob_sports`; literature paper folders belong in `wob_literature`, orchestrated by `wob_testing_orchestration`. Do not put paper/author-year citations in `models/*.ant`—model comments should stay minimal and strictly explain why a physiological mechanism is legitimate, while empirical literature lives in the validation suite.
5. **Plain-English Equations & Explanations:** When presenting equations or physiological mechanisms to the user, spell out quantities in plain English (or define every symbol inline) instead of relying on unexplained shorthand abbreviations.

## 2. Validation Commands

```bash
pytest
python3 -m marimo check notebooks/index.py notebooks/vo2max_planner.py notebooks/adaptation_priors.py
```
