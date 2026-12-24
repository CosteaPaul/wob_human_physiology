"""Model-side physiological parameter priors & group-interval resolver.

Loads standalone group priors and 95% reference intervals from ``models/priors.yaml``
with **zero runtime dependency on ``literature/``**:
1. ``models/priors.yaml`` defines per-group ``(sex, fitness_z)`` distributions and
   explicit 95% reference intervals ``interval_95: [lo, hi]`` (no subjective cohort labels).
2. Continuous biological priors (``VO2max_rel``, ``VO2max_abs``, ``body_mass_kg``,
   ``body_fat_pct``, ``lean_mass_kg``, ``lbm_legs_kg``, ``HR_max``, ``HR_50W``, etc.)
   are computed continuously from ``(sex, age_yr/age_range, fitness_z/fitness_quantile,
   body_mass_kg)`` via ``wob_physio.acute``.
3. Unmeasured (``null``) athlete fields marginalize over matching leaf groups via the
   Law of Total Variance (or fall back hierarchically when a specific cell is absent).
4. Literature validation suites load and test these standalone model priors against
   published empirical cohorts rather than the model scanning ``literature/``.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import math
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
PRIORS_ARTIFACT_PATH = ROOT_DIR / "models" / "priors.yaml"
_Z95 = float(norm.ppf(0.975))

_MODEL_PRIORS_CACHE: Dict[Tuple[str, int], Dict[str, List["PooledPrior"]]] = {}
_RESOLVED_PRIOR_CACHE: Dict[Tuple[str, int, str, Optional[str], Optional[str], Optional[str]], Optional["PooledPrior"]] = {}

QUALITY_WEIGHTS: Dict[str, float] = {
    "standard": 1.0,
    "low": 0.25,
    "trash": 0.0,
}


def _z_to_key(z: Optional[float]) -> Optional[str]:
    if z is None:
        return None
    if isinstance(z, str):
        if z.strip().lower() == "all":
            return None
        z = float(z)
    return f"{round(float(z)):+.0f}" if abs(float(z) - round(float(z))) < 1e-6 else f"{float(z):+.1f}"


def _resolve_target_z(
    fitness_z: Optional[float] = None,
    fitness_quantile: Optional[float] = None,
) -> Optional[float]:
    if fitness_z is not None:
        return float(fitness_z)
    if fitness_quantile is not None:
        return float(norm.ppf(np.clip(float(fitness_quantile), 1e-4, 1.0 - 1e-4)))
    return None


@dataclass(frozen=True)
class Observation:
    """In-memory reported (mean, sd, n) cohort observation for meta-analysis helpers."""

    paper_id: str
    param: str
    unit: str
    mean: float
    sd: float
    n: int
    sex: str = "all"
    age_range: Optional[Tuple[float, float]] = None
    fitness_z: Optional[float] = None
    condition: Optional[str] = None
    quality: str = "standard"

    @property
    def quality_weight(self) -> float:
        return QUALITY_WEIGHTS.get(self.quality, 1.0)


@dataclass
class PooledPrior:
    """Model group prior (with 95% reference interval) for a parameter in a stratum."""

    param: str
    unit: str
    stratum_label: str
    mean: float
    sd_individual: float
    se_mean: float = 0.0
    tau2: float = 0.0
    i2_pct: float = 0.0
    n_studies: int = 1
    n_total: int = 1
    sources: List[Dict[str, Any]] = field(default_factory=list)
    interval_95: Optional[Tuple[float, float]] = None

    def __post_init__(self) -> None:
        if self.interval_95 is None:
            lo = float(self.mean - _Z95 * self.sd_individual)
            hi = float(self.mean + _Z95 * self.sd_individual)
            self.interval_95 = (lo, hi)
        else:
            self.interval_95 = (float(self.interval_95[0]), float(self.interval_95[1]))

    @property
    def ci95_lo(self) -> float:
        return float(self.interval_95[0])

    @property
    def ci95_hi(self) -> float:
        return float(self.interval_95[1])


GroupPrior = PooledPrior


@dataclass
class MixturePrior:
    """Equal-weight Gaussian mixture over highest-resolution leaf strata.

    Only the finest-resolution cells ``(sex, fitness_cohort)`` pool raw
    literature studies. When attributes are missing, this mixture samples uniformly
    across all matching leaf distributions so coarse priors are never biased by
    uneven study counts across cells.
    """

    param: str
    unit: str
    stratum_label: str
    leaf_priors: List[PooledPrior]
    mean: float
    sd_individual: float
    ci95_lo: float
    ci95_hi: float

    def pdf(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        acc = np.zeros_like(x_arr, dtype=float)
        for lp in self.leaf_priors:
            acc += norm.pdf(x_arr, loc=lp.mean, scale=max(lp.sd_individual, 1e-9))
        return acc / max(1, len(self.leaf_priors))

    def cdf(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        acc = np.zeros_like(x_arr, dtype=float)
        for lp in self.leaf_priors:
            acc += norm.cdf(x_arr, loc=lp.mean, scale=max(lp.sd_individual, 1e-9))
        return acc / max(1, len(self.leaf_priors))

    @property
    def interval_95(self) -> Tuple[float, float]:
        return (float(self.ci95_lo), float(self.ci95_hi))

    def quantile(self, q: float) -> float:
        lo_b = min(lp.mean - 7.0 * max(lp.sd_individual, 1e-6) for lp in self.leaf_priors)
        hi_b = max(lp.mean + 7.0 * max(lp.sd_individual, 1e-6) for lp in self.leaf_priors)
        return float(brentq(lambda x: float(self.cdf(np.array([x]))[0]) - q, lo_b, hi_b))

    def sample(self, n: int = 1000, seed: int = 42) -> np.ndarray:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(self.leaf_priors), size=n)
        means = np.array([self.leaf_priors[i].mean for i in idx], dtype=float)
        sds = np.array([max(self.leaf_priors[i].sd_individual, 1e-9) for i in idx], dtype=float)
        return rng.normal(loc=means, scale=sds)


def pool_observations(
    obs_list: Sequence[Observation],
    stratum_label: str = "pooled",
) -> PooledPrior:
    """Pool observations via DerSimonian-Laird random-effects meta-analysis.

    Returns both the pooled mean and the individual-level predictive SD:
        sd_individual = sqrt(weighted_within_study_var + tau^2)
    """
    valid = [o for o in obs_list if o.quality_weight > 0.0 and o.n > 0 and o.sd >= 0.0]
    if not valid:
        raise ValueError("Cannot pool empty or zero-weight observation list.")

    param = valid[0].param
    unit = valid[0].unit

    if len(valid) == 1:
        o = valid[0]
        se = o.sd / math.sqrt(o.n)
        return PooledPrior(
            param=param,
            unit=unit,
            stratum_label=stratum_label,
            mean=o.mean,
            sd_individual=o.sd,
            se_mean=se,
            tau2=0.0,
            i2_pct=0.0,
            n_studies=1,
            n_total=o.n,
            sources=[{
                "paper_id": o.paper_id,
                "mean": o.mean,
                "sd": o.sd,
                "n": o.n,
                "z_score": 0.0,
                "weight": 1.0,
            }],
        )

    # Effective sampling variance of each study's mean (downweighted by quality_weight)
    v_eff = [max(1e-12, (o.sd ** 2) / (o.n * o.quality_weight)) for o in valid]
    w0 = [1.0 / v for v in v_eff]
    sum_w0 = sum(w0)
    mu0 = sum(w * o.mean for w, o in zip(w0, valid)) / sum_w0

    q_stat = sum(w * ((o.mean - mu0) ** 2) for w, o in zip(w0, valid))
    df = len(valid) - 1
    if q_stat > df:
        c_denom = sum_w0 - sum(w ** 2 for w in w0) / sum_w0
        tau2 = (q_stat - df) / max(1e-12, c_denom)
        i2_pct = max(0.0, (q_stat - df) / q_stat) * 100.0
    else:
        tau2 = 0.0
        i2_pct = 0.0

    w_re = [1.0 / (v + tau2) for v in v_eff]
    sum_w_re = sum(w_re)
    mu_re = sum(w * o.mean for w, o in zip(w_re, valid)) / sum_w_re
    se_re = 1.0 / math.sqrt(sum_w_re)

    # Pooled within-study individual variance + between-study tau^2
    num_var = sum(max(1, o.n - 1) * o.quality_weight * (o.sd ** 2) for o in valid)
    den_var = sum(max(1, o.n - 1) * o.quality_weight for o in valid)
    within_var = num_var / max(1e-12, den_var)
    sd_ind = math.sqrt(within_var + tau2)

    sources = []
    for o, v, w in zip(valid, v_eff, w_re):
        z = (o.mean - mu_re) / math.sqrt(v + tau2)
        sources.append({
            "paper_id": o.paper_id,
            "mean": o.mean,
            "sd": o.sd,
            "n": o.n,
            "z_score": round(z, 3),
            "weight": round(w / sum_w_re, 4),
        })

    return PooledPrior(
        param=param,
        unit=unit,
        stratum_label=stratum_label,
        mean=mu_re,
        sd_individual=sd_ind,
        se_mean=se_re,
        tau2=tau2,
        i2_pct=i2_pct,
        n_studies=len(valid),
        n_total=sum(o.n for o in valid),
        sources=sources,
    )


def _age_matches(
    obs: Observation,
    age_yr: Optional[float],
    age_range: Optional[Tuple[float, float]] = None,
) -> bool:
    if age_yr is None and age_range is None:
        return True
    if obs.age_range is None:
        return False
    lo, hi = obs.age_range
    if age_yr is not None:
        return lo <= age_yr <= hi
    r_lo, r_hi = float(age_range[0]), float(age_range[1])
    return lo <= r_hi and r_lo <= hi


def _parse_leaf_tags(stratum_label: str) -> Dict[str, str]:
    return dict(kv.split("=", 1) for kv in stratum_label.split(", ") if "=" in kv)


def _z_matches(leaf_z_str: Optional[str], target_z: Optional[float]) -> bool:
    if target_z is None:
        return True
    if leaf_z_str is None or leaf_z_str == "all":
        return True
    try:
        return abs(float(leaf_z_str) - float(target_z)) <= 0.501
    except ValueError:
        return False


def _combine_leaves_as_prior(
    param: str,
    matched: Sequence[PooledPrior],
    stratum_label: str,
) -> PooledPrior:
    if len(matched) == 1:
        lp = matched[0]
        return PooledPrior(
            param=lp.param,
            unit=lp.unit,
            stratum_label=lp.stratum_label,
            mean=lp.mean,
            sd_individual=lp.sd_individual,
            n_studies=1,
            n_total=1,
            interval_95=lp.interval_95,
        )

    mu_mix = float(np.mean([lp.mean for lp in matched]))
    within_var = float(np.mean([lp.sd_individual ** 2 for lp in matched]))
    between_var = float(np.mean([(lp.mean - mu_mix) ** 2 for lp in matched]))
    sd_mix = float(np.sqrt(within_var + between_var))
    mix = MixturePrior(
        param=param,
        unit=matched[0].unit,
        stratum_label=stratum_label,
        leaf_priors=list(matched),
        mean=mu_mix,
        sd_individual=sd_mix,
        ci95_lo=0.0,
        ci95_hi=0.0,
    )
    lo95 = mix.quantile(0.025)
    hi95 = mix.quantile(0.975)
    return PooledPrior(
        param=param,
        unit=matched[0].unit,
        stratum_label=stratum_label,
        mean=mu_mix,
        sd_individual=sd_mix,
        n_studies=len(matched),
        n_total=len(matched),
        interval_95=(lo95, hi95),
    )


def _resolve_derived_fiber_csa(
    sex: Optional[str],
    fitness_z: Optional[float],
    priors_path: Path,
    n_mc: int = 4000,
    seed: int = 42,
) -> Optional[PooledPrior]:
    """Forward-compose mean VL fiber CSA from primitive alpha_slow_vl, csa_mhc1_um2, and csa_mhc2_um2."""
    p_alpha = resolve_prior("alpha_slow_vl", sex=sex, fitness_z=fitness_z, priors_path=priors_path)
    p_c1 = resolve_prior("csa_mhc1_um2", sex=sex, fitness_z=fitness_z, priors_path=priors_path)
    p_c2 = resolve_prior("csa_mhc2_um2", sex=sex, fitness_z=fitness_z, priors_path=priors_path)
    if p_alpha is None or p_c1 is None or p_c2 is None:
        return None

    rng = np.random.default_rng(seed)
    # Within-subject Type I / Type II fiber CSA correlation (r ~ 0.5) preserves realistic individual spread
    z1 = rng.standard_normal(n_mc)
    z2 = 0.5 * z1 + math.sqrt(1.0 - 0.5 ** 2) * rng.standard_normal(n_mc)
    c1 = np.clip(p_c1.mean + p_c1.sd_individual * z1, 1000.0, 14000.0)
    c2 = np.clip(p_c2.mean + p_c2.sd_individual * z2, 1000.0, 16000.0)
    alpha = np.clip(rng.normal(p_alpha.mean, p_alpha.sd_individual, size=n_mc), 0.05, 0.95)

    vals = alpha * c1 + (1.0 - alpha) * c2
    mean = float(np.mean(vals))
    sd_ind = float(np.std(vals))
    lo = max(0.0, float(np.quantile(vals, 0.025)))
    hi = float(np.quantile(vals, 0.975))
    z_lbl = f"{fitness_z:+.1f}" if fitness_z is not None else "all"
    return PooledPrior(
        param="fiber_csa_um2",
        unit="um^2",
        stratum_label=f"derived(sex={sex or 'all'}, z={z_lbl})",
        mean=mean,
        sd_individual=sd_ind,
        n_studies=max(p_alpha.n_studies, p_c1.n_studies, p_c2.n_studies),
        n_total=max(p_alpha.n_total, p_c1.n_total, p_c2.n_total),
        interval_95=(lo, hi),
    )


def resolve_prior(
    param: str,
    sex: Optional[str] = None,
    age_yr: Optional[float] = None,
    condition: Optional[str] = None,
    observations: Optional[Sequence[Observation]] = None,
    age_range: Optional[Tuple[float, float]] = None,
    body_mass_kg: Optional[float] = None,
    fitness_z: Optional[float] = None,
    fitness_quantile: Optional[float] = None,
    priors_path: Path = PRIORS_ARTIFACT_PATH,
) -> Optional[PooledPrior]:
    """Resolve a model group prior from continuous biological priors or ``models/priors.yaml``.

    Conditioned purely on objective quantities ``(sex, age_yr/age_range, fitness_z/fitness_quantile,
    body_mass_kg)`` with zero subjective cohort strings and zero ``literature/`` dependency.
    """
    q_z = _resolve_target_z(fitness_z=fitness_z, fitness_quantile=fitness_quantile)

    if observations is None:
        if priors_path == PRIORS_ARTIFACT_PATH:
            from wob_physio.acute import DERIVED_BIOLOGICAL_PRIORS, resolve_derived_prior

            if param in DERIVED_BIOLOGICAL_PRIORS:
                q_sex = None if sex in (None, "all") else sex
                if age_yr is not None:
                    age_key = f"yr={float(age_yr):.2f}"
                elif age_range is not None:
                    age_key = f"rng={float(age_range[0]):.2f}-{float(age_range[1]):.2f}"
                else:
                    age_key = "all"
                mass_key = f"m={float(body_mass_kg):.2f}" if body_mass_kg is not None else "m=all"
                z_key = f"z={q_z:.3f}" if q_z is not None else "z=all"
                ckey = ("__bio__", 0, param, q_sex, f"{age_key}|{mass_key}", z_key)
                if ckey in _RESOLVED_PRIOR_CACHE:
                    return _RESOLVED_PRIOR_CACHE[ckey]
                prior = resolve_derived_prior(
                    param,
                    sex=q_sex or "all",
                    age_yr=age_yr,
                    age_range=age_range,
                    body_mass_kg=body_mass_kg,
                    fitness_z=q_z,
                )
                _RESOLVED_PRIOR_CACHE[ckey] = prior
                return prior

        if not priors_path.exists():
            return None
        resolved_path = priors_path.resolve()
        mtime_ns = resolved_path.stat().st_mtime_ns
        q_sex = None if sex in (None, "all") else sex
        z_key = f"{q_z:.2f}" if q_z is not None else None
        ckey = (str(resolved_path), mtime_ns, param, q_sex, None, z_key)
        if ckey in _RESOLVED_PRIOR_CACHE:
            return _RESOLVED_PRIOR_CACHE[ckey]

        if param == "fiber_csa_um2":
            derived_csa = _resolve_derived_fiber_csa(q_sex, q_z, priors_path=priors_path)
            if derived_csa is not None:
                _RESOLVED_PRIOR_CACHE[ckey] = derived_csa
                return derived_csa

        leaves = build_leaf_priors(param, priors_path=priors_path)
        if not leaves:
            _RESOLVED_PRIOR_CACHE[ckey] = None
            return None

        def _filter(s_req: Optional[str], z_req: Optional[float]) -> List[PooledPrior]:
            out: List[PooledPrior] = []
            for lp in leaves:
                tags = _parse_leaf_tags(lp.stratum_label)
                if s_req is not None and tags.get("sex") not in (s_req, "all"):
                    continue
                if z_req is not None and not _z_matches(tags.get("z"), z_req):
                    continue
                out.append(lp)
            return out

        z_lbl = f"{q_z:+.1f}" if q_z is not None else "all"
        specs: List[Tuple[str, Optional[str], Optional[float]]] = [
            (f"sex={q_sex or 'all'}, z={z_lbl}", q_sex, q_z),
        ]
        if q_sex:
            specs.append((f"sex={q_sex}", q_sex, None))
        if q_z is not None:
            specs.append((f"z={z_lbl}", None, q_z))
        specs.append(("all_groups", None, None))

        for label, s_r, z_r in specs:
            matched = _filter(s_r, z_r)
            if matched:
                res_pr = _combine_leaves_as_prior(param, matched, stratum_label=label)
                _RESOLVED_PRIOR_CACHE[ckey] = res_pr
                return res_pr
        _RESOLVED_PRIOR_CACHE[ckey] = None
        return None

    pool = [o for o in observations if o.param == param and o.quality_weight > 0.0]
    if condition is not None:
        cond_pool = [o for o in pool if o.condition == condition]
        if cond_pool:
            pool = cond_pool
    if not pool:
        return None

    has_age = (age_yr is not None) or (age_range is not None)
    if age_yr is not None:
        age_lbl = f"{age_yr:g}"
    elif age_range is not None:
        age_lbl = f"{float(age_range[0]):g}-{float(age_range[1]):g}"
    else:
        age_lbl = ""
    has_z = q_z is not None
    z_lbl = f"{q_z:+.1f}" if has_z else ""

    def _obs_z_match(o: Observation) -> bool:
        return o.fitness_z is not None and abs(float(o.fitness_z) - float(q_z)) <= 0.501

    tiers: List[Tuple[str, List[Observation]]] = []
    if sex and has_age and has_z:
        tiers.append((
            f"sex={sex}, age={age_lbl}, z={z_lbl}",
            [o for o in pool if o.sex == sex and _age_matches(o, age_yr, age_range) and _obs_z_match(o)],
        ))
    if sex and has_z:
        tiers.append((
            f"sex={sex}, z={z_lbl}",
            [o for o in pool if o.sex == sex and o.age_range is None and _obs_z_match(o)]
            or [o for o in pool if o.sex == sex and _obs_z_match(o)],
        ))
    if sex and has_age:
        tiers.append((
            f"sex={sex}, age={age_lbl}",
            [o for o in pool if o.sex == sex and _age_matches(o, age_yr, age_range)],
        ))
    if sex:
        tiers.append((
            f"sex={sex}",
            [o for o in pool if o.sex == sex and o.age_range is None]
            or [o for o in pool if o.sex == sex],
        ))
    if sex and has_age and has_z:
        tiers.append((
            f"sex=all, age={age_lbl}, z={z_lbl}",
            [o for o in pool if o.sex == "all" and _age_matches(o, age_yr, age_range) and _obs_z_match(o)],
        ))
    if sex and has_z:
        tiers.append((
            f"sex=all, z={z_lbl}",
            [o for o in pool if o.sex == "all" and _obs_z_match(o)],
        ))
    if sex:
        tiers.append((
            "sex=all",
            [o for o in pool if o.sex == "all"],
        ))
    if has_age and has_z:
        tiers.append((
            f"age={age_lbl}, z={z_lbl}",
            [o for o in pool if _age_matches(o, age_yr, age_range) and _obs_z_match(o)],
        ))
    if has_z:
        tiers.append((
            f"z={z_lbl}",
            [o for o in pool if _obs_z_match(o)],
        ))
    if has_age:
        tiers.append((
            f"age={age_lbl}",
            [o for o in pool if _age_matches(o, age_yr, age_range)],
        ))
    tiers.append(("all_available", pool))

    for label, matched_obs in tiers:
        if matched_obs:
            return pool_observations(matched_obs, stratum_label=label)
    return None


def load_model_priors(path: Path = PRIORS_ARTIFACT_PATH) -> Dict[str, List[PooledPrior]]:
    """Load versioned model group priors & 95% intervals from ``models/priors.yaml``."""
    resolved_path = path.resolve()
    mtime_ns = resolved_path.stat().st_mtime_ns
    cache_key = (str(resolved_path), mtime_ns)
    if cache_key in _MODEL_PRIORS_CACHE:
        return _MODEL_PRIORS_CACHE[cache_key]

    with open(resolved_path, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}

    out: Dict[str, List[PooledPrior]] = {}
    for param, pblock in (doc.get("parameters") or {}).items():
        unit = str(pblock.get("unit", ""))
        leaves: List[PooledPrior] = []
        for row in pblock.get("leaf_priors") or []:
            z_raw = row.get("fitness_z", "all")
            z_str = "all" if z_raw in (None, "all") else f"{float(z_raw):+.1f}"
            label = f"sex={row['sex']}, z={z_str}"
            iv = row.get("interval_95")
            iv_tuple = (float(iv[0]), float(iv[1])) if iv is not None else None
            if "mean" in row and ("sd" in row or "sd_individual" in row):
                mean_v = float(row["mean"])
                sd_v = float(row.get("sd", row.get("sd_individual", 0.0)))
            elif iv_tuple is not None:
                mean_v = 0.5 * (iv_tuple[0] + iv_tuple[1])
                sd_v = (iv_tuple[1] - iv_tuple[0]) / (2.0 * _Z95)
            else:
                raise ValueError(f"Group prior for {param} ({label}) must define mean/sd or interval_95.")
            leaves.append(
                PooledPrior(
                    param=param,
                    unit=unit,
                    stratum_label=label,
                    mean=mean_v,
                    sd_individual=sd_v,
                    se_mean=0.0,
                    tau2=0.0,
                    i2_pct=0.0,
                    n_studies=1,
                    n_total=1,
                    sources=[],
                    interval_95=iv_tuple,
                )
            )
        out[param] = leaves

    _MODEL_PRIORS_CACHE[cache_key] = out
    return out


def build_leaf_priors(
    param: str,
    observations: Optional[Sequence[Observation]] = None,
    priors_path: Path = PRIORS_ARTIFACT_PATH,
) -> List[PooledPrior]:
    """Return leaf group priors at ``(sex, fitness_z)`` resolution.

    Loads directly from ``models/priors.yaml`` unless an explicit ``observations``
    sequence is passed for in-memory meta-analytic pooling.
    """
    if observations is None:
        if priors_path == PRIORS_ARTIFACT_PATH:
            from wob_physio.acute import DERIVED_BIOLOGICAL_PRIORS, resolve_derived_prior

            if param in DERIVED_BIOLOGICAL_PRIORS:
                synth: List[PooledPrior] = []
                for sx in ("F", "M"):
                    for z_v in (-1.0, 0.0, 1.0, 2.0, 3.0):
                        dp = resolve_derived_prior(param, sex=sx, fitness_z=z_v)
                        synth.append(
                            PooledPrior(
                                param=dp.param,
                                unit=dp.unit,
                                stratum_label=f"sex={sx}, z={z_v:+.1f}",
                                mean=dp.mean,
                                sd_individual=dp.sd_individual,
                                n_studies=1,
                                n_total=1,
                                interval_95=dp.interval_95,
                            )
                        )
                return synth
        if not priors_path.exists():
            return []
        compiled = load_model_priors(priors_path)
        return compiled.get(param, [])

    pool = [o for o in observations if o.param == param and o.quality_weight > 0.0]
    if not pool:
        return []

    def _norm_sex(s: str) -> str:
        sl = str(s).strip().lower()
        if sl in ("m", "male"):
            return "M"
        if sl in ("f", "female"):
            return "F"
        return "all"

    buckets: Dict[Tuple[str, str], List[Observation]] = {}
    for o in pool:
        z_str = "all" if o.fitness_z is None else f"{round(float(o.fitness_z)):+.1f}"
        key = (_norm_sex(o.sex), z_str)
        buckets.setdefault(key, []).append(o)

    # Prefer sex-specific cells; keep sex='all' only when neither M nor F exists for z band
    sex_specific_z = {zk for (sx, zk) in buckets if sx in ("M", "F")}
    leaves: List[PooledPrior] = []
    for (sx, zk), obs_list in sorted(buckets.items()):
        if sx == "all" and zk in sex_specific_z:
            continue
        leaves.append(pool_observations(obs_list, stratum_label=f"sex={sx}, z={zk}"))
    return leaves


def resolve_mixture_prior(
    param: str,
    sex: Optional[str] = None,
    fitness_z: Optional[float] = None,
    fitness_quantile: Optional[float] = None,
    observations: Optional[Sequence[Observation]] = None,
    n_mc: int = 8000,
    seed: int = 42,
    priors_path: Path = PRIORS_ARTIFACT_PATH,
) -> Optional[MixturePrior]:
    """Resolve a prior as an equal-weight mixture over all highest-resolution leaf
    distributions matching the known attributes ``(sex, fitness_z/fitness_quantile)``.
    """
    leaves = build_leaf_priors(param, observations=observations, priors_path=priors_path)
    if not leaves:
        return None

    q_sex = None if sex in (None, "all") else sex
    q_z = _resolve_target_z(fitness_z=fitness_z, fitness_quantile=fitness_quantile)

    matched: List[PooledPrior] = []
    for lp in leaves:
        parts = _parse_leaf_tags(lp.stratum_label)
        if q_sex is not None and parts.get("sex") not in (q_sex, "all"):
            continue
        if q_z is not None and not _z_matches(parts.get("z"), q_z):
            continue
        matched.append(lp)

    if not matched:
        return None

    # Exact mixture mean and Law-of-Total-Variance SD
    mu_mix = float(np.mean([lp.mean for lp in matched]))
    within_var = float(np.mean([lp.sd_individual ** 2 for lp in matched]))
    between_var = float(np.mean([(lp.mean - mu_mix) ** 2 for lp in matched]))
    sd_mix = float(np.sqrt(within_var + between_var))

    tmp = MixturePrior(
        param=param,
        unit=matched[0].unit,
        stratum_label=f"mixture({len(matched)} cells)",
        leaf_priors=matched,
        mean=mu_mix,
        sd_individual=sd_mix,
        ci95_lo=0.0,
        ci95_hi=0.0,
    )
    if len(matched) == 1:
        tmp.ci95_lo, tmp.ci95_hi = matched[0].interval_95
    else:
        tmp.ci95_lo = tmp.quantile(0.025)
        tmp.ci95_hi = tmp.quantile(0.975)
    return tmp


def resolve_athlete_priors(
    athlete: Any,
    params: Sequence[str],
    observations: Optional[Sequence[Observation]] = None,
    priors_path: Path = PRIORS_ARTIFACT_PATH,
) -> Dict[str, Dict[str, Any]]:
    """Resolve measured values or narrowed model group priors for an athlete profile or dict."""
    get = athlete.get if isinstance(athlete, dict) else lambda k, d=None: getattr(athlete, k, d)
    sex = get("sex")
    age_yr = get("age_yr")
    fitness_z = get("fitness_z")
    fitness_quantile = get("fitness_quantile")
    body_mass_kg = get("body_mass_kg")
    if body_mass_kg is None:
        body_mass_kg = get("mass_kg")

    resolved: Dict[str, Dict[str, Any]] = {}
    for p in params:
        val = get(p)
        if val is not None:
            fval = float(val)
            resolved[p] = {
                "value": fval,
                "sd": 0.0,
                "interval_95": [fval, fval],
                "source": "measured",
                "stratum": "individual",
            }
        else:
            prior = resolve_prior(
                p,
                sex=sex,
                age_yr=age_yr,
                fitness_z=fitness_z,
                fitness_quantile=fitness_quantile,
                body_mass_kg=body_mass_kg,
                observations=observations,
                priors_path=priors_path,
            )
            if prior is None:
                resolved[p] = {"value": None, "sd": None, "interval_95": None, "source": "unavailable", "stratum": None}
            else:
                resolved[p] = {
                    "value": prior.mean,
                    "sd": prior.sd_individual,
                    "interval_95": [prior.ci95_lo, prior.ci95_hi],
                    "source": "model_prior",
                    "stratum": prior.stratum_label,
                    "n_studies": prior.n_studies,
                    "n_total": prior.n_total,
                    "i2_pct": prior.i2_pct,
                }
    return resolved


def condition_fick_prior(*args, **kwargs):
    """Re-export of :func:`wob_physio.acute.condition_fick_prior`."""
    from wob_physio.acute import condition_fick_prior as _cond
    return _cond(*args, **kwargs)
