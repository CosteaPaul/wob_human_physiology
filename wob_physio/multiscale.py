"""Micro-to-Macro multi-scale compiler (main.ant / muscle.ant / heart.ant -> adaptation.ant).

Synchronizes shared anatomical, cellular, and cardiorespiratory constants directly
from ``models/main.ant``, and derives the emergent workout landmarks (peak aerobic
power ratio ``aero_to_max_power``, MLSS Critical Power ``theta_cp``, upper Zone 2
glycolytic onset ``theta_lt1``, aerobic intensity exponent ``int_exp_slow``,
and mitochondrial AMP-buffering exponent ``gamma_mito_dim_slow``) from steady-state
fast-timescale simulations.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np

from wob_physio.model import SEGMENTS, get_models_dir, load_global_model


@dataclass
class MultiscaleFit:
    """Shared structural constants & emergent cellular landmarks synced into adaptation.ant."""

    base_Slow_N_mito: float
    base_Fast_N_mito: float
    k_sig_S: Optional[float]
    k_sig_F: Optional[float]
    base_VO2_max: float
    base_HR_rest: float
    rho_periph_o2: float
    f_ros_biogen: float
    k_antiox_quench: float
    Km_ros_scav: float
    Km_ros_hormetic: float
    Q_mito_ceil: float
    segment_alpha_slow: Dict[str, float]
    segment_base_MaxPower: Dict[str, float]
    aero_to_max_power: float
    theta_cp: float
    theta_lt1: float
    int_exp_slow: float
    gamma_mito_dim_slow: float
    diagnostics: Dict[str, float]
    gly_fraction_slope: Optional[float] = None
    peak_ros_excess: Optional[float] = None


_MULTISCALE_CACHE: Dict[Tuple, MultiscaleFit] = {}

_WORKOUT_COLS = (
    "time",
    "total_VO2_flux",
    "B_lactate",
    "M_legs_Slow_S_cell_AMPK",
    "M_legs_Slow_J_ROS_nox2",
    "M_legs_Slow_u_drive",
    "M_legs_Fast_S_cell_AMPK",
    "M_legs_Fast_u_drive",
    "M_legs_Fast_J_ROS_excess",
    "M_legs_Fast_S_cell_q_remodel",
)


def _simulate_cellular_workout(
    r,
    power_w: float,
    base_vo2_max: float = 3.2,
    mito_scale: float = 1.0,
    dur_min: float = 15.0,
) -> Dict[str, float]:
    """Run one workout in main.ant (time unit = minutes) and return steady-state cellular means."""
    r.reset()
    cols = _WORKOUT_COLS
    if r._compressed:
        cols = ("time", "total_VO2_flux", "B_lactate", "M_legs_Whole_S_cell_AMPK",
                "M_legs_Whole_J_ROS_nox2", "M_legs_Whole_u_drive",
                "M_legs_Whole_J_ROS_excess", "M_legs_Whole_S_cell_q_remodel",
                "M_legs_Whole_v_gly")
    r.timeCourseSelections = list(cols)
    r.GlobalPower = float(power_w)
    for k in (
        "M_mito_scale",
        "M_legs_mito_scale",
        "M_lower_back_mito_scale",
        "M_upper_back_mito_scale",
        "M_arms_mito_scale",
    ):
        r[k] = float(mito_scale)
    r.VO2_max_cap = float(base_vo2_max) * (1.0 + 0.35 * (float(mito_scale) - 1.0))

    sim = np.asarray(r.simulate(0.0, dur_min, 121), dtype=float)
    ss = sim[30:, :]
    return {c: float(np.mean(ss[:, i])) for i, c in enumerate(cols)}


def fit_surrogate_from_muscle_cell(models_dir: Optional[str] = None, r_fast=None) -> MultiscaleFit:
    """Derive slow-timescale adaptation parameters and landmarks from fast acute main.ant."""
    r = r_fast if r_fast is not None else load_global_model(models_dir=models_dir)

    base_slow_n = float(r["M_legs_base_Slow_N_mito"])
    base_fast_n = float(r["M_legs_base_Fast_N_mito"])
    k_sig_s = None if r._compressed else float(r["M_legs_k_sig_S"])
    k_sig_f = None if r._compressed else float(r["M_legs_k_sig_F"])
    first = "M_legs_Whole_" if r._compressed else "M_legs_Slow_"
    last = "M_legs_Whole_" if r._compressed else "M_legs_Fast_"

    def mean_signal(row, signal):
        if r._compressed:
            return row[first + signal]
        return 0.5 * row[first + signal] + 0.5 * row[last + signal]
    base_vo2_max = float(r["VO2_max_cap"])
    vo2_somatic_rest = float(r["VO2_somatic_rest"])
    o2_sat_normox = float(r["O2_sat_normox"])
    c_atp_to_vo2 = float(r["c_atp_to_vo2"])
    v_mito_unit = float(r[first + "v_mito_unit"])
    base_hr_rest = float(r["H_HR_rest"])
    f_ros_biogen = float(r[first + "f_ros_coact"])
    k_antiox_quench = float(r[first + "k_antiox_cell"])
    km_cell_scav = float(r[first + "Km_cell_scav"])
    km_ros_hormetic = float(r[first + "Km_ros_hormetic_cell"])
    q_mito_ceil = float(r[first + "Q_mito_ceil_cell"])
    km_sys_lac = float(r["Km_sys_lac"])

    seg_alpha = {seg: float(r[f"M_{seg}_alpha_slow"]) for seg in SEGMENTS}
    seg_power = {seg: float(r[f"M_{seg}_MaxPower"]) for seg in SEGMENTS}
    total_max_power = sum(seg_power.values())

    wb_base_n_mito = sum(
        (seg_power[seg] / max(1.0, total_max_power))
        * (seg_alpha[seg] * base_slow_n + (1.0 - seg_alpha[seg]) * base_fast_n)
        for seg in SEGMENTS
    )
    rho_periph_o2 = (c_atp_to_vo2 * o2_sat_normox * wb_base_n_mito * v_mito_unit) / max(
        0.3, base_vo2_max - vo2_somatic_rest
    )

    # Rest baseline (GlobalPower = 0)
    rest = _simulate_cellular_workout(r, 0.0, base_vo2_max=base_vo2_max, mito_scale=1.0)
    ampk_rest = mean_signal(rest, "S_cell_AMPK")

    # 1. Power sweep to locate VO2peak power and the two lactate landmarks.
    p_grid = np.linspace(90.0, 260.0, 18)
    if r._compressed:
        # Cover the full mechanical range rather than truncating the oxygen plateau.
        p_grid = np.linspace(0.0, total_max_power, 46)
    p_rows = [_simulate_cellular_workout(r, p, base_vo2_max=base_vo2_max, mito_scale=1.0) for p in p_grid]
    vo2_arr = np.array([d["total_VO2_flux"] for d in p_rows])
    lac_arr = np.array([d["B_lactate"] for d in p_rows])
    if r._compressed:
        if lac_arr[0] >= 0.5 * km_sys_lac or max(lac_arr) < km_sys_lac:
            raise ValueError("Compressed power sweep did not bracket lactate landmarks")
        lac_arr = np.maximum.accumulate(lac_arr)
        vo2_arr = np.maximum.accumulate(vo2_arr)
    ros_ex_arr = np.array([d[last + "J_ROS_excess"] for d in p_rows])
    q_rem_arr = np.array([d[last + "S_cell_q_remodel"] for d in p_rows])

    p_vo2max = float(np.interp(0.982 * float(np.max(vo2_arr)), vo2_arr, p_grid))
    aero_to_max_power = p_vo2max / max(1.0, total_max_power)

    p_cp = float(np.interp(km_sys_lac, lac_arr, p_grid))
    theta_cp = p_cp / max(1.0, p_vo2max)

    p_lt1 = float(np.interp(0.50 * km_sys_lac, lac_arr, p_grid))
    theta_lt1 = p_lt1 / max(1.0, p_vo2max)
    gly_fraction_slope = None
    if r._compressed:
        if not 0 < theta_lt1 < theta_cp < 1:
            raise ValueError("Expected LT1 and LT2 below peak aerobic power")
        gly = np.array([row[first + "v_gly"] for row in p_rows]) / r[first + "V_gly_max"]
        start, peak = np.interp([p_lt1, p_vo2max], p_grid, gly)
        gly_fraction_slope = float((peak - start) / (1 - theta_lt1))
        if not np.isfinite(gly_fraction_slope) or gly_fraction_slope <= 0:
            raise ValueError("Expected increasing fractional glycolysis above LT1")

    # 2. Aerobic intensity exponent across [0.40 .. 0.90] * P_VO2max
    x_int = np.array([0.40, 0.50, 0.60, 0.70, 0.78, 0.84, 0.90])
    int_rows = [_simulate_cellular_workout(r, ri * p_vo2max, base_vo2_max=base_vo2_max, mito_scale=1.0) for ri in x_int]
    wm_ampk = np.array([mean_signal(d, "S_cell_AMPK") for d in int_rows])
    wm_nox2 = np.array([d[first + "J_ROS_nox2"] for d in int_rows])
    wm_u = np.array([mean_signal(d, "u_drive") for d in int_rows])
    d_ampk_int = np.maximum(1e-8, wm_ampk - ampk_rest)
    coinc_sig = d_ampk_int * np.maximum(1e-4, wm_nox2)
    int_exp_slow = float(np.polyfit(np.log(x_int), np.log(coinc_sig / np.maximum(1e-4, wm_u)), 1)[0])

    # 3. Sub-CP mitochondrial density buffering sweep across trained range [1.00 .. 2.20] at 0.70 * P_VO2max
    m_grid = np.array([1.00, 1.25, 1.50, 1.80, 2.20])
    m_rows = [_simulate_cellular_workout(r, 0.70 * p_vo2max, base_vo2_max=base_vo2_max, mito_scale=m) for m in m_grid]
    wm_ampk_m = np.array([mean_signal(d, "S_cell_AMPK") for d in m_rows])
    d_ampk_m = np.maximum(1e-8, wm_ampk_m - ampk_rest)
    gamma_mito_dim_slow = float(-np.polyfit(np.log(m_grid), np.log(d_ampk_m), 1)[0])

    # Leave caller-supplied RoadRunner instance clean at mito_scale = 1.0
    if r_fast is not None:
        _simulate_cellular_workout(r, 0.0, base_vo2_max=base_vo2_max, mito_scale=1.0)

    return MultiscaleFit(
        base_Slow_N_mito=base_slow_n,
        base_Fast_N_mito=base_fast_n,
        k_sig_S=k_sig_s,
        k_sig_F=k_sig_f,
        base_VO2_max=base_vo2_max,
        base_HR_rest=base_hr_rest,
        rho_periph_o2=rho_periph_o2,
        f_ros_biogen=f_ros_biogen,
        k_antiox_quench=k_antiox_quench,
        Km_ros_scav=km_cell_scav,
        Km_ros_hormetic=km_ros_hormetic,
        Q_mito_ceil=q_mito_ceil,
        segment_alpha_slow=seg_alpha,
        segment_base_MaxPower=seg_power,
        aero_to_max_power=aero_to_max_power,
        theta_cp=theta_cp,
        theta_lt1=theta_lt1,
        int_exp_slow=int_exp_slow,
        gamma_mito_dim_slow=gamma_mito_dim_slow,
        gly_fraction_slope=gly_fraction_slope,
        peak_ros_excess=float(np.interp(p_vo2max, p_grid, ros_ex_arr)) if r._compressed else None,
        diagnostics={
            "p_vo2max_W": p_vo2max,
            "p_cp_W": p_cp,
            ("max_whole_ros_excess" if r._compressed else "max_fast_ros_excess"): float(np.max(ros_ex_arr)),
            ("max_whole_q_remodel" if r._compressed else "max_fast_q_remodel"): float(np.max(q_rem_arr)),
            "wm_dAMPK_220_over_080": float(d_ampk_m[-1] / max(1e-9, d_ampk_m[0])),
        },
    )


def get_cached_multiscale_fit(models_dir: Optional[str] = None, *, compressed: bool = True) -> MultiscaleFit:
    """Return cached MultiscaleFit keyed by fast-model file timestamps and sizes."""
    mdir = Path(models_dir).resolve() if models_dir is not None else get_models_dir().resolve()
    stat_sig = tuple(
        val
        for fname in ("main.ant", "muscle.ant", "heart.ant", "bloodstream.ant")
        for val in ((mdir / fname).stat().st_mtime_ns, (mdir / fname).stat().st_size)
    )
    key = (str(mdir), compressed, *stat_sig)
    fit = _MULTISCALE_CACHE.get(key)
    if fit is None:
        fit = fit_surrogate_from_muscle_cell(r_fast=load_global_model(str(mdir), compressed=compressed))
        _MULTISCALE_CACHE[key] = fit
    return fit


def apply_multiscale_fit(r_adapt, fit: MultiscaleFit) -> None:
    """Inject structural & cellular-derived parameters from main.ant into adaptation.ant."""
    kv = {
        "base_VO2_max": fit.base_VO2_max,
        "HR_rest": fit.base_HR_rest,
        "HR_rest_basal": fit.base_HR_rest,
        "theta_cp": fit.theta_cp,
        "rho_periph_o2": fit.rho_periph_o2,
        "aero_to_max_power": fit.aero_to_max_power,
        "int_exp_central": fit.int_exp_slow,
        "f_ros_biogen": fit.f_ros_biogen,
        "k_antiox_quench": fit.k_antiox_quench,
        "Km_ros_scav": fit.Km_ros_scav,
    }
    for seg in SEGMENTS:
        kv[f"M_{seg}_alpha_slow"] = fit.segment_alpha_slow[seg]
        kv[f"M_{seg}_base_MaxPower"] = fit.segment_base_MaxPower[seg]
        kv[f"M_{seg}_base_Slow_N_mito"] = fit.base_Slow_N_mito
        kv[f"M_{seg}_base_Fast_N_mito"] = fit.base_Fast_N_mito
        if fit.k_sig_S is not None and fit.k_sig_F is not None:
            kv[f"M_{seg}_k_sig_S"] = fit.k_sig_S
            kv[f"M_{seg}_k_sig_F"] = fit.k_sig_F
        kv[f"M_{seg}_rho_periph_o2"] = fit.rho_periph_o2
        kv[f"M_{seg}_aero_to_max_power"] = fit.aero_to_max_power
        kv[f"M_{seg}_theta_cp"] = fit.theta_cp
        kv[f"M_{seg}_theta_lt1"] = fit.theta_lt1
        if fit.gly_fraction_slope is not None:
            kv[f"M_{seg}_gly_fraction_slope"] = fit.gly_fraction_slope
        if fit.peak_ros_excess is not None:
            kv[f"M_{seg}_peak_ros_excess"] = fit.peak_ros_excess
        kv[f"M_{seg}_int_exp_ampk"] = fit.int_exp_slow
        kv[f"M_{seg}_gamma_mito_dim"] = fit.gamma_mito_dim_slow
        kv[f"M_{seg}_Km_ros_hormetic"] = fit.Km_ros_hormetic
        kv[f"M_{seg}_Q_mito_ceil"] = fit.Q_mito_ceil
        kv[f"M_{seg}_Km_ros_scav"] = fit.Km_ros_scav
    r_adapt.setValues(list(kv.keys()), [float(v) for v in kv.values()])


if __name__ == "__main__":
    fit = fit_surrogate_from_muscle_cell()
    print("=== Micro (main.ant / muscle.ant) -> Macro (adaptation.ant) Synced Parameters ===")
    print(f"  aero_to_max_power   : {fit.aero_to_max_power:.4f}")
    print(f"  theta_cp (MLSS)     : {fit.theta_cp:.4f}")
    print(f"  theta_lt1 (LT1+)    : {fit.theta_lt1:.4f}")
    print(f"  int_exp_slow        : {fit.int_exp_slow:.4f}")
    print(f"  gamma_mito_dim_slow : {fit.gamma_mito_dim_slow:.4f}")
    print(f"  f_ros_biogen        : {fit.f_ros_biogen:.4f}")
    print(f"  k_antiox_quench     : {fit.k_antiox_quench:.4f}")
    print(f"  diagnostics         : {fit.diagnostics}")

