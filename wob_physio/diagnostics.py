"""Read-only exercise and redox diagnostics: python -m wob_physio.diagnostics."""

import pandas as pd

from wob_physio.model import load_adaptation_model, muscle_pools
from wob_physio.session import integrate_session, load_session_model
from wob_physio.training import (
    TrainingPhase, TrainingProgram, _prepare_session, simulate_training_program,
)


_CELL_OUTPUTS = (
    "u_drive", "activation", "J_ATPase", "J_basal", "J_myosin", "ADP", "Pi", "PCr", "J_SERCA", "J_pump_ATP",
    "J_Ca_release", "Ca", "Ca_bound", "j_mito", "ETC_sat",
    "J_ROS_etc", "J_ROS_scav_cap", "S_cell_AMPK",
)


def _leg_energy_budget(model, end, leg_watts: float) -> dict[str, float]:
    """Necessary cell water at 100% conversion, not a prediction of achieved power."""
    slow = model["M_legs_alpha_slow"]
    total = contractile = 0.0
    weights = (("Whole", 1.0),) if model._compressed else (("Slow", slow), ("Fast", 1 - slow))
    for pool, fraction in weights:
        prefix = f"M_legs_{pool}_"
        total += fraction * (end[prefix + "J_ATPase"] + end[prefix + "J_pump_ATP"])
        contractile += fraction * end[prefix + "J_myosin"]
    # 55 kJ/mol = 55 J/mmol; legacy nonbasal ATP includes unresolved pump cost.
    demand_mmol_min = leg_watts * 60 / model["ATP_J_per_mmol"]
    return {
        "leg_atp_end_mM_min": total,
        "leg_water_min_all_atp_l": demand_mmol_min / total,
        "leg_water_min_contractile_l": demand_mmol_min / contractile if leg_watts else 0.0,
        # STPD litres per mmol O2, with two oxygen atoms per molecule.
        "whole_water_at_po_1_4_l": model["c_atp_to_vo2"] * 2 * 1.4 / 0.022414,
        "whole_water_at_po_2_5_l": model["c_atp_to_vo2"] * 2 * 2.5 / 0.022414,
    }


def diagnostic_battery(cohort: str = "recreationally_active", modality: str = "cycling",
                       *, measured_serca: bool = False,
                       reduced_activation: bool | None = None,
                       energy_budget: bool = False, compressed: bool = True,
                       reference_watts: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Independent bouts at fractions of the same fixed modality reference power.

    Return pool summaries and a seven-day comparison at fixed watts. The 4x8
    protocol uses two minutes unloaded between efforts. These are model probes,
    not inferred physiological thresholds or empirical training targets. The
    SERCA comparison changes only acute sessions, not the reference watts.
    Use reference_watts to compare architectures at identical loads.
    """
    phase = TrainingPhase(modality=modality, weeks=0)
    shares = phase.modality_shares()
    if not sum(shares.values()):
        raise ValueError("Diagnostic battery requires an active modality")
    slow = load_adaptation_model(compressed=compressed)
    pools = muscle_pools(compressed)
    outputs = ("B_lactate", "sys_O2_sat", "M_legs_EffectiveMaxPower", "supported_power_W",
               *(f"M_legs_{pool}_{key}" for pool in pools for key in _CELL_OUTPUTS))
    fast = load_session_model(outputs, measured_serca=measured_serca, compressed=compressed,
                              reduced_activation=reduced_activation, energy_budget=energy_budget)
    slow._session_model = fast
    simulate_training_program(TrainingProgram("baseline", [phase]), r_adapt=slow, cohort=cohort)
    reference = float(slow["P_ref_modality_W"]) if reference_watts is None else reference_watts
    if not 0 < reference < float("inf"):
        raise ValueError("Reference watts must be finite and positive")
    summaries = []
    for name, intensity, spec in (
        ("rest", 0, dict(aerobic_duration_min=1440)),
        ("60min 40%", 0.40, dict(aerobic_duration_min=60)),
        ("60min 65%", 0.65, dict(aerobic_duration_min=60)),
        *((f"30min {pct}%", pct / 100, dict(aerobic_duration_min=30))
          for pct in range(50, 86, 5)),
        ("4x8min 95%", 0.95, dict(work_sec=480, rest_sec=120, reps=4)),
        ("8x20s 170%", 1.70, dict(work_sec=20, rest_sec=10, reps=8)),
    ):
        phase = TrainingPhase(modality=modality, **spec)
        _prepare_session(slow, fast, phase)
        power = reference * intensity
        trace = []
        net = integrate_session(fast, phase.session_steps(power), shares,
                                recovery_min=30 if power else 0, trace=trace)
        data = pd.DataFrame(trace)
        bout = data[data.recovery == 0]
        end = bout.iloc[-1]
        budget = _leg_energy_budget(fast, end, end.power_w * shares["legs"])
        if energy_budget:
            budget["supported_end_W"] = end.supported_power_W
            budget["shortfall_end_W"] = end.power_w - end.supported_power_W
        for pool in pools:
            prefix = f"M_legs_{pool}_"
            cell = bout.filter(like=prefix).rename(columns=lambda k: k.removeprefix(prefix))
            excess = prefix + "J_ROS_excess"
            work = (bout["I_" + excess].iloc[-1] - bout["I_" + excess].iloc[0]
                    - bout.time.iloc[-1] * bout[excess].iloc[0])
            summaries.append({
                "protocol": name, "pool": pool, "watts": power,
                **budget,
                "leg_demand_ratio": power * shares["legs"] / bout.M_legs_EffectiveMaxPower.iloc[0],
                "vo2_peak_l_min": bout.total_VO2_flux.max(),
                "lactate_peak": bout.B_lactate.max(), "o2_sat_min": bout.sys_O2_sat.min(),
                "drive_peak": cell.u_drive.max(), "activation_peak": cell.activation.max(),
                "atpase_peak": (cell.J_ATPase + cell.J_pump_ATP).max(), "adp_peak": cell.ADP.max(),
                "activation_end": cell.activation.iloc[-1], "serca_end": cell.J_SERCA.iloc[-1],
                "myosin_atp_end": cell.J_myosin.iloc[-1],
                "basal_atp_end": cell.J_basal.iloc[-1], "force_peak": cell.f_force.max(),
                "release_end": cell.J_Ca_release.iloc[-1], "pump_atp_end": cell.J_pump_ATP.iloc[-1],
                "free_ca_end_uM": 1000 * cell.Ca.iloc[-1], "bound_ca_end_uM": 1000 * cell.Ca_bound.iloc[-1],
                "pi_peak": cell.Pi.max(), "pcr_min": cell.PCr.min(),
                "pcr_final": data[prefix + "PCr"].iloc[-1],
                "respiration_peak": cell.j_mito.max(), "etc_sat_peak": cell.ETC_sat.max(),
                "ampk_peak": cell.S_cell_AMPK.max(),
                "etc_ros_peak": cell.J_ROS_etc.max(), "scav_cap": cell.J_ROS_scav_cap.iloc[0],
                "excess_bout": work, "excess_recovery": net[excess] - work,
                "remodel_net": net[prefix + "S_cell_q_remodel"],
            })

    keys = ["legs_Q_mito", "legs_ros_excess", "M_legs_ros_hormetic",
            "Overtraining_load", "VO2_max_scale", "P_legs"]
    days = []
    for direct in (False, True):
        phase = TrainingPhase(modality=modality, weeks=1, aerobic_sessions_per_week=4,
                              aerobic_intensity=0.65, progressive_overload=False,
                              direct_session=direct,
                              power_watts=reference * 0.65 if reference_watts is not None else None)
        run = simulate_training_program(TrainingProgram("fixed", [phase]), r_adapt=slow,
                                        cohort=cohort, tracked_keys=keys, steps_per_day=1)
        days.append(pd.DataFrame(run["trajectory"]).assign(day=run["time_days"], direct=direct))
    return pd.DataFrame(summaries), pd.concat(days, ignore_index=True)


if __name__ == "__main__":
    for table in diagnostic_battery():
        print(table.to_string(index=False, float_format="{:.5g}".format))
