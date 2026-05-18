from __future__ import annotations

import numpy as np


N_TURBINES_TOTAL = 26
RATED_POWER_ONE_MW = 3.465
FARM_CAPACITY_MW = N_TURBINES_TOTAL * RATED_POWER_ONE_MW

V_CURVE_MS = np.array(
    [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        10, 11, 12, 13, 14, 15, 16, 17,
        18, 19, 20, 21, 22, 23, 24, 25,
    ],
    dtype=float,
)

P_CURVE_KW = np.array(
    [
        0, 0, 0, 45, 175, 440, 810, 1325, 1995, 2695,
        3200, 3400, 3450, 3465, 3465, 3465, 3465, 3465,
        3440, 3410, 3320, 3170, 2970, 2760, 2570, 2410,
    ],
    dtype=float,
)


def turbine_power_kw_from_speed(v_ms: np.ndarray) -> np.ndarray:
    v = np.asarray(v_ms, dtype=float)
    v_clip = np.clip(v, V_CURVE_MS[0], V_CURVE_MS[-1])
    p = np.interp(v_clip, V_CURVE_MS, P_CURVE_KW)
    return np.where(v < 0, 0.0, p)


def farm_power_mw_from_speed(v_ms: np.ndarray, active_turbines: np.ndarray) -> np.ndarray:
    active = np.asarray(active_turbines, dtype=float)
    active = np.clip(active, 0.0, N_TURBINES_TOTAL)
    return turbine_power_kw_from_speed(v_ms) * active / 1000.0


def inverse_farm_power_to_speed(
    target_mw: np.ndarray,
    active_turbines: np.ndarray,
    mode: str = "ramp_monotone",
) -> tuple[np.ndarray, np.ndarray]:
    if mode != "ramp_monotone":
        raise ValueError(f"Unknown inverse mode: {mode}")

    target = np.asarray(target_mw, dtype=float)
    active = np.asarray(active_turbines, dtype=float)
    p_one = np.full_like(target, np.nan, dtype=float)
    valid_active = active > 0
    p_one[valid_active] = target[valid_active] * 1000.0 / active[valid_active]

    # Use the monotone cut-in/ramp part up to the first rated point.
    mono_mask = V_CURVE_MS <= 13.0
    p_mono = P_CURVE_KW[mono_mask]
    v_mono = V_CURVE_MS[mono_mask]
    valid = valid_active & np.isfinite(p_one) & (p_one >= p_mono[0]) & (p_one <= p_mono[-1])

    v_eff = np.full_like(target, np.nan, dtype=float)
    v_eff[valid] = np.interp(p_one[valid], p_mono, v_mono)
    return v_eff, valid

