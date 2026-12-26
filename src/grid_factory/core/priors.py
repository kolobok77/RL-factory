"""Engineering priors by voltage class, fuel type, and IEEE-738-style DLR."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class VoltageClassPrior:
    vn_kv: float
    r_ohm_per_km: float
    x_ohm_per_km: float
    c_nf_per_km: float
    max_i_ka: float
    x_over_r_bounds: tuple[float, float]
    vk_percent: float
    vkr_percent: float
    pfe_kw_per_mva: float
    i0_percent: float


VOLTAGE_CLASS_PRIORS: tuple[VoltageClassPrior, ...] = (
    VoltageClassPrior(0.4, 0.320, 0.080, 260.0, 0.270, (0.15, 0.60), 4.0, 1.20, 1.80, 0.50),
    VoltageClassPrior(6.0, 0.280, 0.110, 220.0, 0.300, (0.25, 1.20), 6.0, 0.90, 1.40, 0.40),
    VoltageClassPrior(10.0, 0.210, 0.120, 190.0, 0.360, (0.35, 1.60), 6.5, 0.75, 1.20, 0.35),
    VoltageClassPrior(20.0, 0.180, 0.140, 150.0, 0.420, (0.50, 2.20), 7.5, 0.60, 1.00, 0.30),
    VoltageClassPrior(35.0, 0.160, 0.360, 10.5, 0.480, (1.20, 4.00), 8.5, 0.50, 0.90, 0.25),
    VoltageClassPrior(66.0, 0.125, 0.390, 9.6, 0.580, (1.80, 5.50), 10.0, 0.42, 0.80, 0.20),
    VoltageClassPrior(110.0, 0.115, 0.400, 9.1, 0.680, (2.20, 7.00), 11.0, 0.35, 0.70, 0.18),
    VoltageClassPrior(138.0, 0.095, 0.395, 9.3, 0.760, (2.50, 8.50), 11.5, 0.32, 0.65, 0.16),
    VoltageClassPrior(220.0, 0.062, 0.395, 9.4, 0.960, (4.00, 12.0), 12.5, 0.28, 0.55, 0.14),
    VoltageClassPrior(230.0, 0.060, 0.390, 9.5, 0.980, (4.20, 12.5), 12.5, 0.28, 0.55, 0.14),
    VoltageClassPrior(330.0, 0.036, 0.320, 11.3, 1.400, (5.50, 16.0), 13.5, 0.25, 0.48, 0.12),
    VoltageClassPrior(345.0, 0.034, 0.315, 11.5, 1.450, (6.00, 17.0), 13.5, 0.25, 0.48, 0.12),
    VoltageClassPrior(400.0, 0.028, 0.275, 12.6, 1.700, (6.50, 19.0), 14.5, 0.22, 0.42, 0.10),
    VoltageClassPrior(500.0, 0.020, 0.265, 13.4, 2.100, (8.00, 24.0), 15.0, 0.20, 0.38, 0.09),
)


def nearest_voltage_prior(vn_kv: float) -> VoltageClassPrior:
    """Return the engineering prior closest in log-voltage space."""
    v = max(float(vn_kv), 0.1)
    log_v = math.log(v)
    return min(VOLTAGE_CLASS_PRIORS, key=lambda p: abs(math.log(p.vn_kv) - log_v))


# (inertia_h_s, damping_d, droop_r, xd_prime_pu)
FUEL_DYNAMIC_PRIORS: dict[str, tuple[float, float, float, float]] = {
    "nuclear": (6.5, 1.8, 0.04, 0.22),
    "coal": (5.0, 1.6, 0.05, 0.24),
    "gas": (4.0, 1.5, 0.045, 0.26),
    "hydro": (3.2, 1.4, 0.04, 0.30),
    "thermal": (4.5, 1.5, 0.05, 0.25),
    "wind": (0.8, 0.6, 0.06, 0.35),
    "solar": (0.2, 0.4, 0.06, 0.40),
}


def compute_dlr_adjustments(
    r_base_ohm_per_km: float,
    max_i_base_ka: float,
    ambient_temp_c: float,
    wind_speed_ms: float,
    t_ref_c: float = 20.0,
    t_max_c: float = 75.0,
    alpha_temp: float = 0.00403,
) -> tuple[float, float]:
    """Compute bounded IEEE-738-style conductor resistance and ampacity adjustments.

    Higher ambient temperature raises conductor resistance and lowers thermal rating.
    Higher wind speed improves convective cooling, lowering conductor temperature
    rise and increasing dynamic line rating (DLR) ampacity.
    """
    t_amb = min(max(float(ambient_temp_c), -40.0), t_max_c - 5.0)
    wind = max(float(wind_speed_ms), 0.1)

    # Approximate steady-state convective cooling multiplier relative to 1.0 m/s reference wind.
    cooling_factor = min(max((wind / 1.0) ** 0.35, 0.72), 1.55)
    t_ref_rise = 25.0
    t_cond_est = t_amb + t_ref_rise / cooling_factor
    t_cond_est = min(max(t_cond_est, t_amb), t_max_c + 15.0)

    r_factor = max(0.75, 1.0 + alpha_temp * (t_cond_est - t_ref_c))
    r_adj = max(0.0, float(r_base_ohm_per_km) * r_factor)

    # Thermal equilibrium I ~ sqrt(delta_T_allow * h_conv / R(T_max))
    ref_delta_t = max(t_max_c - t_ref_c, 10.0)
    cur_delta_t = max(t_max_c - t_amb, 5.0)
    r_at_tmax = 1.0 + alpha_temp * (t_max_c - t_ref_c)
    amp_ratio = math.sqrt((cur_delta_t / ref_delta_t) * cooling_factor / max(r_at_tmax / r_factor, 0.8))
    amp_ratio = min(max(amp_ratio, 0.45), 1.55)
    max_i_adj = max(1e-4, float(max_i_base_ka) * amp_ratio)

    return r_adj, max_i_adj
