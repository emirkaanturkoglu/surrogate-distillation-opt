"""
Rigorous Stage-by-Stage Distillation Column Simulator (Methanol-Water).

Implements a non-ideal, non-constant-molar-overflow (non-CMO) MESH solver using:
- Vapor-Liquid Equilibrium: Modified Raoult's Law with Wilson activity coefficients
  and NIST Antoine vapor pressure correlations.
- Component Material Balances: Tridiagonal matrix (Wang-Henke) formulation.
- Stage Energy Balances: Full enthalpy balance updating internal V_j and L_j flows.
- Hydraulic Check: Souders-Brown tray flooding factor across all internal stages.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
from scipy.linalg import solve_banded

R_GAS = 8.314462618  # J / (mol * K)
T_REF = 298.15       # Reference temperature for liquid enthalpy [K]

# Component 1: Methanol, Component 2: Water
MW = np.array([0.03204, 0.018015])  # kg / mol
# Antoine parameters: log10(P_sat [bar]) = A - B / (T [K] + C)
ANT_A = np.array([5.20409, 5.11564])
ANT_B = np.array([1581.341, 1687.537])
ANT_C = np.array([-33.50, -42.98])

# Wilson binary interaction parameters (DECHEMA, Methanol(1)-Water(2))
V_MOL = np.array([40.73, 18.07])      # Liquid molar volumes [cm^3 / mol]
DLAMBDA_12 = 449.28                   # lambda_12 - lambda_11 [J / mol]
DLAMBDA_21 = 1964.60                  # lambda_21 - lambda_22 [J / mol]

# Thermal properties (average values over 330-420 K operating range)
CP_LIQ = np.array([85.0, 75.5])       # Liquid Cp [J / (mol * K)]
CP_VAP = np.array([48.0, 34.0])       # Vapor Cp [J / (mol * K)]
T_BOIL_NORM = np.array([337.70, 373.15])   # Normal boiling points [K]
DH_VAP_NB = np.array([35210.0, 40650.0])   # Latent heat at Tb [J / mol]
RHO_LIQ_COMP = np.array([750.0, 960.0])    # Liquid densities at tray T [kg / m^3]


@dataclass(frozen=True)
class ColumnConfig:
    """Fixed geometric and feed specifications for the Methanol-Water column."""
    n_stages: int = 14          # Stage 0 = total condenser, Stage N-1 = partial reboiler
    feed_flow: float = 100.0    # Feed molar flow rate F [kmol / h]
    z_feed: float = 0.50        # Feed mole fraction of Methanol
    dp_tray: float = 0.007      # Pressure drop per tray [bar]
    col_diameter: float = 1.15  # Column internal diameter [m]
    net_area_frac: float = 0.88 # Active/net bubbling area fraction
    c_sb: float = 0.085         # Souders-Brown capacity parameter [m / s] (0.6 m spacing)
    max_iter: int = 180         # Maximum Wang-Henke outer iterations
    tol_x: float = 1e-6         # Liquid composition convergence tolerance
    tol_t: float = 1e-4         # Stage temperature convergence tolerance [K]


def antoine_psat(temp_k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return saturation vapor pressures [bar] for Methanol (1) and Water (2)."""
    p1 = 10.0 ** (ANT_A[0] - ANT_B[0] / (temp_k + ANT_C[0]))
    p2 = 10.0 ** (ANT_A[1] - ANT_B[1] / (temp_k + ANT_C[1]))
    return p1, p2


def wilson_gamma(x1: np.ndarray, temp_k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute Wilson activity coefficients for Methanol (1) and Water (2)."""
    x1_c = np.clip(x1, 1e-10, 1.0 - 1e-10)
    x2_c = 1.0 - x1_c

    l12 = (V_MOL[1] / V_MOL[0]) * np.exp(-DLAMBDA_12 / (R_GAS * temp_k))
    l21 = (V_MOL[0] / V_MOL[1]) * np.exp(-DLAMBDA_21 / (R_GAS * temp_k))

    denom1 = x1_c + l12 * x2_c
    denom2 = l21 * x1_c + x2_c
    bracket = (l12 / denom1) - (l21 / denom2)

    ln_g1 = -np.log(denom1) + x2_c * bracket
    ln_g2 = -np.log(denom2) - x1_c * bracket
    return np.exp(ln_g1), np.exp(ln_g2)


def solve_bubble_point(
    x1: np.ndarray, pressure_bar: np.ndarray, t_guess: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized damped Newton-Raphson bubble-point temperature solver."""
    temp = np.clip(t_guess.astype(float).copy(), 280.0, 520.0)
    x2 = 1.0 - x1

    for _ in range(25):
        p1, p2 = antoine_psat(temp)
        g1, g2 = wilson_gamma(x1, temp)
        f_val = g1 * x1 * p1 + g2 * x2 * p2 - pressure_bar

        if np.max(np.abs(f_val)) < 1e-9:
            break

        # Numerical derivative d(f)/dT for exact inclusion of d(gamma)/dT
        dt = 1e-4
        p1_d, p2_d = antoine_psat(temp + dt)
        g1_d, g2_d = wilson_gamma(x1, temp + dt)
        df_dt = ((g1_d * x1 * p1_d + g2_d * x2 * p2_d - pressure_bar) - f_val) / dt

        step = np.clip(f_val / np.where(np.abs(df_dt) < 1e-12, 1e-12, df_dt), -15.0, 15.0)
        temp = np.clip(temp - step, 280.0, 520.0)

    p1, p2 = antoine_psat(temp)
    g1, g2 = wilson_gamma(x1, temp)
    k1 = (g1 * p1) / pressure_bar
    k2 = (g2 * p2) / pressure_bar
    return temp, k1, k2


def liquid_enthalpy(temp_k: np.ndarray, x1: np.ndarray) -> np.ndarray:
    """Molar liquid enthalpy [J / mol] relative to saturated liquid at T_REF."""
    h1 = CP_LIQ[0] * (temp_k - T_REF)
    h2 = CP_LIQ[1] * (temp_k - T_REF)
    return x1 * h1 + (1.0 - x1) * h2


def vapor_enthalpy(temp_k: np.ndarray, y1: np.ndarray) -> np.ndarray:
    """Molar vapor enthalpy [J / mol] relative to saturated liquid at T_REF."""
    h1 = CP_LIQ[0] * (T_BOIL_NORM[0] - T_REF) + DH_VAP_NB[0] + CP_VAP[0] * (temp_k - T_BOIL_NORM[0])
    h2 = CP_LIQ[1] * (T_BOIL_NORM[1] - T_REF) + DH_VAP_NB[1] + CP_VAP[1] * (temp_k - T_BOIL_NORM[1])
    return y1 * h1 + (1.0 - y1) * h2


def solve_dew_point_scalar(y1: float, pressure_bar: float) -> float:
    """Scalar dew-point temperature solver for feed enthalpy calculation."""
    t_guess = y1 * T_BOIL_NORM[0] + (1.0 - y1) * T_BOIL_NORM[1] + 15.0 * (pressure_bar - 1.0)
    temp = float(np.clip(t_guess, 290.0, 500.0))

    x1 = y1
    for _ in range(30):
        t_arr = np.array([temp])
        p1, p2 = antoine_psat(t_arr)
        g1, g2 = wilson_gamma(np.array([x1]), t_arr)
        k1 = float(g1[0] * p1[0] / pressure_bar)
        k2 = float(g2[0] * p2[0] / pressure_bar)
        f_val = (y1 / k1) + ((1.0 - y1) / k2) - 1.0
        if abs(f_val) < 1e-8:
            break
        x1 = float(np.clip((y1 / k1) / ((y1 / k1) + (1.0 - y1) / k2), 1e-8, 1.0 - 1e-8))
        dt = 1e-3
        p1_d, p2_d = antoine_psat(np.array([temp + dt]))
        g1_d, g2_d = wilson_gamma(np.array([x1]), np.array([temp + dt]))
        f_d = (y1 / (g1_d[0] * p1_d[0] / pressure_bar)) + ((1.0 - y1) / (g2_d[0] * p2_d[0] / pressure_bar)) - 1.0
        df = (f_d - f_val) / dt
        temp = float(np.clip(temp - np.clip(f_val / (df if abs(df) > 1e-12 else -1e-6), -12.0, 12.0), 285.0, 510.0))
    return temp


def solve_tridiagonal_component(
    l_flow: np.ndarray,
    v_flow: np.ndarray,
    k_val: np.ndarray,
    d_flow: float,
    b_flow: float,
    feed_idx: int,
    feed_comp_flow: float,
) -> np.ndarray:
    """Solve component material balance across all N stages using banded LU."""
    n = len(l_flow)
    ab = np.zeros((3, n), dtype=float)
    rhs = np.zeros(n, dtype=float)

    # Stage 0: Total condenser: -(D + L_0) * x_0 + V_1 * K_1 * x_1 = 0
    ab[1, 0] = -(d_flow + l_flow[0])
    ab[0, 1] = v_flow[1] * k_val[1]

    # Internal stages j = 1 .. N-2
    for j in range(1, n - 1):
        ab[2, j - 1] = l_flow[j - 1]
        ab[1, j] = -(l_flow[j] + v_flow[j] * k_val[j])
        ab[0, j + 1] = v_flow[j + 1] * k_val[j + 1]
    rhs[feed_idx] = -feed_comp_flow

    # Stage N-1: Partial reboiler: L_{N-2} * x_{N-2} - (B + V_{N-1} * K_{N-1}) * x_{N-1} = 0
    ab[2, n - 2] = l_flow[n - 2]
    ab[1, n - 1] = -(b_flow + v_flow[n - 1] * k_val[n - 1])

    return solve_banded((1, 1), ab, rhs)


def simulate_column(
    reflux_ratio: float,
    distillate_ratio: float,
    p_top_bar: float,
    feed_quality: float,
    feed_stage: int,
    cfg: ColumnConfig | None = None,
) -> dict[str, float | int | bool | str]:
    """
    Run the rigorous stage-by-stage MESH distillation simulation.

    Parameters
    ----------
    reflux_ratio : float
        External reflux ratio R = L_1 / D.
    distillate_ratio : float
        Distillate-to-feed molar ratio D / F.
    p_top_bar : float
        Condenser / top column pressure [bar].
    feed_quality : float
        Feed thermal quality q (1 = saturated liquid, 0 = saturated vapor, >1 = subcooled).
    feed_stage : int
        1-indexed feed tray location (2 <= feed_stage <= N-1).
    cfg : ColumnConfig, optional
        Fixed column specifications.

    Returns
    -------
    dict
        Simulation outputs, convergence flag, hydraulic status, and runtime.
    """
    t_start = time.perf_counter()
    if cfg is None:
        cfg = ColumnConfig()

    n = cfg.n_stages
    f_idx = int(round(feed_stage)) - 1  # Convert 1-indexed stage to 0-indexed
    if not (1 <= f_idx <= n - 2):
        return {"converged": False, "fail_reason": "invalid_feed_stage", "runtime_ms": 0.0}

    f_flow = cfg.feed_flow
    d_flow = distillate_ratio * f_flow
    b_flow = f_flow - d_flow
    z1 = cfg.z_feed
    z2 = 1.0 - z1

    # Stage pressure profile [bar]
    pressures = p_top_bar + np.arange(n, dtype=float) * cfg.dp_tray

    # Feed enthalpy from thermal quality q at feed-stage pressure
    t_feed_bub, _, _ = solve_bubble_point(
        np.array([z1]), np.array([pressures[f_idx]]), np.array([350.0])
    )
    t_feed_dew = solve_dew_point_scalar(z1, float(pressures[f_idx]))
    h_feed_bub = float(liquid_enthalpy(t_feed_bub, np.array([z1]))[0])
    h_feed_dew = float(vapor_enthalpy(np.array([t_feed_dew]), np.array([z1]))[0])
    h_feed = feed_quality * h_feed_bub + (1.0 - feed_quality) * h_feed_dew

    # Cumulative feed vector for envelope balances
    f_cum = np.zeros(n, dtype=float)
    f_cum[f_idx:] = f_flow

    # CMO initial guess for internal flows [kmol / h]
    v_flow = np.zeros(n, dtype=float)
    l_flow = np.zeros(n, dtype=float)
    v_rect = (reflux_ratio + 1.0) * d_flow
    v_strip = v_rect - (1.0 - feed_quality) * f_flow

    if v_strip <= 1.0:
        return {
            "converged": False,
            "fail_reason": "cmo_vapor_collapse",
            "runtime_ms": (time.perf_counter() - t_start) * 1000.0,
        }

    v_flow[1 : f_idx + 1] = v_rect
    v_flow[f_idx + 1 :] = v_strip
    l_flow[0] = reflux_ratio * d_flow
    l_flow[1:f_idx] = reflux_ratio * d_flow
    l_flow[f_idx : n - 1] = reflux_ratio * d_flow + feed_quality * f_flow
    l_flow[n - 1] = b_flow

    # Initial temperature and composition profiles
    t_top_init, _, _ = solve_bubble_point(np.array([0.95]), np.array([pressures[0]]), np.array([340.0]))
    t_bot_init, _, _ = solve_bubble_point(np.array([0.05]), np.array([pressures[-1]]), np.array([375.0]))
    temp = np.linspace(float(t_top_init[0]), float(t_bot_init[0]), n)
    x1 = np.linspace(0.95, 0.05, n)

    converged = False
    fail_reason = "max_iter_exceeded"
    n_iters = 0

    for it in range(1, cfg.max_iter + 1):
        n_iters = it
        t_prev = temp.copy()
        x_prev = x1.copy()

        # Step A: Bubble point & K-values
        temp, k1, k2 = solve_bubble_point(x1, pressures, temp)

        # Step B: Component material balance (tridiagonal)
        x1_raw = solve_tridiagonal_component(l_flow, v_flow, k1, d_flow, b_flow, f_idx, f_flow * z1)
        x2_raw = solve_tridiagonal_component(l_flow, v_flow, k2, d_flow, b_flow, f_idx, f_flow * z2)

        if not (np.all(np.isfinite(x1_raw)) and np.all(np.isfinite(x2_raw))):
            fail_reason = "singular_tridiagonal"
            break

        x1_pos = np.maximum(x1_raw, 1e-12)
        x2_pos = np.maximum(x2_raw, 1e-12)
        x1_calc = x1_pos / (x1_pos + x2_pos)

        # Damped composition update for numerical stability
        alpha_x = 0.55 if it < 40 else 0.45
        x1 = (1.0 - alpha_x) * x_prev + alpha_x * x1_calc

        # Refresh bubble point & equilibrium vapor compositions for enthalpy balance
        temp, k1, k2 = solve_bubble_point(x1, pressures, temp)
        y1 = np.clip(k1 * x1, 0.0, 1.0)

        # Step C: Stage enthalpy balance (top-down envelope, non-CMO)
        h_liq = liquid_enthalpy(temp, x1)
        h_vap = vapor_enthalpy(temp, y1)

        # Condenser heat duty [kJ / h]
        q_cond_kj_h = v_flow[1] * h_vap[1] - (l_flow[0] + d_flow) * h_liq[0]

        v_new = v_flow.copy()
        l_new = l_flow.copy()
        v_new[0] = 0.0
        v_new[1] = (reflux_ratio + 1.0) * d_flow
        l_new[0] = reflux_ratio * d_flow

        flow_invalid = False
        for j in range(1, n - 1):
            denom = h_vap[j + 1] - h_liq[j]
            if denom <= 1000.0:
                flow_invalid = True
                break
            num = d_flow * (h_liq[0] - h_liq[j]) + q_cond_kj_h + f_cum[j] * (h_liq[j] - h_feed)
            v_j1 = num / denom
            l_j = v_j1 + f_cum[j] - d_flow
            if v_j1 <= 0.5 or l_j <= 0.5:
                flow_invalid = True
                break
            v_new[j + 1] = v_j1
            l_new[j] = l_j
        l_new[n - 1] = b_flow

        if flow_invalid:
            fail_reason = "internal_flow_collapse"
            break

        alpha_v = 0.40
        v_flow = (1.0 - alpha_v) * v_flow + alpha_v * v_new
        l_flow = (1.0 - alpha_v) * l_flow + alpha_v * l_new

        # Step D: Convergence check
        err_x = float(np.max(np.abs(x1 - x_prev)))
        err_t = float(np.max(np.abs(temp - t_prev)))
        mb_err = abs(d_flow * x1[0] + b_flow * x1[-1] - f_flow * z1) / (f_flow * z1)

        if err_x < cfg.tol_x and err_t < cfg.tol_t and mb_err < 1e-4:
            converged = True
            fail_reason = "ok"
            break

    runtime_ms = (time.perf_counter() - t_start) * 1000.0

    if not converged:
        return {
            "converged": False,
            "fail_reason": fail_reason,
            "n_iters": n_iters,
            "runtime_ms": runtime_ms,
        }

    # Final thermodynamic duties [MW]
    y1 = np.clip(k1 * x1, 0.0, 1.0)
    h_liq = liquid_enthalpy(temp, x1)
    h_vap = vapor_enthalpy(temp, y1)

    q_cond_mw = float((v_flow[1] * h_vap[1] - (l_flow[0] + d_flow) * h_liq[0]) / 3.6e6)
    q_reb_mw = float((d_flow * h_liq[0] + b_flow * h_liq[-1] + q_cond_mw * 3.6e6 - f_flow * h_feed) / 3.6e6)

    if q_reb_mw <= 0.0 or q_cond_mw <= 0.0:
        return {
            "converged": False,
            "fail_reason": "negative_heat_duty",
            "n_iters": n_iters,
            "runtime_ms": runtime_ms,
        }

    # Hydraulic flooding calculation (Souders-Brown) on internal trays (j = 1 .. N-1)
    area_net = cfg.net_area_frac * (np.pi * (cfg.col_diameter ** 2) / 4.0)
    p_pa = pressures[1:] * 1e5
    t_int = temp[1:]
    mw_vap = y1[1:] * MW[0] + (1.0 - y1[1:]) * MW[1]
    rho_v = (p_pa * mw_vap) / (R_GAS * t_int)
    rho_l = x1[1:] * RHO_LIQ_COMP[0] + (1.0 - x1[1:]) * RHO_LIQ_COMP[1]

    u_flood = cfg.c_sb * np.sqrt(np.maximum(rho_l - rho_v, 1.0) / rho_v)
    vol_v_m3_s = (v_flow[1:] / 3600.0) * (1000.0 * R_GAS * t_int / p_pa)
    u_vap = vol_v_m3_s / area_net
    flood_factors = u_vap / u_flood
    max_flood_factor = float(np.max(flood_factors))

    x_d = float(x1[0])
    x_b = float(x1[-1])
    meoh_recovery = float((d_flow * x_d) / (f_flow * z1))

    return {
        "converged": True,
        "fail_reason": "ok",
        "hydraulic_feasible": bool(max_flood_factor <= 0.85),
        "n_iters": n_iters,
        "runtime_ms": runtime_ms,
        "x_D": x_d,
        "x_B": x_b,
        "meoh_recovery": meoh_recovery,
        "Q_R_MW": q_reb_mw,
        "Q_C_MW": q_cond_mw,
        "T_cond_K": float(temp[0]),
        "T_reb_K": float(temp[-1]),
        "flood_factor": max_flood_factor,
        "mass_bal_err_pct": float(abs(d_flow * x_d + b_flow * x_b - f_flow * z1) / (f_flow * z1) * 100.0),
    }


if __name__ == "__main__":
    print("Running single-point verification of 14-stage Methanol-Water MESH simulator...")
    base_res = simulate_column(
        reflux_ratio=2.2,
        distillate_ratio=0.50,
        p_top_bar=1.2,
        feed_quality=1.0,
        feed_stage=7,
    )
    print("\n--- NOMINAL OPERATING POINT RESULTS ---")
    for k, v in base_res.items():
        if isinstance(v, float):
            print(f"  {k:20s}: {v:.5f}")
        else:
            print(f"  {k:20s}: {v}")