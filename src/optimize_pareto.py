"""
Stages 3 & 4: Multi-Objective Optimization (NSGA-II) & Surrogate-to-Physics Verification.

Uses the champion GPR surrogate model with pymoo's NSGA-II algorithm to compute the
Energy (Q_R) vs. Distillate Purity (x_D) Pareto front subject to:
  - Souders-Brown hydraulic flooding limit: flood_factor <= 0.85
  - Minimum Methanol recovery specification: meoh_recovery >= 0.90

Every Pareto-optimal operating point is then re-evaluated on the rigorous stage-by-stage
MESH distillation simulator (Surrogate-to-Physics Verification) to audit true physical
accuracy, constraint satisfaction, and convergence.
"""

from __future__ import annotations

from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize

from simulator import ColumnConfig, simulate_column

ROOT_DIR = Path(__file__).resolve().parents[1]
BUNDLE_PATH = ROOT_DIR / "models" / "surrogate_bundle.joblib"
CLEAN_DATA_PATH = ROOT_DIR / "data" / "processed" / "distillation_dataset.csv"
PARETO_OUT_PATH = ROOT_DIR / "data" / "processed" / "pareto_verified.csv"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Optimization bounds (matching Stage 1 LHS operating domain)
XL = np.array([0.80, 0.42, 1.00, 0.80, 4.0], dtype=float)
XU = np.array([5.00, 0.58, 3.00, 1.20, 11.0], dtype=float)

FLOOD_LIMIT = 0.85
MIN_RECOVERY = 0.90
POP_SIZE = 120
N_GEN = 80
RANDOM_SEED = 42

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.bbox"] = "tight"


def predict_gpr_mean_std(gpr_pipeline, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predict mean and standard deviation from a fitted StandardScaler + GPR pipeline."""
    X_scaled = gpr_pipeline.named_steps["scaler"].transform(X)
    return gpr_pipeline.named_steps["model"].predict(X_scaled, return_std=True)


class DistillationParetoProblem(Problem):
    """Vectorized 5D multi-objective distillation problem evaluated via surrogate models."""

    def __init__(self, champion_models: dict[str, object]) -> None:
        super().__init__(
            n_var=5,
            n_obj=2,
            n_ieq_constr=2,
            xl=XL,
            xu=XU,
        )
        self.models = champion_models

    def _evaluate(self, X: np.ndarray, out: dict, *args, **kwargs) -> None:
        X_eval = X.copy()
        # Enforce integer feed tray location (trays 4..11)
        X_eval[:, 4] = np.clip(np.rint(X_eval[:, 4]), 4, 11)

        q_r = self.models["Q_R_MW"].predict(X_eval)
        x_d = np.clip(self.models["x_D"].predict(X_eval), 0.0, 1.0)
        rec = self.models["meoh_recovery"].predict(X_eval)
        flood = self.models["flood_factor"].predict(X_eval)

        # Objectives: minimize Q_R_MW and minimize impurity (1 - x_D)
        f1 = q_r
        f2 = 1.0 - x_d

        # Inequality constraints (g <= 0 is feasible)
        g1 = flood - FLOOD_LIMIT
        g2 = MIN_RECOVERY - rec

        out["F"] = np.column_stack([f1, f2])
        out["G"] = np.column_stack([g1, g2])


def filter_nondominated_2d(q_r: np.ndarray, x_d: np.ndarray) -> np.ndarray:
    """Return boolean mask of strictly non-dominated points (min Q_R, max x_D)."""
    order = np.argsort(q_r)
    keep = np.zeros(len(q_r), dtype=bool)
    best_xd = -np.inf
    for idx in order:
        if x_d[idx] > best_xd + 1e-6:
            keep[idx] = True
            best_xd = x_d[idx]
    return keep


def select_knee_index(q_r: np.ndarray, x_d: np.ndarray) -> int:
    """Identify the balanced 'knee' point closest to the normalized utopia point (min Q_R, max x_D)."""
    q_norm = (q_r - q_r.min()) / max(q_r.max() - q_r.min(), 1e-9)
    imp = 1.0 - x_d
    imp_norm = (imp - imp.min()) / max(imp.max() - imp.min(), 1e-9)
    dist = np.sqrt(q_norm ** 2 + imp_norm ** 2)
    return int(np.argmin(dist))


def plot_pareto_verification(df_lhs: pd.DataFrame, df_pareto: pd.DataFrame) -> None:
    """Plot Pareto front (Surrogate + 95% CI vs Rigorous MESH) and verification residuals."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    # --- Left Panel: Energy vs Purity Pareto Front ---
    ax = axes[0]
    lhs_feas = df_lhs[
        (df_lhs["hydraulic_feasible"].astype(bool)) & (df_lhs["meoh_recovery"] >= MIN_RECOVERY)
    ]
    ax.scatter(
        lhs_feas["Q_R_MW"],
        lhs_feas["x_D"],
        c="#CBD5E1",
        s=18,
        alpha=0.65,
        label=f"Feasible LHS Samples (n={len(lhs_feas)})",
        zorder=1,
    )

    # Surrogate Pareto curve + 95% CI band
    ax.plot(
        df_pareto["Q_R_surr_MW"],
        df_pareto["x_D_surr"],
        color="#2563EB",
        lw=2.2,
        label="NSGA-II Surrogate Pareto Front",
        zorder=3,
    )
    ax.fill_between(
        df_pareto["Q_R_surr_MW"],
        np.clip(df_pareto["x_D_surr"] - 1.96 * df_pareto["x_D_std"], 0.0, 1.0),
        np.clip(df_pareto["x_D_surr"] + 1.96 * df_pareto["x_D_std"], 0.0, 1.0),
        color="#93C5FD",
        alpha=0.35,
        label="GPR 95% Confidence Band",
        zorder=2,
    )

    # Rigorous MESH verified points
    conv = df_pareto[df_pareto["mesh_converged"]]
    ax.scatter(
        conv["Q_R_mesh_MW"],
        conv["x_D_mesh"],
        facecolors="none",
        edgecolors="#DC2626",
        s=36,
        linewidths=1.2,
        label=f"Rigorous MESH Verified (n={len(conv)}/{len(df_pareto)})",
        zorder=4,
    )

    # Highlight Knee point
    knee_rows = df_pareto[df_pareto["regime"] == "Balanced Knee"]
    if not knee_rows.empty:
        kr = knee_rows.iloc[0]
        ax.scatter(
            [kr["Q_R_mesh_MW"]],
            [kr["x_D_mesh"]],
            color="#059669",
            marker="*",
            s=220,
            edgecolors="black",
            linewidths=0.8,
            zorder=5,
            label=f"Knee Optimum (Q_R={kr['Q_R_mesh_MW']:.2f} MW, x_D={kr['x_D_mesh']:.4f})",
        )

    ax.set_title("Multi-Objective Pareto Front: Surrogate vs. Rigorous MESH", fontweight="bold")
    ax.set_xlabel("Reboiler Heat Duty, Q_R (MW)  [Minimize]")
    ax.set_ylabel("Distillate Methanol Purity, x_D (mol frac)  [Maximize]")
    ax.legend(loc="lower right", fontsize=8.3, frameon=True)

    # --- Right Panel: Surrogate-to-Physics Verification Errors along the Front ---
    ax2 = axes[1]
    err_q_kw = (conv["Q_R_surr_MW"] - conv["Q_R_mesh_MW"]) * 1000.0  # kW
    err_xd_bps = (conv["x_D_surr"] - conv["x_D_mesh"]) * 1e4         # 1e-4 mol frac (basis points)

    l1 = ax2.plot(
        conv["x_D_mesh"],
        err_q_kw,
        "o-",
        color="#2563EB",
        markersize=4,
        lw=1.4,
        label="Q_R Error: Surrogate − MESH (kW)",
    )
    ax2.axhline(0.0, color="#64748B", linestyle="--", lw=1.0)
    ax2.set_xlabel("Verified Distillate Purity, x_D (mol frac)")
    ax2.set_ylabel("Reboiler Duty Residual (kW)", color="#2563EB")
    ax2.tick_params(axis="y", labelcolor="#2563EB")

    ax2_r = ax2.twinx()
    l2 = ax2_r.plot(
        conv["x_D_mesh"],
        err_xd_bps,
        "s--",
        color="#EA580C",
        markersize=3.8,
        lw=1.3,
        alpha=0.85,
        label="x_D Error: Surrogate − MESH (×10⁻⁴ mol frac)",
    )
    ax2_r.set_ylabel("Purity Residual (×10⁻⁴ mol frac)", color="#EA580C")
    ax2_r.tick_params(axis="y", labelcolor="#EA580C")
    ax2_r.grid(False)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax2.legend(lines, labels, loc="upper left", fontsize=8.3, frameon=True)
    ax2.set_title("Surrogate-to-Physics Verification Residuals Across Pareto Front", fontweight="bold")

    fig.tight_layout()
    out_path = FIGURES_DIR / "04_pareto_front_verification.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"    Saved figure: {out_path}")


def plot_decision_variable_profiles(df_pareto: pd.DataFrame) -> None:
    """Plot how optimal operating decisions evolve along the Pareto front."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    x_axis = df_pareto["x_D_mesh"]

    panels = [
        ("reflux_ratio", "Reflux Ratio, R (-)", "#2563EB"),
        ("distillate_ratio", "Distillate-to-Feed Ratio, D/F (-)", "#0D9488"),
        ("p_top_bar", "Top Column Pressure, P_top (bar)", "#7C3AED"),
        ("feed_quality", "Feed Thermal Quality, q (-)", "#EA580C"),
        ("feed_stage", "Optimal Feed Tray Location (Stage #)", "#DC2626"),
        ("flood_mesh", "Verified Flooding Factor (-)", "#059669"),
    ]

    for ax, (col, ylabel, color) in zip(axes.ravel(), panels):
        if col == "feed_stage":
            ax.step(x_axis, df_pareto[col], where="mid", color=color, lw=2.0)
            ax.scatter(x_axis, df_pareto[col], color=color, s=22)
            ax.set_yticks(range(4, 12))
        else:
            ax.plot(x_axis, df_pareto[col], "o-", color=color, markersize=3.8, lw=1.7)
        if col == "flood_mesh":
            ax.axhline(FLOOD_LIMIT, color="#DC2626", linestyle="--", lw=1.4, label="Flooding Limit (0.85)")
            ax.legend(fontsize=8.5)
        ax.set_xlabel("Verified Distillate Purity, x_D (mol frac)")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel.split(",")[0], fontweight="bold")

    fig.suptitle(
        "Optimal Operating Policy Along the Energy–Purity Pareto Front (14-Stage Methanol-Water Column)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path = FIGURES_DIR / "05_pareto_decision_variables.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"    Saved figure: {out_path}")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 - Loading trained surrogate bundle and LHS dataset...")
    bundle = joblib.load(BUNDLE_PATH)
    df_lhs = pd.read_csv(CLEAN_DATA_PATH)
    champion_models = bundle["champion_models"]
    gpr_models = bundle["gpr_models"]
    rigorous_ms = float(bundle["rigorous_ms_per_eval"])
    print(f"    Champion surrogate: {bundle['champion_name']} | Rigorous MESH baseline: {rigorous_ms:.2f} ms/eval")

    print(f"2/4 - Running NSGA-II on surrogate (pop={POP_SIZE}, gen={N_GEN}, evals={POP_SIZE * N_GEN:,})...")
    problem = DistillationParetoProblem(champion_models)
    algorithm = NSGA2(
        pop_size=POP_SIZE,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(eta=20),
        eliminate_duplicates=True,
    )

    t_opt0 = time.perf_counter()
    res = minimize(
        problem,
        algorithm,
        ("n_gen", N_GEN),
        seed=RANDOM_SEED,
        verbose=False,
    )
    opt_wall_sec = time.perf_counter() - t_opt0

    X_opt = res.X.copy()
    X_opt[:, 4] = np.clip(np.rint(X_opt[:, 4]), 4, 11)

    # Deduplicate rounded solutions and retain clean non-dominated front
    df_cand = pd.DataFrame(
        {
            "reflux_ratio": np.round(X_opt[:, 0], 5),
            "distillate_ratio": np.round(X_opt[:, 1], 5),
            "p_top_bar": np.round(X_opt[:, 2], 5),
            "feed_quality": np.round(X_opt[:, 3], 5),
            "feed_stage": X_opt[:, 4].astype(int),
        }
    ).drop_duplicates().reset_index(drop=True)

    X_unique = df_cand.to_numpy(dtype=float)

    # Surrogate predictions + GPR uncertainty
    q_mean, q_std = predict_gpr_mean_std(gpr_models["Q_R_MW"], X_unique)
    xd_mean, xd_std = predict_gpr_mean_std(gpr_models["x_D"], X_unique)
    rec_mean, rec_std = predict_gpr_mean_std(gpr_models["meoh_recovery"], X_unique)
    fl_mean, fl_std = predict_gpr_mean_std(gpr_models["flood_factor"], X_unique)
    treb_mean, _ = predict_gpr_mean_std(gpr_models["T_reb_K"], X_unique)
    qc_mean, _ = predict_gpr_mean_std(gpr_models["Q_C_MW"], X_unique)

    df_cand["Q_R_surr_MW"] = q_mean
    df_cand["Q_R_std_MW"] = q_std
    df_cand["x_D_surr"] = np.clip(xd_mean, 0.0, 1.0)
    df_cand["x_D_std"] = xd_std
    df_cand["recovery_surr"] = rec_mean
    df_cand["recovery_std"] = rec_std
    df_cand["flood_surr"] = fl_mean
    df_cand["flood_std"] = fl_std
    df_cand["T_reb_surr_K"] = treb_mean
    df_cand["Q_C_surr_MW"] = qc_mean

    # Keep feasible & strictly non-dominated points sorted by Q_R
    feas_mask = (df_cand["flood_surr"] <= FLOOD_LIMIT + 1e-4) & (df_cand["recovery_surr"] >= MIN_RECOVERY - 1e-4)
    df_cand = df_cand[feas_mask].reset_index(drop=True)
    nd_mask = filter_nondominated_2d(df_cand["Q_R_surr_MW"].to_numpy(), df_cand["x_D_surr"].to_numpy())
    df_pareto = df_cand[nd_mask].sort_values("Q_R_surr_MW").reset_index(drop=True)

    est_rigorous_sec = (POP_SIZE * N_GEN * rigorous_ms) / 1000.0
    print(f"    NSGA-II finished in {opt_wall_sec:.2f} s (est. rigorous MESH equivalent: {est_rigorous_sec / 60:.1f} min -> "
          f"{est_rigorous_sec / max(opt_wall_sec, 1e-3):.0f}× faster)")
    print(f"    Extracted {len(df_pareto)} non-dominated feasible Pareto points.")

    print("3/4 - Running Surrogate-to-Physics Verification on all Pareto points via rigorous MESH solver...")
    cfg = ColumnConfig()
    mesh_rows = []
    t_ver0 = time.perf_counter()
    for row in df_pareto.itertuples(index=False):
        sim = simulate_column(
            reflux_ratio=float(row.reflux_ratio),
            distillate_ratio=float(row.distillate_ratio),
            p_top_bar=float(row.p_top_bar),
            feed_quality=float(row.feed_quality),
            feed_stage=int(row.feed_stage),
            cfg=cfg,
        )
        mesh_rows.append(
            {
                "mesh_converged": bool(sim.get("converged", False)),
                "mesh_fail_reason": sim.get("fail_reason", "unknown"),
                "Q_R_mesh_MW": sim.get("Q_R_MW", np.nan),
                "Q_C_mesh_MW": sim.get("Q_C_MW", np.nan),
                "x_D_mesh": sim.get("x_D", np.nan),
                "x_B_mesh": sim.get("x_B", np.nan),
                "recovery_mesh": sim.get("meoh_recovery", np.nan),
                "flood_mesh": sim.get("flood_factor", np.nan),
                "T_reb_mesh_K": sim.get("T_reb_K", np.nan),
                "mesh_runtime_ms": sim.get("runtime_ms", np.nan),
            }
        )
    ver_sec = time.perf_counter() - t_ver0
    df_pareto = pd.concat([df_pareto, pd.DataFrame(mesh_rows)], axis=1)

    # Absolute & relative errors
    df_pareto["err_Q_R_MW"] = np.abs(df_pareto["Q_R_surr_MW"] - df_pareto["Q_R_mesh_MW"])
    df_pareto["err_x_D"] = np.abs(df_pareto["x_D_surr"] - df_pareto["x_D_mesh"])
    df_pareto["err_recovery"] = np.abs(df_pareto["recovery_surr"] - df_pareto["recovery_mesh"])
    df_pareto["err_flood"] = np.abs(df_pareto["flood_surr"] - df_pareto["flood_mesh"])

    # Tag key operating regimes
    df_pareto["regime"] = "Pareto Trade-off"
    conv_idx = df_pareto.index[df_pareto["mesh_converged"]].to_numpy()
    if len(conv_idx) >= 3:
        df_pareto.loc[conv_idx[0], "regime"] = "Min Energy"
        df_pareto.loc[conv_idx[-1], "regime"] = "Max Purity"
        knee_local = select_knee_index(
            df_pareto.loc[conv_idx, "Q_R_mesh_MW"].to_numpy(),
            df_pareto.loc[conv_idx, "x_D_mesh"].to_numpy(),
        )
        df_pareto.loc[conv_idx[knee_local], "regime"] = "Balanced Knee"

    df_pareto.to_csv(PARETO_OUT_PATH, index=False)

    # Verification Audit
    conv = df_pareto[df_pareto["mesh_converged"]]
    n_tot = len(df_pareto)
    n_conv = len(conv)
    n_hyd_ok = int((conv["flood_mesh"] <= FLOOD_LIMIT + 1e-3).sum())
    n_rec_ok = int((conv["recovery_mesh"] >= MIN_RECOVERY - 1e-3).sum())

    summary_rows = [
        {
            "KPI": "Reboiler Duty, Q_R (MW)",
            "MAE": round(float(conv["err_Q_R_MW"].mean()), 6),
            "Max_Abs_Err": round(float(conv["err_Q_R_MW"].max()), 6),
            "Mean_Rel_Err_pct": round(float((conv["err_Q_R_MW"] / conv["Q_R_mesh_MW"]).mean() * 100.0), 4),
        },
        {
            "KPI": "Distillate Purity, x_D (mol frac)",
            "MAE": round(float(conv["err_x_D"].mean()), 6),
            "Max_Abs_Err": round(float(conv["err_x_D"].max()), 6),
            "Mean_Rel_Err_pct": round(float((conv["err_x_D"] / conv["x_D_mesh"]).mean() * 100.0), 4),
        },
        {
            "KPI": "Methanol Recovery (-)",
            "MAE": round(float(conv["err_recovery"].mean()), 6),
            "Max_Abs_Err": round(float(conv["err_recovery"].max()), 6),
            "Mean_Rel_Err_pct": round(float((conv["err_recovery"] / conv["recovery_mesh"]).mean() * 100.0), 4),
        },
        {
            "KPI": "Flooding Factor (-)",
            "MAE": round(float(conv["err_flood"].mean()), 6),
            "Max_Abs_Err": round(float(conv["err_flood"].max()), 6),
            "Mean_Rel_Err_pct": round(float((conv["err_flood"] / conv["flood_mesh"]).mean() * 100.0), 4),
        },
    ]
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(REPORTS_DIR / "pareto_verification_summary.csv", index=False)

    print(f"    Verified {n_tot} Pareto points in {ver_sec:.2f} s.")
    print("\n--- SURROGATE-TO-PHYSICS VERIFICATION AUDIT ---")
    print(f"  Rigorous MESH Convergence:     {n_conv} / {n_tot} ({n_conv / max(n_tot, 1):.1%})")
    print(f"  Hydraulic Limit Satisfied:     {n_hyd_ok} / {n_conv} (f <= {FLOOD_LIMIT})")
    print(f"  Recovery Target Satisfied:     {n_rec_ok} / {n_conv} (rec >= {MIN_RECOVERY})")
    print("\n" + df_summary.to_string(index=False))

    print("\n--- KEY VERIFIED OPERATING POINTS ON PARETO FRONT ---")
    key_cols = [
        "regime", "reflux_ratio", "distillate_ratio", "p_top_bar",
        "feed_quality", "feed_stage", "Q_R_mesh_MW", "x_D_mesh", "recovery_mesh", "flood_mesh"
    ]
    key_pts = df_pareto[df_pareto["regime"] != "Pareto Trade-off"][key_cols]
    print(key_pts.round(4).to_string(index=False))

    print("\n4/4 - Generating Pareto front & operating policy figures...")
    plot_pareto_verification(df_lhs, df_pareto)
    plot_decision_variable_profiles(df_pareto)
    print(f"    Saved verified Pareto dataset: {PARETO_OUT_PATH}")
    print("\nStages 3 & 4 completed successfully.")


if __name__ == "__main__":
    main()