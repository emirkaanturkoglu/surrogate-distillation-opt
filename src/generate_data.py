"""
Stage 1: Design of Experiments (DoE) via Latin Hypercube Sampling (LHS).

Samples the 5D distillation operating space for the 14-stage Methanol-Water column,
evaluates the rigorous MESH simulator, logs convergence & hydraulic feasibility
statistics, saves raw/clean datasets, and generates a diagnostic overview figure.
"""

from __future__ import annotations

from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import qmc

from simulator import ColumnConfig, simulate_column

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "lhs_simulations_raw.csv"
CLEAN_DATA_PATH = ROOT_DIR / "data" / "processed" / "distillation_dataset.csv"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

# 5D Operating Space Bounds (14-stage column, realistic liquid/near-saturated feed)
BOUNDS = {
    "reflux_ratio": (0.8, 5.0),      # Continuous
    "distillate_ratio": (0.42, 0.58),# Continuous
    "p_top_bar": (1.0, 3.0),         # Continuous [bar]
    "feed_quality": (0.8, 1.2),      # Continuous (0.8=20% vapor, 1.0=sat. liquid, 1.2=subcooled)
    "feed_stage": (4, 11),           # Discrete integer tray (inclusive)
}

N_SAMPLES = 1200
RANDOM_SEED = 42

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.bbox"] = "tight"


def generate_lhs_design(n_samples: int, seed: int) -> pd.DataFrame:
    """Generate a space-filling Latin Hypercube design for 4 continuous + 1 discrete variable."""
    sampler = qmc.LatinHypercube(d=5, seed=seed)
    unit_samples = sampler.random(n=n_samples)

    l_bounds = [
        BOUNDS["reflux_ratio"][0],
        BOUNDS["distillate_ratio"][0],
        BOUNDS["p_top_bar"][0],
        BOUNDS["feed_quality"][0],
        BOUNDS["feed_stage"][0],
    ]
    u_bounds = [
        BOUNDS["reflux_ratio"][1],
        BOUNDS["distillate_ratio"][1],
        BOUNDS["p_top_bar"][1],
        BOUNDS["feed_quality"][1],
        BOUNDS["feed_stage"][1] + 0.999999,  # Uniform integer bin width
    ]
    scaled = qmc.scale(unit_samples, l_bounds, u_bounds)

    df_design = pd.DataFrame(
        {
            "reflux_ratio": np.round(scaled[:, 0], 5),
            "distillate_ratio": np.round(scaled[:, 1], 5),
            "p_top_bar": np.round(scaled[:, 2], 5),
            "feed_quality": np.round(scaled[:, 3], 5),
            "feed_stage": np.floor(scaled[:, 4]).astype(int),
        }
    )
    return df_design


def plot_doe_diagnostics(df_all: pd.DataFrame, df_clean: pd.DataFrame) -> None:
    """Generate a 2x2 English diagnostic figure of the LHS DoE space and trade-offs."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Raw Energy vs Purity Trade-off (colored by hydraulic flooding status)
    ax = axes[0, 0]
    hyd_mask = df_clean["hydraulic_feasible"].astype(bool)
    feas = df_clean[hyd_mask]
    infeas = df_clean[~hyd_mask]
    ax.scatter(
        infeas["Q_R_MW"],
        infeas["x_D"],
        c="#EF4444",
        alpha=0.45,
        s=18,
        label=f"Flooding Violated (f > 0.85, n={len(infeas)})",
    )
    ax.scatter(
        feas["Q_R_MW"],
        feas["x_D"],
        c="#2563EB",
        alpha=0.55,
        s=18,
        label=f"Hydraulically Feasible (n={len(feas)})",
    )
    ax.set_title("Energy-Purity Trade-off Across LHS Samples", fontweight="bold")
    ax.set_xlabel("Reboiler Heat Duty, Q_R (MW)")
    ax.set_ylabel("Distillate Methanol Purity, x_D (mol frac)")
    ax.legend(loc="lower right", fontsize=8.5)

    # 2. Hydraulic Flooding Map: Reflux Ratio vs Top Pressure
    ax = axes[0, 1]
    sc = ax.scatter(
        df_clean["reflux_ratio"],
        df_clean["p_top_bar"],
        c=df_clean["flood_factor"],
        cmap="RdYlBu_r",
        vmin=0.2,
        vmax=1.1,
        alpha=0.7,
        s=20,
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Souders-Brown Flooding Factor (-)")
    ax.set_title("Hydraulic Regime: Reflux Ratio vs. Column Pressure", fontweight="bold")
    ax.set_xlabel("Reflux Ratio, R (-)")
    ax.set_ylabel("Top Column Pressure, P_top (bar)")

    # 3. Distillate Purity vs Methanol Recovery (colored by D/F)
    ax = axes[1, 0]
    sc2 = ax.scatter(
        df_clean["meoh_recovery"],
        df_clean["x_D"],
        c=df_clean["distillate_ratio"],
        cmap="viridis",
        alpha=0.65,
        s=20,
    )
    cbar2 = fig.colorbar(sc2, ax=ax)
    cbar2.set_label("Distillate-to-Feed Ratio, D/F (-)")
    ax.set_title("Purity vs. Methanol Recovery Trade-off", fontweight="bold")
    ax.set_xlabel("Methanol Recovery (-)")
    ax.set_ylabel("Distillate Methanol Purity, x_D (mol frac)")

    # 4. Solver Runtime Distribution
    ax = axes[1, 1]
    sns.histplot(df_clean["runtime_ms"], bins=35, kde=True, color="#0D9488", ax=ax)
    med_ms = df_clean["runtime_ms"].median()
    ax.axvline(med_ms, color="#DC2626", linestyle="--", linewidth=1.8, label=f"Median: {med_ms:.1f} ms")
    ax.set_title("Rigorous MESH Solver Runtime Distribution", fontweight="bold")
    ax.set_xlabel("Single-Run Wall-Clock Time (ms)")
    ax.set_ylabel("Count")
    ax.legend()

    fig.suptitle(
        f"Methanol-Water 14-Stage Distillation — LHS Design of Experiments (N = {len(df_all):,})",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path = FIGURES_DIR / "01_doe_design_space.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"    Saved figure: {out_path}")


def main() -> None:
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    cfg = ColumnConfig()
    print(f"1/3 - Generating {N_SAMPLES:,} Latin Hypercube samples in 5D operating space...")
    df_design = generate_lhs_design(N_SAMPLES, RANDOM_SEED)

    print("2/3 - Running rigorous stage-by-stage MESH simulator on all LHS points...")
    t0 = time.perf_counter()
    results = []
    for row in df_design.itertuples(index=False):
        res = simulate_column(
            reflux_ratio=row.reflux_ratio,
            distillate_ratio=row.distillate_ratio,
            p_top_bar=row.p_top_bar,
            feed_quality=row.feed_quality,
            feed_stage=row.feed_stage,
            cfg=cfg,
        )
        results.append(res)
    total_sec = time.perf_counter() - t0

    df_res = pd.DataFrame(results)
    df_all = pd.concat([df_design, df_res], axis=1)
    df_all.to_csv(RAW_DATA_PATH, index=False)

    df_clean = df_all[df_all["converged"]].copy().reset_index(drop=True)
    df_clean["hydraulic_feasible"] = df_clean["hydraulic_feasible"].astype(bool)
    df_clean.to_csv(CLEAN_DATA_PATH, index=False)

    n_conv = len(df_clean)
    n_fail = len(df_all) - n_conv
    n_hyd_ok = int(df_clean["hydraulic_feasible"].sum())

    print(f"    Completed {N_SAMPLES:,} rigorous simulations in {total_sec:.2f} s "
          f"({total_sec / N_SAMPLES * 1000:.2f} ms/run avg)")
    print("\n--- DoE CONVERGENCE & FEASIBILITY AUDIT ---")
    print(f"  Total LHS points:          {N_SAMPLES:,}")
    print(f"  Converged MESH solutions:  {n_conv:,} ({n_conv / N_SAMPLES:.1%})")
    print(f"  Non-converged / invalid:   {n_fail:,} ({n_fail / N_SAMPLES:.1%})")
    if n_fail > 0:
        print("  Failure breakdown:", df_all.loc[~df_all["converged"], "fail_reason"].value_counts().to_dict())
    print(f"  Hydraulically feasible:    {n_hyd_ok:,} / {n_conv:,} ({n_hyd_ok / max(n_conv, 1):.1%} of converged)")

    print("\n--- CLEAN DATASET OUTPUT SUMMARY ---")
    summary_cols = ["x_D", "x_B", "meoh_recovery", "Q_R_MW", "Q_C_MW", "T_reb_K", "flood_factor", "mass_bal_err_pct"]
    print(df_clean[summary_cols].describe().round(4).to_string())

    print("\n3/3 - Generating DoE diagnostic figure...")
    plot_doe_diagnostics(df_all, df_clean)
    print(f"    Saved raw dataset:   {RAW_DATA_PATH}")
    print(f"    Saved clean dataset: {CLEAN_DATA_PATH}")
    print("\nStage 1 completed successfully.")


if __name__ == "__main__":
    main()