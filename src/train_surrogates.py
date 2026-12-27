"""
Stage 2: Surrogate Modeling, Uncertainty Quantification & Speedup Benchmark.

Trains and compares four surrogate model families (GPR with Matérn 5/2 ARD kernel,
XGBoost, LightGBM, and MLP) on the rigorous Methanol-Water MESH dataset:
- Evaluates MAE, RMSE, and R^2 across key distillation KPIs.
- Audits GPR 95% confidence interval calibration.
- Benchmarks single-point and batch wall-clock speedup against the rigorous MESH solver.
- Saves the champion + GPR uncertainty bundle for Stage 3 (NSGA-II) and Stage 5 (Streamlit).
"""

from __future__ import annotations

from pathlib import Path
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from simulator import ColumnConfig, simulate_column

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "processed" / "distillation_dataset.csv"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

FEATURE_COLS = [
    "reflux_ratio",
    "distillate_ratio",
    "p_top_bar",
    "feed_quality",
    "feed_stage",
]
PRIMARY_TARGETS = ["Q_R_MW", "x_D", "meoh_recovery", "flood_factor"]
AUX_TARGETS = ["T_reb_K", "Q_C_MW"]

TARGET_LABELS = {
    "Q_R_MW": "Reboiler Duty, Q_R (MW)",
    "x_D": "Distillate Purity, x_D (mol frac)",
    "meoh_recovery": "Methanol Recovery (-)",
    "flood_factor": "Flooding Factor (-)",
}

RANDOM_SEED = 42
TEST_SIZE = 0.20

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.bbox"] = "tight"


def build_model_factories(n_features: int) -> dict[str, callable]:
    """Return fresh model constructors for the 4 surrogate families."""

    def make_gpr() -> Pipeline:
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * Matern(length_scale=np.ones(n_features), length_scale_bounds=(1e-2, 1e2), nu=2.5)
            + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-9, 1e-1))
        )
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    GaussianProcessRegressor(
                        kernel=kernel,
                        normalize_y=True,
                        n_restarts_optimizer=2,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )

    def make_xgb() -> XGBRegressor:
        return XGBRegressor(
            n_estimators=450,
            learning_rate=0.04,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.90,
            reg_lambda=1.0,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )

    def make_lgbm() -> LGBMRegressor:
        return LGBMRegressor(
            n_estimators=450,
            learning_rate=0.04,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.90,
            min_child_samples=10,
            random_state=RANDOM_SEED,
            verbose=-1,
            n_jobs=-1,
        )

    def make_mlp() -> Pipeline:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPRegressor(
                        hidden_layer_sizes=(128, 64, 32),
                        activation="relu",
                        alpha=1e-4,
                        learning_rate_init=2e-3,
                        max_iter=800,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=25,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )

    return {
        "GPR (Matérn 5/2)": make_gpr,
        "XGBoost": make_xgb,
        "LightGBM": make_lgbm,
        "MLP (Neural Net)": make_mlp,
    }


def predict_gpr_with_std(gpr_pipeline: Pipeline, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predict mean and predictive standard deviation from a scaled GPR pipeline."""
    X_scaled = gpr_pipeline.named_steps["scaler"].transform(X)
    mean, std = gpr_pipeline.named_steps["model"].predict(X_scaled, return_std=True)
    return mean, std


def benchmark_speedup(
    X_test: np.ndarray,
    fitted_models: dict[str, dict[str, object]],
    n_rigorous_runs: int = 50,
) -> tuple[float, pd.DataFrame]:
    """Measure wall-clock inference time of rigorous MESH vs. all 4 surrogate families."""
    cfg = ColumnConfig()

    # 1. Rigorous MESH simulator average runtime on n_rigorous_runs test points
    subset = X_test[: min(n_rigorous_runs, len(X_test))]
    t0 = time.perf_counter()
    for row in subset:
        simulate_column(
            reflux_ratio=float(row[0]),
            distillate_ratio=float(row[1]),
            p_top_bar=float(row[2]),
            feed_quality=float(row[3]),
            feed_stage=int(round(row[4])),
            cfg=cfg,
        )
    rigorous_ms = (time.perf_counter() - t0) * 1000.0 / len(subset)

    # 2. Surrogate runtimes (evaluating all 4 primary KPIs per operating point)
    rng = np.random.default_rng(RANDOM_SEED)
    idx_batch = rng.integers(0, len(X_test), size=1000)
    X_batch = X_test[idx_batch]
    X_single = X_test[:1]

    speed_rows = []
    for model_name, target_dict in fitted_models.items():
        # Warm-up call
        for t in PRIMARY_TARGETS:
            _ = target_dict[t].predict(X_single)

        # Single-point latency (averaged over 50 calls)
        n_single_reps = 50
        t_s0 = time.perf_counter()
        for _ in range(n_single_reps):
            for t in PRIMARY_TARGETS:
                _ = target_dict[t].predict(X_single)
        single_ms = (time.perf_counter() - t_s0) * 1000.0 / n_single_reps

        # Batch latency (1,000 points, averaged over 10 calls -> per-point ms)
        n_batch_reps = 10
        t_b0 = time.perf_counter()
        for _ in range(n_batch_reps):
            for t in PRIMARY_TARGETS:
                _ = target_dict[t].predict(X_batch)
        batch_per_pt_ms = (time.perf_counter() - t_b0) * 1000.0 / (n_batch_reps * len(X_batch))

        speed_rows.append(
            {
                "Model": model_name,
                "Rigorous_ms_per_eval": round(rigorous_ms, 3),
                "Single_ms_per_eval": round(single_ms, 4),
                "Batch1000_ms_per_eval": round(batch_per_pt_ms, 5),
                "Speedup_Single": round(rigorous_ms / max(single_ms, 1e-6), 1),
                "Speedup_Batch1000": round(rigorous_ms / max(batch_per_pt_ms, 1e-7), 1),
            }
        )

    return rigorous_ms, pd.DataFrame(speed_rows)


def plot_parity_and_uncertainty(
    y_test_df: pd.DataFrame,
    gpr_preds: dict[str, tuple[np.ndarray, np.ndarray]],
    champion_name: str,
    champion_preds: dict[str, np.ndarray],
) -> None:
    """Create 2x2 parity plots with GPR 95% confidence intervals on unseen test points."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))

    for ax, target in zip(axes.ravel(), PRIMARY_TARGETS):
        y_true = y_test_df[target].to_numpy()
        y_pred = champion_preds[target]
        _, gpr_std = gpr_preds[target]

        r2 = r2_score(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

        # Plot GPR 95% CI bars if champion is GPR, otherwise overlay GPR uncertainty subtly
        if champion_name.startswith("GPR"):
            ci95 = 1.96 * gpr_std
            cov = float(np.mean(np.abs(y_true - y_pred) <= ci95))
            ax.errorbar(
                y_true,
                y_pred,
                yerr=ci95,
                fmt="o",
                markersize=4.5,
                color="#2563EB",
                ecolor="#93C5FD",
                elinewidth=1.0,
                alpha=0.75,
                label=f"Test points ± 95% CI (cov={cov:.1%})",
            )
        else:
            ax.scatter(y_true, y_pred, s=22, alpha=0.72, color="#2563EB", label="Test predictions")

        lo = min(y_true.min(), y_pred.min())
        hi = max(y_true.max(), y_pred.max())
        pad = 0.04 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "r--", lw=1.6, label="Ideal Parity (y = x)")

        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(TARGET_LABELS[target], fontweight="bold")
        ax.set_xlabel("Rigorous MESH Simulator (Ground Truth)")
        ax.set_ylabel(f"{champion_name} Surrogate Prediction")

        metrics_txt = f"R²   = {r2:.5f}\nMAE  = {mae:.5f}\nRMSE = {rmse:.5f}"
        ax.text(
            0.04,
            0.95,
            metrics_txt,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
        )
        ax.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(
        f"Champion Surrogate ({champion_name}) — Test Set Parity & Uncertainty (N_test = {len(y_test_df)})",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path = FIGURES_DIR / "02_surrogate_parity_and_uncertainty.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"    Saved figure: {out_path}")


def plot_comparison_and_speedup(df_bench: pd.DataFrame, df_speed: pd.DataFrame) -> None:
    """Plot side-by-side test R^2 comparison and log-scale speedup benchmark."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))

    # Left: Test R^2 across targets and surrogate families
    ax = axes[0]
    sns.barplot(
        data=df_bench,
        x="Target",
        y="R2",
        hue="Model",
        palette="viridis",
        ax=ax,
    )
    min_r2 = max(0.0, float(df_bench["R2"].min()) - 0.03)
    ax.set_ylim(min(min_r2, 0.90), 1.005)
    ax.set_title("Surrogate Test-Set Accuracy (R²) by Target KPI", fontweight="bold")
    ax.set_xlabel("Distillation Output Variable")
    ax.set_ylabel("Coefficient of Determination, R²")
    ax.legend(title="Surrogate Model", loc="lower left", fontsize=8.5)

    # Right: Batch Speedup Factor (log scale)
    ax2 = axes[1]
    df_sp_sorted = df_speed.sort_values("Speedup_Batch1000", ascending=True)
    bars = ax2.barh(
        df_sp_sorted["Model"],
        df_sp_sorted["Speedup_Batch1000"],
        color=["#0D9488", "#2563EB", "#7C3AED", "#EA580C"][: len(df_sp_sorted)],
        edgecolor="white",
    )
    ax2.set_xscale("log")
    ax2.set_title("Vectorized Batch Speedup vs. Rigorous MESH Solver", fontweight="bold")
    ax2.set_xlabel("Speedup Factor (× faster per evaluation, log scale)")
    ax2.set_ylabel("")
    for bar, val in zip(bars, df_sp_sorted["Speedup_Batch1000"]):
        ax2.text(
            val * 1.12,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:,.0f}×",
            va="center",
            ha="left",
            fontweight="bold",
            fontsize=9.5,
        )
    ax2.set_xlim(1, float(df_sp_sorted["Speedup_Batch1000"].max()) * 3.5)

    fig.tight_layout()
    out_path = FIGURES_DIR / "03_surrogate_comparison_speedup.png"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"    Saved figure: {out_path}")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1/5 - Loading converged MESH dataset and creating 80/20 train-test split...")
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLS].to_numpy(dtype=float)
    y_all = df[PRIMARY_TARGETS + AUX_TARGETS].copy()

    X_train, X_test, y_train_df, y_test_df = train_test_split(
        X, y_all, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )
    print(f"    Train samples: {len(X_train):,} | Test samples: {len(X_test):,}")

    print("2/5 - Training and evaluating 4 surrogate families across 4 primary KPIs...")
    factories = build_model_factories(len(FEATURE_COLS))
    fitted_models: dict[str, dict[str, object]] = {name: {} for name in factories}
    test_preds: dict[str, dict[str, np.ndarray]] = {name: {} for name in factories}
    gpr_preds_with_std: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    bench_rows = []

    for model_name, factory in factories.items():
        t_m0 = time.perf_counter()
        for target in PRIMARY_TARGETS:
            y_tr = y_train_df[target].to_numpy()
            y_te = y_test_df[target].to_numpy()

            model = factory()
            model.fit(X_train, y_tr)
            fitted_models[model_name][target] = model

            if model_name.startswith("GPR"):
                y_hat, y_std = predict_gpr_with_std(model, X_test)
                gpr_preds_with_std[target] = (y_hat, y_std)
                ci95_cov = float(np.mean(np.abs(y_te - y_hat) <= 1.96 * y_std))
            else:
                y_hat = model.predict(X_test)
                ci95_cov = np.nan

            test_preds[model_name][target] = y_hat
            mae = float(mean_absolute_error(y_te, y_hat))
            rmse = float(np.sqrt(mean_squared_error(y_te, y_hat)))
            r2 = float(r2_score(y_te, y_hat))

            bench_rows.append(
                {
                    "Model": model_name,
                    "Target": target,
                    "MAE": round(mae, 6),
                    "RMSE": round(rmse, 6),
                    "R2": round(r2, 6),
                    "GPR_95CI_Coverage": round(ci95_cov, 4) if np.isfinite(ci95_cov) else np.nan,
                }
            )
        print(f"    Finished {model_name:18s} in {time.perf_counter() - t_m0:.2f} s")

    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(REPORTS_DIR / "surrogate_benchmark.csv", index=False)

    # Identify overall champion by mean R^2 across primary targets
    mean_r2_by_model = df_bench.groupby("Model")["R2"].mean().sort_values(ascending=False)
    champion_name = str(mean_r2_by_model.index[0])

    print("\n--- SURROGATE ACCURACY BENCHMARK (TEST SET) ---")
    print(df_bench.to_string(index=False))
    print("\n--- MEAN TEST R² ACROSS ALL 4 PRIMARY KPIs ---")
    for m_name, val in mean_r2_by_model.items():
        tag = "  <-- CHAMPION" if m_name == champion_name else ""
        print(f"  {m_name:20s}: R² = {val:.5f}{tag}")

    print("\n3/5 - Benchmarking wall-clock speedup against rigorous MESH simulator...")
    rigorous_ms, df_speed = benchmark_speedup(X_test, fitted_models, n_rigorous_runs=50)
    df_speed.to_csv(REPORTS_DIR / "surrogate_speedup.csv", index=False)
    print("\n--- SURROGATE SPEEDUP BENCHMARK ---")
    print(df_speed.to_string(index=False))

    print("\n4/5 - Refitting champion + GPR uncertainty models on full clean dataset for deployment...")
    champ_factory = factories[champion_name]
    gpr_factory = factories["GPR (Matérn 5/2)"]
    all_targets = PRIMARY_TARGETS + AUX_TARGETS

    final_champion_models = {}
    final_gpr_models = {}
    for target in all_targets:
        y_full = df[target].to_numpy()
        m_champ = champ_factory()
        m_champ.fit(X, y_full)
        final_champion_models[target] = m_champ

        if champion_name.startswith("GPR"):
            final_gpr_models[target] = m_champ
        else:
            m_gpr = gpr_factory()
            m_gpr.fit(X, y_full)
            final_gpr_models[target] = m_gpr

    bundle = {
        "feature_cols": FEATURE_COLS,
        "primary_targets": PRIMARY_TARGETS,
        "aux_targets": AUX_TARGETS,
        "champion_name": champion_name,
        "champion_models": final_champion_models,
        "gpr_models": final_gpr_models,
        "benchmark_df": df_bench,
        "speedup_df": df_speed,
        "rigorous_ms_per_eval": rigorous_ms,
        "n_train_full": len(df),
    }
    bundle_path = MODELS_DIR / "surrogate_bundle.joblib"
    joblib.dump(bundle, bundle_path)
    print(f"    Saved surrogate bundle: {bundle_path}")

    print("5/5 - Generating parity, uncertainty, and speedup diagnostic figures...")
    plot_parity_and_uncertainty(
        y_test_df,
        gpr_preds_with_std,
        champion_name,
        test_preds[champion_name],
    )
    plot_comparison_and_speedup(df_bench, df_speed)
    print("\nStage 2 completed successfully.")


if __name__ == "__main__":
    main()