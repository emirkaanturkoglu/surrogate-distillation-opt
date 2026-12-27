"""
Stage 5: Interactive Streamlit + Plotly Dashboard for Surrogate-Assisted
Multi-Objective Distillation Optimization (14-Stage Methanol-Water Column).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure src/ is importable both locally and on Streamlit Community Cloud
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for p in (str(ROOT_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from simulator import ColumnConfig, simulate_column  # noqa: E402

BUNDLE_PATH = ROOT_DIR / "models" / "surrogate_bundle.joblib"
LHS_DATA_PATH = ROOT_DIR / "data" / "processed" / "distillation_dataset.csv"
PARETO_PATH = ROOT_DIR / "data" / "processed" / "pareto_verified.csv"
BENCH_CSV = ROOT_DIR / "reports" / "surrogate_benchmark.csv"
SPEED_CSV = ROOT_DIR / "reports" / "surrogate_speedup.csv"
VERIF_CSV = ROOT_DIR / "reports" / "pareto_verification_summary.csv"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

st.set_page_config(
    page_title="Surrogate-Assisted Distillation Optimizer",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading surrogate models...")
def load_bundle() -> dict:
    if not BUNDLE_PATH.exists():
        st.error(f"Surrogate bundle not found at {BUNDLE_PATH}. Run Stage 2 (`python src/train_surrogates.py`) first.")
        st.stop()
    return joblib.load(BUNDLE_PATH)


@st.cache_data(show_spinner="Loading LHS & verified Pareto datasets...")
def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    df_lhs = pd.read_csv(LHS_DATA_PATH)
    df_pareto = pd.read_csv(PARETO_PATH)
    return df_lhs, df_pareto


def predict_gpr_single(bundle: dict, x_vec: np.ndarray) -> tuple[dict[str, tuple[float, float]], float]:
    """Predict all targets + predictive std from GPR surrogate and measure latency [ms]."""
    t0 = time.perf_counter()
    preds: dict[str, tuple[float, float]] = {}
    X_in = x_vec.reshape(1, -1)
    for target, pipe in bundle["gpr_models"].items():
        X_scaled = pipe.named_steps["scaler"].transform(X_in)
        mean, std = pipe.named_steps["model"].predict(X_scaled, return_std=True)
        preds[target] = (float(mean[0]), float(std[0]))
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return preds, latency_ms


def build_pareto_figure(
    df_lhs: pd.DataFrame,
    df_pareto: pd.DataFrame,
    df_filtered: pd.DataFrame,
    selected_row: pd.Series | None,
    min_purity: float,
    max_qr: float,
) -> go.Figure:
    """Create interactive Plotly Pareto front with 95% CI, MESH points, and selected optimum."""
    fig = go.Figure()

    # Background feasible LHS points
    lhs_feas = df_lhs[df_lhs["hydraulic_feasible"].astype(bool)]
    fig.add_trace(
        go.Scatter(
            x=lhs_feas["Q_R_MW"],
            y=lhs_feas["x_D"],
            mode="markers",
            name=f"Feasible LHS Samples (n={len(lhs_feas)})",
            marker=dict(color="#CBD5E1", size=5.5, opacity=0.55),
            hovertemplate="<b>LHS Sample</b><br>Q_R: %{x:.3f} MW<br>x_D: %{y:.4f}<extra></extra>",
        )
    )

    # GPR 95% confidence band along Pareto front
    x_surr = df_pareto["Q_R_surr_MW"].to_numpy()
    y_upper = np.clip(df_pareto["x_D_surr"] + 1.96 * df_pareto["x_D_std"], 0.0, 1.0)
    y_lower = np.clip(df_pareto["x_D_surr"] - 1.96 * df_pareto["x_D_std"], 0.0, 1.0)

    fig.add_trace(
        go.Scatter(
            x=np.concatenate([x_surr, x_surr[::-1]]),
            y=np.concatenate([y_upper, y_lower[::-1]]),
            fill="toself",
            fillcolor="rgba(147, 197, 253, 0.30)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="GPR 95% Confidence Band",
        )
    )

    # Full NSGA-II surrogate front line
    fig.add_trace(
        go.Scatter(
            x=df_pareto["Q_R_surr_MW"],
            y=df_pareto["x_D_surr"],
            mode="lines",
            name="NSGA-II Surrogate Pareto Front",
            line=dict(color="#2563EB", width=2.4),
            hoverinfo="skip",
        )
    )

    # Filtered MESH-verified points meeting user specs
    if not df_filtered.empty:
        fig.add_trace(
            go.Scatter(
                x=df_filtered["Q_R_mesh_MW"],
                y=df_filtered["x_D_mesh"],
                mode="markers",
                name=f"MESH Verified — Spec Compliant (n={len(df_filtered)})",
                marker=dict(color="#DC2626", size=7.5, symbol="circle-open", line=dict(width=1.8)),
                customdata=np.stack(
                    [
                        df_filtered["reflux_ratio"],
                        df_filtered["distillate_ratio"],
                        df_filtered["p_top_bar"],
                        df_filtered["feed_stage"],
                        df_filtered["recovery_mesh"],
                        df_filtered["flood_mesh"],
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>Verified Pareto Point</b><br>"
                    "Q_R (MESH): %{x:.4f} MW<br>"
                    "x_D (MESH): %{y:.4f}<br>"
                    "R: %{customdata[0]:.3f} | D/F: %{customdata[1]:.3f}<br>"
                    "P_top: %{customdata[2]:.2f} bar | Feed Stage: %{customdata[3]:.0f}<br>"
                    "Recovery: %{customdata[4]:.4f} | Flooding: %{customdata[5]:.3f}<extra></extra>"
                ),
            )
        )

    # Highlight currently selected operating point
    if selected_row is not None:
        fig.add_trace(
            go.Scatter(
                x=[selected_row["Q_R_mesh_MW"]],
                y=[selected_row["x_D_mesh"]],
                mode="markers",
                name="Selected Operating Point",
                marker=dict(color="#059669", size=16, symbol="star", line=dict(width=1.4, color="#0F172A")),
                hovertemplate=(
                    "<b>SELECTED OPTIMUM</b><br>"
                    "Q_R: %{x:.4f} MW<br>x_D: %{y:.4f}<extra></extra>"
                ),
            )
        )

    # User constraint reference lines
    fig.add_hline(
        y=min_purity,
        line_dash="dot",
        line_color="#059669",
        annotation_text=f"Min Purity ≥ {min_purity:.3f}",
        annotation_position="bottom right",
    )
    fig.add_vline(
        x=max_qr,
        line_dash="dot",
        line_color="#EA580C",
        annotation_text=f"Max Q_R ≤ {max_qr:.2f} MW",
        annotation_position="top left",
    )

    fig.update_layout(
        title="Energy–Purity Pareto Front: GPR Surrogate vs. Rigorous MESH Verification",
        xaxis_title="Reboiler Heat Duty, Q_R (MW)  [Minimize]",
        yaxis_title="Distillate Methanol Purity, x_D (mol frac)  [Maximize]",
        height=520,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=75, b=40),
    )
    return fig


def main() -> None:
    bundle = load_bundle()
    df_lhs, df_pareto = load_datasets()
    df_bench = bundle["benchmark_df"]
    df_speed = bundle["speedup_df"]

    champ_name = bundle["champion_name"]
    gpr_speed_row = df_speed[df_speed["Model"] == champ_name].iloc[0]
    batch_speedup = float(gpr_speed_row["Speedup_Batch1000"])
    rigorous_ms = float(bundle["rigorous_ms_per_eval"])
    mean_r2 = float(df_bench[df_bench["Model"] == champ_name]["R2"].mean())

    # ===================== SIDEBAR =====================
    with st.sidebar:
        st.title("🧪 Surrogate Process Opt")
        st.caption("14-Stage Non-Ideal Methanol–Water Distillation Column (Wilson VLE + Non-CMO MESH)")
        st.divider()

        st.subheader("Process Specifications (Tab 1 Filter)")
        min_purity = st.slider("Min Distillate Purity, x_D (mol frac)", 0.940, 0.999, 0.985, step=0.001, format="%.3f")
        max_qr = st.slider("Max Reboiler Heat Duty, Q_R (MW)", 0.60, 2.60, 1.80, step=0.05, format="%.2f")
        min_rec = st.slider("Min Methanol Recovery (-)", 0.88, 0.94, 0.90, step=0.005, format="%.3f")
        max_flood = st.slider("Max Flooding Factor (-)", 0.40, 0.85, 0.85, step=0.05, format="%.2f")

        st.divider()
        st.subheader("System & Surrogate Summary")
        st.markdown(
            f"""
            - **Column:** 14 equilibrium stages, `F = 100 kmol/h`, `z_F = 0.50` MeOH
            - **Champion Surrogate:** `{champ_name}`
            - **Mean Test R² (4 KPIs):** `{mean_r2:.5f}`
            - **Batch Speedup vs. MESH:** `{batch_speedup:,.0f}×` (`{rigorous_ms:.1f} ms` → `{gpr_speed_row['Batch1000_ms_per_eval']:.4f} ms`)
            - **Pareto Verification:** `{int(df_pareto['mesh_converged'].sum())}/{len(df_pareto)}` MESH converged
            """
        )
        st.divider()
        st.markdown("Developed by **Emir Kaan Türkoğlu**  \nChemical Engineering & ML Portfolio")

    # ===================== HEADER =====================
    st.title("Surrogate-Assisted Multi-Objective Distillation Optimization")
    st.markdown(
        "Accelerating rigorous stage-by-stage **Methanol–Water** distillation simulation (Wilson VLE + non-CMO enthalpy balance + Souders-Brown hydraulics) "
        "using **Gaussian Process Regression (GPR)** with uncertainty quantification and **NSGA-II** Pareto optimization."
    )

    tab_pareto, tab_sandbox, tab_bench = st.tabs(
        [
            "🎯 Pareto Front Explorer",
            "⚡ Live Surrogate vs. Physics Sandbox",
            "📊 Benchmarks & Verification Audit",
        ]
    )

    # ===================== TAB 1: PARETO FRONT EXPLORER =====================
    with tab_pareto:
        mask = (
            (df_pareto["mesh_converged"])
            & (df_pareto["x_D_mesh"] >= min_purity)
            & (df_pareto["Q_R_mesh_MW"] <= max_qr)
            & (df_pareto["recovery_mesh"] >= min_rec)
            & (df_pareto["flood_mesh"] <= max_flood)
        )
        df_filt = df_pareto[mask].sort_values("Q_R_mesh_MW").reset_index(drop=True)

        if df_filt.empty:
            st.warning(
                "No Pareto points satisfy all active sidebar specifications simultaneously. "
                "Try relaxing `Min Distillate Purity`, raising `Max Reboiler Heat Duty`, or lowering `Min Methanol Recovery`."
            )
            selected_row = None
        else:
            st.success(
                f"**{len(df_filt)} verified Pareto-optimal operating points** satisfy your current specifications. "
                "Use the slider below to inspect any point along the energy–purity trade-off."
            )
            pt_idx = st.slider(
                "Select operating point along filtered Pareto front (0 = Lowest Energy → Max = Highest Purity)",
                min_value=0,
                max_value=len(df_filt) - 1,
                value=min(len(df_filt) // 2, len(df_filt) - 1),
            )
            selected_row = df_filt.iloc[pt_idx]

        fig_pareto = build_pareto_figure(df_lhs, df_pareto, df_filt, selected_row, min_purity, max_qr)
        st.plotly_chart(fig_pareto, use_container_width=True)

        if selected_row is not None:
            st.subheader("Selected Pareto Operating Point — Verified MESH Performance")
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric(
                "Reboiler Duty (Q_R)",
                f"{selected_row['Q_R_mesh_MW']:.3f} MW",
                f"Surr err: {(selected_row['Q_R_surr_MW'] - selected_row['Q_R_mesh_MW'])*1000:+.1f} kW",
                delta_color="off",
            )
            c2.metric(
                "Distillate Purity (x_D)",
                f"{selected_row['x_D_mesh']:.4f}",
                f"±{1.96 * selected_row['x_D_std']:.4f} (95% CI)",
                delta_color="off",
            )
            c3.metric(
                "Methanol Recovery",
                f"{selected_row['recovery_mesh'] * 100:.2f}%",
                f"x_B = {selected_row['x_B_mesh']:.4f}",
                delta_color="off",
            )
            c4.metric(
                "Flooding Factor",
                f"{selected_row['flood_mesh']:.3f}",
                f"Margin: {(0.85 - selected_row['flood_mesh']):.3f}",
                delta_color="off",
            )
            c5.metric(
                "Reboiler Temp (T_reb)",
                f"{selected_row['T_reb_mesh_K']:.1f} K",
                f"{selected_row['T_reb_mesh_K'] - 273.15:.1f} °C",
                delta_color="off",
            )

            col_dec, col_ver = st.columns([1.0, 1.15])
            with col_dec:
                st.markdown("##### Optimal Manipulated Variables (Setpoints)")
                df_setpoints = pd.DataFrame(
                    {
                        "Decision Variable": [
                            "Reflux Ratio, R (-)",
                            "Distillate-to-Feed Ratio, D/F (-)",
                            "Top Column Pressure, P_top (bar)",
                            "Feed Thermal Quality, q (-)",
                            "Feed Tray Location (Stage #)",
                        ],
                        "Optimal Value": [
                            f"{selected_row['reflux_ratio']:.4f}",
                            f"{selected_row['distillate_ratio']:.4f}",
                            f"{selected_row['p_top_bar']:.3f}",
                            f"{selected_row['feed_quality']:.3f}",
                            f"Stage {int(selected_row['feed_stage'])} / 14",
                        ],
                    }
                )
                st.dataframe(df_setpoints, use_container_width=True, hide_index=True)

            with col_ver:
                st.markdown("##### Surrogate vs. Rigorous MESH Verification")
                df_cmp = pd.DataFrame(
                    {
                        "KPI": ["Q_R (MW)", "x_D (mol frac)", "Methanol Recovery (-)", "Flooding Factor (-)"],
                        "GPR Surrogate": [
                            f"{selected_row['Q_R_surr_MW']:.4f} ± {1.96 * selected_row['Q_R_std_MW']:.4f}",
                            f"{selected_row['x_D_surr']:.5f} ± {1.96 * selected_row['x_D_std']:.5f}",
                            f"{selected_row['recovery_surr']:.5f} ± {1.96 * selected_row['recovery_std']:.5f}",
                            f"{selected_row['flood_surr']:.4f} ± {1.96 * selected_row['flood_std']:.4f}",
                        ],
                        "Rigorous MESH": [
                            f"{selected_row['Q_R_mesh_MW']:.4f}",
                            f"{selected_row['x_D_mesh']:.5f}",
                            f"{selected_row['recovery_mesh']:.5f}",
                            f"{selected_row['flood_mesh']:.4f}",
                        ],
                        "Abs Error": [
                            f"{selected_row['err_Q_R_MW']*1000:.2f} kW",
                            f"{selected_row['err_x_D']:.5f}",
                            f"{selected_row['err_recovery']:.5f}",
                            f"{selected_row['err_flood']:.4f}",
                        ],
                    }
                )
                st.dataframe(df_cmp, use_container_width=True, hide_index=True)

            with st.expander("View & Download All Filtered Verified Pareto Points"):
                cols_show = [
                    "regime", "reflux_ratio", "distillate_ratio", "p_top_bar",
                    "feed_quality", "feed_stage", "Q_R_mesh_MW", "x_D_mesh",
                    "recovery_mesh", "flood_mesh", "T_reb_mesh_K",
                ]
                st.dataframe(df_filt[cols_show].round(4), use_container_width=True, hide_index=True)
                st.download_button(
                    label="Download Filtered Pareto Front (CSV)",
                    data=df_filt.to_csv(index=False).encode("utf-8"),
                    file_name="pareto_verified_filtered.csv",
                    mime="text/csv",
                )

    # ===================== TAB 2: LIVE SURROGATE VS PHYSICS SANDBOX =====================
    with tab_sandbox:
        st.subheader("Interactive What-If Sandbox: Instant GPR Surrogate vs. Live Rigorous MESH Solver")
        st.markdown(
            "Adjust any of the 5 operating variables below to compare the **GPR surrogate prediction (± 95% CI)** "
            "directly against a live execution of the **rigorous stage-by-stage MESH distillation simulator**."
        )

        s1, s2, s3, s4, s5 = st.columns(5)
        with s1:
            r_in = st.slider("Reflux Ratio, R", 0.80, 5.00, 1.51, step=0.05)
        with s2:
            df_in = st.slider("Distillate Ratio, D/F", 0.42, 0.58, 0.452, step=0.002, format="%.3f")
        with s3:
            p_in = st.slider("Top Pressure, P_top (bar)", 1.00, 3.00, 1.07, step=0.05)
        with s4:
            q_in = st.slider("Feed Quality, q", 0.80, 1.20, 0.81, step=0.02)
        with s5:
            nf_in = st.slider("Feed Stage (#)", 4, 11, 11, step=1)

        x_query = np.array([r_in, df_in, p_in, q_in, float(nf_in)], dtype=float)
        surr_preds, surr_ms = predict_gpr_single(bundle, x_query)
        mesh_res = simulate_column(
            reflux_ratio=r_in,
            distillate_ratio=df_in,
            p_top_bar=p_in,
            feed_quality=q_in,
            feed_stage=int(nf_in),
            cfg=ColumnConfig(),
        )

        mesh_ms = float(mesh_res.get("runtime_ms", np.nan))
        live_speedup = mesh_ms / max(surr_ms, 1e-4)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("GPR Surrogate Latency", f"{surr_ms:.2f} ms", "6 targets + std", delta_color="off")
        m2.metric("Rigorous MESH Latency", f"{mesh_ms:.2f} ms", f"{mesh_res.get('n_iters', 0)} MESH iters", delta_color="off")
        m3.metric("Live Single-Run Speedup", f"{live_speedup:.1f}×", f"Batch: {batch_speedup:,.0f}×", delta_color="off")
        if mesh_res.get("converged"):
            hyd_ok = bool(mesh_res["hydraulic_feasible"])
            m4.metric("Physical Status", "Converged", "Hydraulically Safe" if hyd_ok else "FLOODING VIOLATED", delta_color="normal" if hyd_ok else "inverse")
        else:
            m4.metric("Physical Status", "Non-Converged", str(mesh_res.get("fail_reason")), delta_color="inverse")

        if not mesh_res.get("converged"):
            st.error(
                f"Rigorous MESH solver failed to converge (`{mesh_res.get('fail_reason')}`) at this operating point — "
                "demonstrating why rigorous simulators frequently stall in extreme regimes, while the surrogate still provides a smooth estimate."
            )

        rows_sb = []
        kpi_map = [
            ("Reboiler Duty, Q_R (MW)", "Q_R_MW", "Q_R_MW"),
            ("Condenser Duty, Q_C (MW)", "Q_C_MW", "Q_C_MW"),
            ("Distillate Purity, x_D (mol frac)", "x_D", "x_D"),
            ("Methanol Recovery (-)", "meoh_recovery", "meoh_recovery"),
            ("Flooding Factor (-)", "flood_factor", "flood_factor"),
            ("Reboiler Temp, T_reb (K)", "T_reb_K", "T_reb_K"),
        ]
        for label, s_key, m_key in kpi_map:
            s_val, s_std = surr_preds[s_key]
            m_val = float(mesh_res[m_key]) if mesh_res.get("converged") else np.nan
            err = abs(s_val - m_val) if np.isfinite(m_val) else np.nan
            rows_sb.append(
                {
                    "Output KPI": label,
                    "GPR Surrogate Mean": round(s_val, 5),
                    "GPR ±95% CI": f"± {1.96 * s_std:.5f}",
                    "Rigorous MESH (Live)": round(m_val, 5) if np.isfinite(m_val) else "N/A",
                    "Absolute Error": round(err, 5) if np.isfinite(err) else "N/A",
                }
            )
        st.dataframe(pd.DataFrame(rows_sb), use_container_width=True, hide_index=True)

        # Hydraulic & Recovery visual gauge bar
        fl_val = float(mesh_res["flood_factor"]) if mesh_res.get("converged") else surr_preds["flood_factor"][0]
        rec_val = float(mesh_res["meoh_recovery"]) if mesh_res.get("converged") else surr_preds["meoh_recovery"][0]
        xd_val = float(mesh_res["x_D"]) if mesh_res.get("converged") else surr_preds["x_D"][0]

        g1, g2 = st.columns(2)
        with g1:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=fl_val,
                    number={"valueformat": ".3f"},
                    title={"text": "Souders-Brown Flooding Factor (Limit ≤ 0.85)"},
                    gauge={
                        "axis": {"range": [0, 1.2]},
                        "bar": {"color": "#DC2626" if fl_val > 0.85 else "#059669"},
                        "steps": [
                            {"range": [0, 0.70], "color": "#DCFCE7"},
                            {"range": [0.70, 0.85], "color": "#FEF9C3"},
                            {"range": [0.85, 1.20], "color": "#FEE2E2"},
                        ],
                        "threshold": {"line": {"color": "#DC2626", "width": 4}, "thickness": 0.8, "value": 0.85},
                    },
                )
            )
            fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=55, b=15))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with g2:
            fig_bar = go.Figure(
                go.Bar(
                    x=["Distillate Purity (x_D)", "Methanol Recovery"],
                    y=[xd_val * 100.0, rec_val * 100.0],
                    marker_color=["#2563EB", "#0D9488"],
                    text=[f"{xd_val * 100:.2f}%", f"{rec_val * 100:.2f}%"],
                    textposition="outside",
                )
            )
            fig_bar.add_hline(y=90.0, line_dash="dash", line_color="#EA580C", annotation_text="90% Target")
            fig_bar.update_layout(
                title="Separation Performance (%)",
                yaxis=dict(range=[75, 105], title="Percentage (%)"),
                height=280,
                margin=dict(l=20, r=20, t=55, b=15),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    # ===================== TAB 3: BENCHMARKS & VERIFICATION AUDIT =====================
    with tab_bench:
        st.subheader("1. Surrogate Model Accuracy & Speedup Benchmarks")
        b1, b2 = st.columns([1.25, 1.0])
        with b1:
            if BENCH_CSV.exists():
                st.dataframe(pd.read_csv(BENCH_CSV), use_container_width=True, hide_index=True)
            else:
                st.dataframe(df_bench, use_container_width=True, hide_index=True)
        with b2:
            fig_sp = px.bar(
                df_speed.sort_values("Speedup_Batch1000"),
                x="Speedup_Batch1000",
                y="Model",
                orientation="h",
                log_x=True,
                text="Speedup_Batch1000",
                color="Model",
                title="Batch Speedup Factor vs. Rigorous MESH (Log Scale)",
                labels={"Speedup_Batch1000": "Speedup Factor (× faster)"},
            )
            fig_sp.update_traces(texttemplate="%{text:,.0f}×", textposition="outside")
            fig_sp.update_layout(showlegend=False, height=340, margin=dict(l=10, r=40, t=50, b=30))
            st.plotly_chart(fig_sp, use_container_width=True)

        st.subheader("2. Surrogate-to-Physics Pareto Verification Audit")
        if VERIF_CSV.exists():
            st.dataframe(pd.read_csv(VERIF_CSV), use_container_width=True, hide_index=True)

        st.subheader("3. Engineering & Optimization Diagnostic Figures")
        fig_list = [
            ("01_doe_design_space.png", "Stage 1: Latin Hypercube Sampling (LHS) Design Space & Hydraulic Regimes"),
            ("02_surrogate_parity_and_uncertainty.png", "Stage 2: Champion GPR Parity Plots & 95% Confidence Interval Calibration"),
            ("03_surrogate_comparison_speedup.png", "Stage 2: Surrogate Accuracy (R²) & Wall-Clock Speedup Benchmark"),
            ("04_pareto_front_verification.png", "Stages 3–4: NSGA-II Pareto Front & Surrogate-to-Physics Residuals"),
            ("05_pareto_decision_variables.png", "Stages 3–4: Optimal Operating Policy Along the Pareto Front"),
        ]
        for fname, caption in fig_list:
            fpath = FIGURES_DIR / fname
            if fpath.exists():
                st.image(str(fpath), caption=caption, use_container_width=True)


if __name__ == "__main__":
    main()