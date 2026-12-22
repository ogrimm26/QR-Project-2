"""ALPHAFORGE research overview and first experiment dashboard."""
from io import BytesIO
import hashlib
import json
import tempfile
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import requests
from alphaforge.hypotheses import HYPOTHESES
from alphaforge.h24_l2_imbalance import run_h24_l2_imbalance_suite
from alphaforge.bybit_panel_audit import audit_bybit_microstructure_panel
from alphaforge.research_registry import register_manifest, validate_manifest
from alphaforge.experiment_ledger import (
    configuration_hash, ledger_test_results, list_runs, list_trials,
    preregister_trial, record_trial_event, register_run,
)
from alphaforge.execution import simulate_execution
from alphaforge.experiments import run_entropy_experiment
from alphaforge.h03_event_clustering import run_event_clustering_experiment
from alphaforge.h04_impact_convexity import run_impact_convexity_experiment
from alphaforge.h07_response_kernel import run_response_kernel_experiment
from alphaforge.h01_liquidity_recovery import run_recovery_asymmetry_experiment
from alphaforge.h09_shock_recovery import run_shock_recovery_experiment
from alphaforge.h06_liquidity_volatility import run_liquidity_volatility_experiment
from alphaforge.h11_symbolic_discovery import run_symbolic_discovery
from alphaforge.h12_microstructure_transfer import run_microstructure_transfer_experiment
from alphaforge.h14_forecast_disagreement import run_forecast_disagreement_experiment
from alphaforge.h15_mechanism_ensemble import run_mechanism_ensemble_experiment
from alphaforge.h05_fragmentation_leadlag import build_fragmentation_leadlag_features
from alphaforge.h08_entropy_imbalance import build_entropy_imbalance_features
from alphaforge.h13_liquidity_replenishment import build_replenishment_features
from alphaforge.h10_state_transitions import run_state_transition_experiment
from alphaforge.h16_intraday_seasonality import run_intraday_seasonality_experiment
from alphaforge.h17_liquidity_commonality import run_liquidity_commonality_experiment
from alphaforge.h18_message_pressure import build_message_pressure_features
from alphaforge.h19_world_order_flow import build_world_order_flow_features
from alphaforge.h21_flow_regime import build_flow_regime_features, run_flow_regime_suite
from alphaforge.h25_depth_shell_suite import run_h25_depth_shell_suite
from alphaforge.h25_runner import run_h25_multi_symbol
from alphaforge.public_data import fetch_fred_series, fetch_yahoo_history, metadata_json
from alphaforge.macro_features import build_macro_market_panel
from alphaforge.macro_experiment import run_macro_financial_experiment
from alphaforge.statistics import block_bootstrap_ic_sensitivity
from alphaforge.selection_bias import (
    deflated_sharpe_ratio, probabilistic_sharpe_ratio,
    probability_of_backtest_overfitting, white_reality_check,
)

st.set_page_config(page_title="ALPHAFORGE | Research Lab", page_icon="⌁", layout="wide")

@st.cache_data(show_spinner=False, max_entries=8)
def read_uploaded_frame(payload: bytes, filename: str) -> pd.DataFrame:
    """Cache upload parsing by content so widget reruns stay responsive."""
    if filename.lower().endswith(".parquet"):
        return pd.read_parquet(BytesIO(payload))
    return pd.read_csv(BytesIO(payload))


def register_dashboard_run(path: str, config: dict, metrics: dict, notes: str) -> dict:
    """Bind a dashboard result only to an exact preregistered, explicitly started trial."""
    normalized_config = dict(config)
    normalized_config.setdefault("evidence_stage", "exploratory")
    digest = configuration_hash(normalized_config)
    matches = [
        trial for trial in list_trials(path)
        if trial["config_hash"] == digest
        and trial["latest_event"] == "started"
    ]
    if matches:
        trial = matches[-1]
        result = register_run(
            path, config, metrics, notes=notes, trial_id=trial["trial_id"]
        )
        st.success(
            f"Run linked to preregistered trial {trial['trial_id'][:12]} "
            f"in family {trial['family_id']}."
        )
        return result
    result = register_run(
        path, config, metrics, status="exploratory_unregistered",
        notes=f"LEGACY / UNREGISTERED: {notes}",
    )
    st.warning(
        "No exact preregistered trial with a recorded started event matched "
        "this configuration. The run was retained as exploratory_unregistered "
        "and is excluded from preregistered-family claims."
    )
    return result

def render_oos_diagnostics(report: dict, title: str, paired_key: str) -> None:
    """Render pooled OOS IC with uncertainty and paired incremental IC."""
    results = pd.DataFrame(report.get("results", []))
    if not results.empty and {"family", "spearman_ic", "ic_ci_lower", "ic_ci_upper"}.issubset(results.columns):
        results["ic_ci_plus"] = (results["ic_ci_upper"] - results["spearman_ic"]).clip(lower=0)
        results["ic_ci_minus"] = (results["spearman_ic"] - results["ic_ci_lower"]).clip(lower=0)
        figure = px.bar(
            results, x="family", y="spearman_ic",
            error_y="ic_ci_plus", error_y_minus="ic_ci_minus",
            title=f"{title} · pooled OOS Spearman IC (95% block-bootstrap CI)",
            labels={"family": "Feature family", "spearman_ic": "Spearman IC"},
            hover_data=["observations", "fold_ic_mean", "positive_fold_fraction", "bh_q_value"],
        )
        figure.add_hline(y=0, line_dash="dash", opacity=0.6)
        st.plotly_chart(figure, use_container_width=True)
        st.dataframe(results, use_container_width=True, hide_index=True)
    paired = pd.DataFrame(report.get(paired_key, []))
    if not paired.empty:
        paired["ci_plus"] = (paired["delta_ic_ci_upper"] - paired["delta_spearman_ic"]).clip(lower=0)
        paired["ci_minus"] = (paired["delta_spearman_ic"] - paired["delta_ic_ci_lower"]).clip(lower=0)
        figure = px.bar(
            paired, x="delta_spearman_ic", y="challenger", orientation="h",
            error_x="ci_plus", error_x_minus="ci_minus",
            title=f"{title} · incremental IC versus baseline (paired block bootstrap)",
            labels={"challenger": "Challenger", "delta_spearman_ic": "Δ Spearman IC"},
            hover_data=["observations", "delta_ic_ci_lower", "delta_ic_ci_upper"],
        )
        figure.add_vline(x=0, line_dash="dash", opacity=0.6)
        st.plotly_chart(figure, use_container_width=True)

st.markdown("""<style>.block-container{max-width:1500px;padding-top:1.5rem;padding-bottom:4rem}[data-testid="stMetric"]{background:rgba(114,224,193,.055);border:1px solid rgba(114,224,193,.16);padding:1rem;border-radius:12px}[data-testid="stPlotlyChart"]{border:1px solid rgba(128,128,128,.14);border-radius:12px;padding:.3rem}section[data-testid="stSidebar"]{border-right:1px solid rgba(128,128,128,.16)}.af-hero{padding:1.3rem 1.5rem;border:1px solid rgba(114,224,193,.2);border-radius:16px;background:linear-gradient(115deg,rgba(114,224,193,.10),rgba(114,224,193,.015));margin-bottom:1.2rem}.af-eyebrow{color:#72e0c1;font-size:.76rem;letter-spacing:.16em;text-transform:uppercase;font-weight:700}</style><div class="af-hero"><div class="af-eyebrow">Quantitative research workstation</div><h1 style="margin:.35rem 0">ALPHAFORGE</h1><div>From falsifiable mechanism to reproducible out-of-sample evidence.</div></div>""",unsafe_allow_html=True)
with st.sidebar:
    st.markdown("## ALPHAFORGE")
    st.caption("Research navigation")
    st.markdown("[Hypothesis map](#hypothesis-map) · [Trade experiments](#experiment-01-trade-sign-entropy)")
    st.markdown("[Daily research](#daily-data-research) · [Execution lab](#execution-laboratory-common-cost-model)")
    st.divider()
    st.caption("Evidence standard")
    st.markdown("No result without provenance · Walk-forward OOS · Costs · Falsification · Multiple-testing control")
st.caption("Information-driven · nonlinear · event-aware alpha research")
c1, c2, c3 = st.columns(3)
c1.metric("Research hypotheses", len(HYPOTHESES))
c2.metric("Daily-data candidates", sum(h.data_tier in {"daily_ohlcv", "multi_asset", "macro_market"} for h in HYPOTHESES))
c3.metric("Specialised data gates", sum(h.data_tier in {"order_book", "multi_venue", "order_messages", "currency_order_flow"} for h in HYPOTHESES))
st.markdown("### Research thesis")
st.write("Predictability may reside not only in price direction, but in how liquidity absorbs shocks, how order flow becomes concentrated, and how these dynamics change across market states.")

st.markdown('<div id="hypothesis-map"></div>', unsafe_allow_html=True)
st.markdown("### Hypothesis map")
data = pd.DataFrame([{"ID": h.id, "Hypothesis": h.title, "Data tier": h.data_tier,
                      "Horizon": h.horizon, "Status": h.status} for h in HYPOTHESES])
tier = st.multiselect("Data requirements", sorted(data["Data tier"].unique()),
                      default=sorted(data["Data tier"].unique()))
st.dataframe(data[data["Data tier"].isin(tier)], use_container_width=True, hide_index=True)
counts = data["Data tier"].value_counts().rename_axis("Data tier").reset_index(name="Hypotheses")
st.plotly_chart(px.bar(counts, y="Data tier", x="Hypotheses", orientation="h", text_auto=True,
                       title="Research coverage by data requirement",
                       labels={"Data tier": "Required data", "Hypotheses": "Hypothesis count"}), use_container_width=True)

st.divider()
st.markdown('<div id="experiment-01-trade-sign-entropy"></div>', unsafe_allow_html=True)
st.markdown("## Experiment 01 · Trade-sign entropy")
st.write("Does the concentration and unpredictability of buyer- versus seller-initiated trades add predictive information beyond momentum and order-flow imbalance?")
st.caption("Upload timestamped trade prints with columns timestamp, price, size, side (+1 buyer-initiated / -1 seller-initiated). Or fetch a recent public sample using the repository script.")
uploaded = st.file_uploader("Trade data (.csv or .parquet)", type=["csv", "parquet"])
if uploaded is not None:
    try:
        raw = read_uploaded_frame(uploaded.getvalue(), uploaded.name)
        left, middle, right = st.columns(3)
        bar_seconds = left.selectbox("Bar width (seconds)", [10, 30, 60, 120], index=2)
        horizon = middle.selectbox("Forecast horizon (bars)", [1, 2, 5], index=0)
        folds = right.selectbox("Walk-forward folds", [3, 4, 5], index=1)
        if st.button("Run H02 experiment", type="primary"):
            with st.spinner("Aggregating trades and fitting fold-isolated models..."):
                predictions, report = run_entropy_experiment(
                    raw, bar_seconds=bar_seconds, horizon=horizon,
                    n_splits=folds, min_train_bars=50)
            if report["status"] != "completed":
                st.warning(f"Insufficient sample: {report}")
            else:
                result = pd.DataFrame(report["results"])
                st.session_state["h02_results"] = result
                st.session_state["h02_predictions"] = predictions
                st.session_state["h02_report"] = report
                st.session_state["h02_source_hash"] = hashlib.sha256(uploaded.getvalue()).hexdigest()
                st.session_state["h02_config"] = {"hypothesis_id": "H02", "dataset_name": uploaded.name, "dataset_sha256": st.session_state["h02_source_hash"], "bar_seconds": bar_seconds, "forecast_horizon_bars": horizon, "walk_forward_folds": folds, "model_families": ["ridge", "hist_gradient_boosting"], "target": report.get("target"), "decision_time": report.get("decision_time"), "fold_embargo_bars": report.get("fold_embargo_bars"), "random_seeds": report.get("random_seeds"), "feature_families": report.get("feature_families")}
        if "h02_results" in st.session_state and st.session_state.get("h02_source_hash") == hashlib.sha256(uploaded.getvalue()).hexdigest():
            st.markdown("### Out-of-sample comparison")
            st.dataframe(st.session_state["h02_results"], use_container_width=True, hide_index=True)
            chart = st.session_state["h02_results"].copy()
            chart["model_family"] = chart["family"] + " · " + chart["model"]
            chart["ic_ci_plus"] = (chart["ic_ci_upper"] - chart["spearman_ic"]).clip(lower=0)
            chart["ic_ci_minus"] = (chart["spearman_ic"] - chart["ic_ci_lower"]).clip(lower=0)
            st.plotly_chart(px.bar(chart, x="model_family", y="spearman_ic",
                                   error_y="ic_ci_plus", error_y_minus="ic_ci_minus",
                                   title="Pooled walk-forward Spearman IC · 95% block-bootstrap CI",
                                   labels={"spearman_ic": "Spearman IC", "model_family": "Feature family · model"},
                                   hover_data=["observations", "directional_accuracy", "ic_ci_lower", "ic_ci_upper", "bh_q_value"]),
                            use_container_width=True)
            st.download_button("Download predictions",
                st.session_state["h02_predictions"].to_csv(index=False),
                file_name="h02_oos_predictions.csv", mime="text/csv")
            st.markdown("### Dependence sensitivity · moving-block length")
            st.caption(
                "Re-estimates the paired OOS IC interval across block lengths. "
                "The grid must be at least as long as the forward-label horizon; "
                "this is a sensitivity diagnostic, not a block-length selector."
            )
            oos_predictions = st.session_state["h02_predictions"]
            minimum_axis = int(oos_predictions.groupby(
                ["family", "model"]
            ).size().min())
            block_options = [
                length for length in (5, 10, 20, 40, 80)
                if horizon <= length <= minimum_axis
            ]
            if not block_options and horizon <= minimum_axis:
                block_options = [horizon]
            selected_blocks = st.multiselect(
                "Moving-block lengths (bars)",
                options=block_options,
                default=block_options[:min(3, len(block_options))],
                key="h02_sensitivity_blocks",
            )
            if st.button("Run block-length sensitivity", disabled=not selected_blocks):
                sensitivity_rows = []
                with st.spinner("Resampling OOS timestamp series across block lengths..."):
                    for (family, model_name), group in oos_predictions.groupby(
                        ["family", "model"], sort=True
                    ):
                        diagnostics = block_bootstrap_ic_sensitivity(
                            group["prediction"].to_numpy(dtype=float),
                            group["target"].to_numpy(dtype=float),
                            block_lengths=selected_blocks,
                            horizon=horizon,
                            n_bootstrap=300,
                            random_state=19,
                        )
                        for diagnostic in diagnostics:
                            sensitivity_rows.append({
                                "family": family,
                                "model": model_name,
                                **diagnostic,
                            })
                st.session_state["h02_sensitivity"] = pd.DataFrame(sensitivity_rows)
            if "h02_sensitivity" in st.session_state:
                sensitivity = st.session_state["h02_sensitivity"]
                sensitivity = sensitivity.loc[
                    sensitivity["block_length"].isin(selected_blocks)
                ]
                if not sensitivity.empty:
                    st.dataframe(
                        sensitivity, use_container_width=True, hide_index=True
                    )
                    st.plotly_chart(
                        px.line(
                            sensitivity,
                            x="block_length",
                            y=["lower", "estimate", "upper"],
                            color="family",
                            line_dash="model",
                            markers=True,
                            title="OOS Spearman IC · sensitivity to moving-block length",
                            labels={
                                "block_length": "Block length (bars)",
                                "value": "Spearman IC",
                                "variable": "Interval component",
                            },
                        ),
                        use_container_width=True,
                    )
                    st.download_button(
                        "Download block-length sensitivity",
                        sensitivity.to_csv(index=False),
                        file_name="h02_block_length_sensitivity.csv",
                        mime="text/csv",
                    )
            st.warning("Research diagnostic only. This is not a cost-adjusted trading backtest. Recent exchange samples are short, non-stationary and not representative of a full historical universe.")
        st.divider()
        st.markdown("## Experiment 02 · State-conditioned event clustering (H03)")
        st.write("Do bursts of trading activity predict returns differently when contemporaneous price impact is low relative to its recent baseline?")
        st.caption("Resilience is proxied from trades; it is not observed order-book depth or replenishment.")
        decay_seconds = st.select_slider("Event-intensity decay (seconds)", options=[60, 120, 300, 600, 1200], value=300)
        if st.button("Run H03 experiment"):
            with st.spinner("Building event states and fitting walk-forward models..."):
                h03_predictions, h03_report = run_event_clustering_experiment(
                    raw, bar_seconds=bar_seconds, horizon=horizon,
                    n_splits=folds, min_train_bars=50,
                    decay_seconds=decay_seconds)
            if h03_report["status"] != "completed":
                st.warning(f"Insufficient sample: {h03_report}")
            else:
                st.session_state["h03_results"] = pd.DataFrame(h03_report["results"])
                st.session_state["h03_predictions"] = h03_predictions
        if "h03_results" in st.session_state:
            st.markdown("### H03 out-of-sample comparison")
            st.dataframe(st.session_state["h03_results"], use_container_width=True, hide_index=True)
            st.plotly_chart(px.bar(st.session_state["h03_results"], x="family", y="spearman_ic",
                                   title="H03 pooled walk-forward Spearman IC",
                                   hover_data=["observations", "directional_accuracy", "bh_q_value"]),
                            use_container_width=True)
            st.download_button("Download H03 predictions",
                st.session_state["h03_predictions"].to_csv(index=False),
                file_name="h03_oos_predictions.csv", mime="text/csv")
        st.divider()
        st.markdown("## Experiment 03 · Impact convexity (H04)")
        st.write("Does a trailing nonlinear price-impact response add predictive information beyond linear order-flow imbalance?")
        impact_window = st.select_slider("Impact estimation window (bars)", options=[10, 20, 30, 60], value=30)
        if st.button("Run H04 experiment"):
            with st.spinner("Estimating trailing impact curvature and fitting walk-forward models..."):
                h04_predictions, h04_report = run_impact_convexity_experiment(
                    raw, bar_seconds=bar_seconds, horizon=horizon,
                    n_splits=folds, min_train_bars=50,
                    impact_window=impact_window)
            if h04_report["status"] != "completed":
                st.warning(f"Insufficient sample: {h04_report}")
            else:
                st.session_state["h04_results"] = pd.DataFrame(h04_report["results"])
                st.session_state["h04_predictions"] = h04_predictions
        if "h04_results" in st.session_state:
            st.markdown("### H04 out-of-sample comparison")
            st.dataframe(st.session_state["h04_results"], use_container_width=True, hide_index=True)
            st.plotly_chart(px.bar(st.session_state["h04_results"], x="family", y="spearman_ic",
                                   title="H04 pooled walk-forward Spearman IC",
                                   hover_data=["observations", "directional_accuracy", "bh_q_value"]),
                            use_container_width=True)
            st.download_button("Download H04 predictions",
                st.session_state["h04_predictions"].to_csv(index=False),
                file_name="h04_oos_predictions.csv", mime="text/csv")

        st.divider()
        st.markdown("## Experiment 04 · Response-kernel term structure (H07)")
        st.write("Does the lagged response profile of signed-flow innovations contain information beyond current flow, momentum and volatility?")
        st.caption("Kernel coefficients are rolling reduced-form slopes estimated only from flow/return pairs observable by each bar close. Bars are event-time, not equally spaced clock-time.")
        kernel_col1, kernel_col2 = st.columns(2)
        kernel_lags = kernel_col1.selectbox("Response lags", [3, 4, 6, 8, 10], index=2)
        kernel_window = kernel_col2.selectbox("Kernel estimation window (bars)", [60, 90, 120, 180, 240], index=2)
        if st.button("Run H07 experiment"):
            with st.spinner("Estimating rolling response kernels and fitting walk-forward models..."):
                h07_predictions, h07_report = run_response_kernel_experiment(
                    raw, bar_seconds=bar_seconds, horizon=horizon,
                    n_splits=folds, min_train_bars=50,
                    kernel_lags=kernel_lags, estimation_window=kernel_window)
            if h07_report["status"] != "completed":
                st.warning(f"Insufficient sample: {h07_report}")
            else:
                st.session_state["h07_results"] = pd.DataFrame(h07_report["results"])
                st.session_state["h07_predictions"] = h07_predictions
        if "h07_results" in st.session_state:
            st.markdown("### H07 out-of-sample comparison")
            st.dataframe(st.session_state["h07_results"], use_container_width=True, hide_index=True)
            st.plotly_chart(px.bar(st.session_state["h07_results"], x="family", y="spearman_ic",
                                   title="H07 pooled walk-forward Spearman IC",
                                   hover_data=["observations", "directional_accuracy", "bh_q_value"]),
                            use_container_width=True)
            st.download_button("Download H07 predictions",
                st.session_state["h07_predictions"].to_csv(index=False),
                file_name="h07_oos_predictions.csv", mime="text/csv")

        st.divider()
        st.markdown("## Experiment 05 · State-transition discontinuity (H10)")
        st.write("Do transitions between volatility, flow and entropy states add predictive information beyond knowing the current state?")
        st.caption("Eight online states are built from trailing volatility, absolute trade-bar OFI and trade-sign entropy. State thresholds use no future observations.")
        state_col1, state_col2 = st.columns(2)
        state_window = state_col1.selectbox("State normalisation window", [30, 40, 60, 90, 120], index=2)
        transition_window = state_col2.selectbox("Transition-history window", [30, 40, 60, 90, 120], index=2)
        if st.button("Run H10 experiment"):
            with st.spinner("Building online market states and fitting walk-forward models..."):
                h10_predictions, h10_report = run_state_transition_experiment(
                    raw, bar_seconds=bar_seconds, horizon=horizon,
                    n_splits=folds, min_train_bars=50,
                    state_window=state_window,
                    transition_window=transition_window)
            if h10_report["status"] != "completed":
                st.warning(f"Insufficient sample: {h10_report}")
            else:
                st.session_state["h10_results"] = pd.DataFrame(h10_report["results"])
                st.session_state["h10_predictions"] = h10_predictions
        if "h10_results" in st.session_state:
            st.markdown("### H10 out-of-sample comparison")
            st.dataframe(st.session_state["h10_results"], use_container_width=True, hide_index=True)
            st.plotly_chart(px.bar(st.session_state["h10_results"], x="family", y="spearman_ic",
                                   title="H10 pooled walk-forward Spearman IC",
                                   hover_data=["observations", "directional_accuracy", "bh_q_value"]),
                            use_container_width=True)
            st.download_button("Download H10 predictions",
                st.session_state["h10_predictions"].to_csv(index=False),
                file_name="h10_oos_predictions.csv", mime="text/csv")


        st.divider()
        st.markdown("## H21–H23 · Flow-tail and regime transmission suite")
        st.write("Does unusually large executed flow carry different information, do buy and sell flows behave differently across states, and does lagged flow add information beyond current flow?")
        st.caption("Trade-only proxy study. Flow-tail and volatility states are observable proxies, not queue depth, displayed liquidity, or latent informed-trader labels.")
        suite_window = st.selectbox("Flow-state lookback (event bars)", [60, 90, 120, 180, 240], index=2, key="h21_state_window")
        if st.button("Run H21–H23 suite", key="run_h21_h23"):
            with st.spinner("Building causal flow states and running matched walk-forward ablations..."):
                h21_features = build_flow_regime_features(
                    raw, bar_seconds=bar_seconds, state_window=suite_window,
                    min_periods=min(40, suite_window))
                h21_predictions, h21_report = run_flow_regime_suite(
                    raw, bar_seconds=bar_seconds, horizon=horizon,
                    n_splits=folds, min_train_bars=50,
                    state_window=suite_window, min_periods=min(40, suite_window))
            st.session_state["h21_h23_features"] = h21_features
            st.session_state["h21_h23_predictions"] = h21_predictions
            st.session_state["h21_h23_report"] = h21_report
        if "h21_h23_report" in st.session_state:
            h21_report = st.session_state["h21_h23_report"]
            if h21_report.get("status") != "completed":
                st.warning(f"Insufficient sample for H21–H23: {h21_report}")
            else:
                diagnostics = h21_report["feature_diagnostics"]
                metric_cols = st.columns(4)
                metric_cols[0].metric("Event-time bars", diagnostics["bars"])
                metric_cols[1].metric("Tail-state share", f"{diagnostics['tail_state_fraction']:.1%}")
                metric_cols[2].metric("High-volatility share", f"{diagnostics['high_volatility_fraction']:.1%}")
                metric_cols[3].metric("Median flow extremeness", f"{diagnostics['flow_extremeness_median']:.2f}×")
                render_oos_diagnostics(h21_report, "H21–H23", "paired_comparisons_vs_baseline")
                paired_linear = pd.DataFrame(h21_report.get("paired_comparisons_vs_linear_flow", []))
                if not paired_linear.empty:
                    paired_linear["ci_plus"] = (paired_linear["delta_ic_ci_upper"] - paired_linear["delta_spearman_ic"]).clip(lower=0)
                    paired_linear["ci_minus"] = (paired_linear["delta_spearman_ic"] - paired_linear["delta_ic_ci_lower"]).clip(lower=0)
                    linear_fig = px.bar(
                        paired_linear, x="delta_spearman_ic", y="challenger", orientation="h",
                        error_x="ci_plus", error_x_minus="ci_minus",
                        title="H21–H23 · incremental IC versus linear-flow baseline",
                        labels={"challenger": "Challenger", "delta_spearman_ic": "Δ Spearman IC"},
                    )
                    linear_fig.add_vline(x=0, line_dash="dash", opacity=0.6)
                    st.plotly_chart(linear_fig, use_container_width=True)
                h21_features = st.session_state["h21_h23_features"].dropna(subset=["flow_tail_threshold"]).tail(5000)
                if not h21_features.empty:
                    flow_fig = px.scatter(
                        h21_features, x="flow_tail_threshold", y="flow_abs",
                        color="flow_tail_state", opacity=0.55,
                        title="Observed absolute OFI versus prior-only 90th-percentile threshold",
                        labels={"flow_tail_threshold": "Prior-flow 90th percentile",
                                "flow_abs": "Current absolute OFI",
                                "flow_tail_state": "Tail state"},
                    )
                    st.plotly_chart(flow_fig, use_container_width=True)
                st.caption("H21 tests tail conditioning; H22 tests buy/sell asymmetry across observable states; H23 tests lagged flow. A positive IC is not a net trading result.")
                st.download_button(
                    "Download H21–H23 OOS predictions",
                    st.session_state["h21_h23_predictions"].to_csv(index=False),
                    file_name="h21_h23_oos_predictions.csv", mime="text/csv")

        st.divider()
        st.markdown("## H16 · Intraday seasonal liquidity shocks")
        st.caption("Controls for prior same-UTC-time-slot activity before calling flow or price response unusual.")
        seasonal_lookback = st.selectbox("Seasonal lookback (days)", [7, 14, 20, 30], index=2)
        h16_source_hash = hashlib.sha256(uploaded.getvalue()).hexdigest()
        if st.button("Run H16 intraday seasonality experiment"):
            with st.spinner("Building prior-session seasonal baselines and running walk-forward folds..."):
                h16_predictions, h16_report = run_intraday_seasonality_experiment(
                    raw, bar_seconds=max(60, bar_seconds), horizon=horizon,
                    n_splits=folds, min_train_bars=50,
                    lookback_days=seasonal_lookback,
                    min_history_days=min(5, seasonal_lookback - 1))
            st.session_state["h16_predictions"] = h16_predictions
            st.session_state["h16_report"] = h16_report
            st.session_state["h16_source_hash"] = h16_source_hash
            st.session_state["h16_config"] = {"hypothesis_id": "H16", "dataset_name": uploaded.name, "dataset_sha256": h16_source_hash, "bar_seconds": max(60, bar_seconds), "horizon_bars": horizon, "walk_forward_folds": folds, "seasonal_lookback_days": seasonal_lookback, "min_history_days": min(5, seasonal_lookback - 1), "max_gap_seconds": 21600}
        if "h16_report" in st.session_state and st.session_state.get("h16_source_hash") == h16_source_hash:
            st.write(st.session_state["h16_report"])
            if not st.session_state["h16_predictions"].empty:
                render_oos_diagnostics(st.session_state["h16_report"], "H16", "paired_comparisons_vs_baseline")
                st.download_button("Download H16 OOS predictions",
                    st.session_state["h16_predictions"].to_csv(index=False),
                    file_name="h16_oos_predictions.csv", mime="text/csv")

        st.divider()
        st.markdown("## Experiment 06 · Liquidity recovery asymmetry (H01)")
        st.caption("Trade-price recovery proxy only; actual liquidity recovery requires order-book depth.")
        if st.button("Run H01 experiment"):
            h01_predictions, h01_report = run_recovery_asymmetry_experiment(
                raw, bar_seconds=bar_seconds, horizon=horizon,
                n_splits=folds, min_train_bars=50)
            st.session_state["h01_report"] = h01_report
            st.session_state["h01_predictions"] = h01_predictions
        if "h01_report" in st.session_state:
            st.write(st.session_state["h01_report"].get("results", st.session_state["h01_report"]))
            st.download_button("Download H01 predictions",
                st.session_state["h01_predictions"].to_csv(index=False),
                file_name="h01_oos_predictions.csv", mime="text/csv")

        st.divider()
        st.markdown("## Experiment 07 · Shock recovery half-life (H09)")
        st.caption("Half-recovery is estimated from observed trade-price displacement; unresolved shocks are censored.")
        if st.button("Run H09 experiment"):
            h09_predictions, h09_report = run_shock_recovery_experiment(
                raw, bar_seconds=bar_seconds, horizon=horizon,
                n_splits=folds, min_train_bars=50)
            st.session_state["h09_report"] = h09_report
            st.session_state["h09_predictions"] = h09_predictions
        if "h09_report" in st.session_state:
            st.write(st.session_state["h09_report"].get("results", st.session_state["h09_report"]))
            st.download_button("Download H09 predictions",
                st.session_state["h09_predictions"].to_csv(index=False),
                file_name="h09_oos_predictions.csv", mime="text/csv")
    except Exception as exc:  # noqa: BLE001 - surface malformed uploads in the dashboard
        st.error(f"Could not process the uploaded file: {exc}")
else:
    st.info("No empirical result is displayed until timestamped trade data is supplied and the experiment is run.")


st.divider()
st.markdown('<div id="daily-data-research"></div>', unsafe_allow_html=True)
st.markdown("## Daily-data research")
st.caption("Upload daily OHLCV with date, open, high, low, close and volume. These experiments use daily bars and are separate from the trade-print upload.")
daily_uploaded = st.file_uploader("Daily OHLCV (.csv)", type=["csv"], key="daily_ohlcv")
if daily_uploaded is not None:
    try:
        daily_bars = read_uploaded_frame(daily_uploaded.getvalue(), daily_uploaded.name)
        daily_left, daily_mid, daily_right = st.columns(3)
        daily_horizon = daily_left.selectbox("Daily forecast horizon", [1, 3, 5, 10], index=2)
        daily_folds = daily_mid.selectbox("Daily walk-forward folds", [3, 4, 5], index=1)
        daily_min_train = daily_right.selectbox("Minimum daily training rows", [80, 100, 150, 200], index=1)
        daily_experiment = st.selectbox(
            "Daily experiment",
            ["H06 · Liquidity volatility", "H11 · Symbolic discovery",
             "H14 · Forecast disagreement", "H15 · Mechanism ensemble"])
        if st.button("Run selected daily experiment"):
            with st.spinner("Running expanding walk-forward daily experiment..."):
                if daily_experiment.startswith("H06"):
                    daily_predictions, daily_report = run_liquidity_volatility_experiment(
                        daily_bars, daily_horizon, daily_folds, daily_min_train)
                elif daily_experiment.startswith("H11"):
                    daily_predictions, daily_report = run_symbolic_discovery(
                        daily_bars, daily_horizon, daily_folds, daily_min_train)
                elif daily_experiment.startswith("H14"):
                    daily_predictions, daily_report = run_forecast_disagreement_experiment(
                        daily_bars, daily_horizon, daily_folds, daily_min_train)
                else:
                    daily_predictions, daily_report = run_mechanism_ensemble_experiment(
                        daily_bars, daily_horizon, daily_folds, daily_min_train)
            st.session_state["daily_suite_predictions"] = daily_predictions
            st.session_state["daily_suite_report"] = daily_report
        if "daily_suite_report" in st.session_state:
            st.write(st.session_state["daily_suite_report"])
            st.dataframe(st.session_state["daily_suite_predictions"].head(100),
                         use_container_width=True, hide_index=True)
            st.download_button("Download daily OOS predictions",
                st.session_state["daily_suite_predictions"].to_csv(index=False),
                file_name="alphaforge_daily_oos_predictions.csv", mime="text/csv")
    except Exception as exc:  # noqa: BLE001 - surface malformed uploads in the dashboard
        st.error(f"Daily experiment failed: {exc}")

st.divider()
st.markdown("## H25 · Disjoint L2 depth-shell discovery")
st.caption(
    "Upload the processed Bybit microstructure panel. Each shell is tested against "
    "price/quote and same-venue trade-flow baselines using matched purged walk-forward folds."
)
h25_upload = st.file_uploader(
    "H25 processed panel (.csv or .parquet)",
    type=["csv", "parquet"],
    key="h25_depth_shell_panel",
)
h25_input_hash = None
if h25_upload is not None:
    try:
        h25_panel = read_uploaded_frame(h25_upload.getvalue(), h25_upload.name)
        h25_input_hash = hashlib.sha256(h25_upload.getvalue()).hexdigest()
        h25_left, h25_middle, h25_right = st.columns(3)
        h25_horizons = h25_left.multiselect(
            "Forward horizons (bars)", [1, 5, 10], default=[1, 5, 10],
            key="h25_horizons",
        )
        h25_folds = h25_middle.selectbox(
            "Walk-forward folds", [3, 4, 5], index=2, key="h25_folds",
        )
        h25_min_train = h25_right.number_input(
            "Minimum training bars", min_value=20, max_value=100000,
            value=500, step=50, key="h25_min_train",
        )
        if st.button(
            "Run H25 depth-shell suite",
            type="primary",
            disabled=not h25_horizons,
            key="run_h25_depth_shell_suite",
        ):
            with st.spinner("Running matched purged walk-forward shell comparisons..."):
                h25_predictions, h25_report = run_h25_depth_shell_suite(
                    h25_panel,
                    horizons_bars=tuple(h25_horizons),
                    n_splits=h25_folds,
                    min_train_bars=int(h25_min_train),
                )
            st.session_state["h25_predictions"] = h25_predictions
            st.session_state["h25_report"] = h25_report
            st.session_state["h25_input_hash"] = h25_input_hash
        if (
            "h25_report" in st.session_state
            and st.session_state.get("h25_input_hash") == h25_input_hash
        ):
            h25_report = st.session_state["h25_report"]
            h25_predictions = st.session_state["h25_predictions"]
            if h25_report.get("status") != "completed":
                st.warning(h25_report)
            else:
                h25_results = pd.DataFrame(h25_report["results"])
                h25_comparisons = pd.DataFrame(
                    h25_report["paired_comparisons_vs_trade_flow"]
                )
                h25_shell_comparisons = h25_comparisons.loc[
                    h25_comparisons["challenger"].str.startswith("H25_shell_")
                ].copy()
                h25_metric_cols = st.columns(4)
                h25_metric_cols[0].metric("Symbol", h25_report["symbol"])
                h25_metric_cols[1].metric("Model × horizon rows", h25_report["result_count"])
                h25_metric_cols[2].metric("Primary comparisons", h25_report["primary_comparison_count"])
                h25_metric_cols[3].metric(
                    "BY-significant comparisons",
                    h25_report["primary_global_by_significant"],
                )
                st.plotly_chart(
                    px.bar(
                        h25_results,
                        x="family",
                        y="spearman_ic",
                        color="horizon_bars",
                        barmode="group",
                        title="H25 · pooled OOS Spearman IC by feature family",
                        labels={
                            "family": "Feature family",
                            "spearman_ic": "Spearman IC",
                            "horizon_bars": "Horizon (bars)",
                        },
                    ).add_hline(y=0, line_dash="dash", opacity=0.6),
                    use_container_width=True,
                )
                if not h25_shell_comparisons.empty:
                    st.plotly_chart(
                        px.bar(
                            h25_shell_comparisons,
                            x="delta_spearman_ic",
                            y="challenger",
                            color="horizon_bars",
                            barmode="group",
                            orientation="h",
                            title="Incremental OOS IC versus same-venue trade flow",
                            labels={
                                "challenger": "Depth shell",
                                "delta_spearman_ic": "Incremental Spearman IC",
                                "horizon_bars": "Horizon (bars)",
                            },
                            hover_data=["global_bh_q_value", "global_by_q_value"],
                        ).add_vline(x=0, line_dash="dash", opacity=0.6),
                        use_container_width=True,
                    )
                with st.expander("Full H25 results and fold diagnostics"):
                    st.dataframe(h25_results, use_container_width=True, hide_index=True)
                    st.dataframe(h25_shell_comparisons, use_container_width=True, hide_index=True)
                    st.dataframe(
                        pd.DataFrame(h25_report["fold_diagnostics"]),
                        use_container_width=True,
                        hide_index=True,
                    )
                st.download_button(
                    "Download H25 OOS predictions",
                    h25_predictions.to_csv(index=False),
                    file_name="h25_depth_shell_oos_predictions.csv",
                    mime="text/csv",
                )
                st.download_button(
                    "Download H25 report",
                    json.dumps(h25_report, indent=2, default=str),
                    file_name="h25_depth_shell_report.json",
                    mime="application/json",
                )
                st.warning(
                    "Research diagnostic only. BH/BY correction is scoped to this "
                    "single symbol/panel and the declared shell × horizon family. "
                    "It is not evidence of profitability, capacity or execution quality."
                )
    except (ValueError, KeyError, TypeError) as exc:
        st.error(f"H25 panel or experiment is invalid: {exc}")


st.markdown("## H25 · Multi-symbol confirmation")
st.caption(
    "Upload one processed panel per symbol. The runner applies one joint BH/BY "
    "correction across the complete uploaded symbol × shell × horizon family."
)
h25_multi_uploads = st.file_uploader(
    "H25 multi-symbol panels (.csv or .parquet)",
    type=["csv", "parquet"],
    accept_multiple_files=True,
    key="h25_multi_symbol_panels",
)
h25_multi_input_hash = None
if h25_multi_uploads:
    h25_multi_ordered = sorted(h25_multi_uploads, key=lambda item: item.name)
    h25_multi_input_hash = hashlib.sha256(b"".join(
        upload.name.encode() + upload.getvalue()
        for upload in h25_multi_ordered
    )).hexdigest()
    if len(h25_multi_ordered) < 2:
        st.warning("Upload at least two distinct single-symbol panels.")
    h25_multi_left, h25_multi_middle, h25_multi_right = st.columns(3)
    h25_multi_horizons = h25_multi_left.multiselect(
        "Global forward horizons (bars)", [1, 5, 10], default=[1, 5, 10],
        key="h25_multi_horizons",
    )
    h25_multi_folds = h25_multi_middle.selectbox(
        "Global walk-forward folds", [3, 4, 5], index=2,
        key="h25_multi_folds",
    )
    h25_multi_min_train = h25_multi_right.number_input(
        "Global minimum training bars", min_value=20, max_value=100000,
        value=500, step=50, key="h25_multi_min_train",
    )
    if st.button(
        "Run joint H25 multi-symbol inference",
        type="primary",
        disabled=len(h25_multi_ordered) < 2 or not h25_multi_horizons,
        key="run_h25_multi_symbol_suite",
    ):
        try:
            with (
                st.spinner(
                    "Running each symbol panel and correcting the joint comparison family..."
                ),
                tempfile.TemporaryDirectory() as temp_dir,
            ):
                panel_paths = []
                for index, upload in enumerate(h25_multi_ordered):
                    suffix = (
                        ".parquet"
                        if upload.name.lower().endswith(".parquet")
                        else ".csv"
                    )
                    panel_path = f"{temp_dir}/panel_{index}{suffix}"
                    with open(panel_path, "wb") as handle:
                        handle.write(upload.getvalue())
                    panel_paths.append(panel_path)
                output_dir = f"{temp_dir}/artifacts"
                h25_multi_report = run_h25_multi_symbol(
                    panel_paths,
                    output_dir,
                    horizons_bars=tuple(h25_multi_horizons),
                    n_splits=h25_multi_folds,
                    min_train_bars=int(h25_multi_min_train),
                )
                for provenance, upload in zip(
                    h25_multi_report["data_provenance"], h25_multi_ordered
                ):
                    provenance["input_filename"] = upload.name
                h25_multi_predictions = pd.read_csv(
                    f"{output_dir}/oos_predictions.csv"
                )
                h25_multi_primary = pd.read_csv(
                    f"{output_dir}/global_primary_comparisons.csv"
                )
                h25_multi_models = pd.read_csv(
                    f"{output_dir}/global_model_summary.csv"
                )
                h25_multi_secondary = pd.read_csv(
                    f"{output_dir}/paired_comparisons_vs_price_quote.csv"
                )
            st.session_state["h25_multi_report"] = h25_multi_report
            st.session_state["h25_multi_predictions"] = h25_multi_predictions
            st.session_state["h25_multi_primary"] = h25_multi_primary
            st.session_state["h25_multi_models"] = h25_multi_models
            st.session_state["h25_multi_secondary"] = h25_multi_secondary
            st.session_state["h25_multi_input_hash"] = h25_multi_input_hash
        except (ValueError, KeyError, TypeError, OSError, ImportError) as exc:
            st.error(f"H25 multi-symbol panels or experiment are invalid: {exc}")

if (
    "h25_multi_report" in st.session_state
    and st.session_state.get("h25_multi_input_hash") == h25_multi_input_hash
):
    h25_multi_report = st.session_state["h25_multi_report"]
    h25_multi_primary = st.session_state["h25_multi_primary"]
    h25_multi_models = st.session_state["h25_multi_models"]
    h25_multi_metrics = st.columns(4)
    h25_multi_metrics[0].metric("Symbols", h25_multi_report["symbol_count"])
    h25_multi_metrics[1].metric(
        "Global primary family", h25_multi_report["primary_comparison_count"]
    )
    h25_multi_metrics[2].metric(
        "BH-significant", h25_multi_report["primary_global_bh_significant"]
    )
    h25_multi_metrics[3].metric(
        "BY-significant", h25_multi_report["primary_global_by_significant"]
    )
    st.plotly_chart(
        px.bar(
            h25_multi_primary,
            x="delta_spearman_ic",
            y="challenger",
            color="symbol",
            facet_col="horizon_bars",
            barmode="group",
            orientation="h",
            title="H25 · Incremental OOS IC after global multi-symbol correction",
            labels={
                "challenger": "Disjoint depth shell",
                "delta_spearman_ic": "Incremental Spearman IC",
                "horizon_bars": "Horizon (bars)",
                "symbol": "Symbol",
            },
            hover_data=["global_bh_q_value", "global_by_q_value"],
        ).add_vline(x=0, line_dash="dash", opacity=0.6),
        use_container_width=True,
    )
    with st.expander("Global model summaries, primary tests and provenance"):
        st.dataframe(h25_multi_primary, use_container_width=True, hide_index=True)
        st.dataframe(h25_multi_models, use_container_width=True, hide_index=True)
        st.dataframe(
            pd.DataFrame(h25_multi_report["symbol_summaries"]),
            use_container_width=True,
            hide_index=True,
        )
    st.download_button(
        "Download joint H25 OOS predictions",
        st.session_state["h25_multi_predictions"].to_csv(index=False),
        file_name="h25_multisymbol_oos_predictions.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download global H25 primary comparisons",
        h25_multi_primary.to_csv(index=False),
        file_name="h25_multisymbol_global_comparisons.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download global H25 report",
        json.dumps(h25_multi_report, indent=2, default=str),
        file_name="h25_multisymbol_report.json",
        mime="application/json",
    )
    st.warning(
        "Global BH/BY correction covers only the uploaded symbols and declared "
        "shell × horizon family. It does not include unuploaded symbols, prior "
        "search trials or alternate specifications, and is not profitability evidence."
    )

st.markdown("## Cross-asset transfer (H12)")
st.caption("Upload two or more aligned daily OHLCV files. Compare target-only training with pooled and nearest-donor transfer; donor selection is training-fold only.")
h12_uploads = st.file_uploader("H12 asset OHLCV files", type=["csv"], accept_multiple_files=True, key="h12_multi_asset")
h12_input_hash = None
if h12_uploads:
    h12_assets = {file.name.rsplit(".", 1)[0]: read_uploaded_frame(file.getvalue(), file.name)
                  for file in h12_uploads}
    h12_input_hash = hashlib.sha256(b"".join(
        file.name.encode() + file.getvalue()
        for file in sorted(h12_uploads, key=lambda item: item.name)
    )).hexdigest()
    if len(h12_assets) < 2:
        st.warning("Upload at least two uniquely named asset files.")
    else:
        h12_target = st.selectbox("H12 target asset", sorted(h12_assets), key="h12_target_asset")
        h12_nearest_k = st.selectbox("Nearest donor assets", [1, 2, 3], index=1, key="h12_nearest_k")
        if st.button("Run H12 similarity-conditioned transfer"):
            try:
                h12_predictions, h12_report = run_microstructure_transfer_experiment(
                    h12_assets, h12_target, horizon=5, n_splits=3,
                    min_train=80, nearest_k=h12_nearest_k)
                st.session_state["h12_predictions"] = h12_predictions
                st.session_state["h12_report"] = h12_report
                st.session_state["h12_input_hash"] = h12_input_hash
                st.session_state["h12_config"] = {
                    "hypothesis_id": "H12", "target_asset": h12_target,
                    "assets": sorted(h12_assets), "dataset_sha256": h12_input_hash,
                    "horizon_days": 5, "walk_forward_folds": 3,
                    "min_train": 80, "nearest_k": h12_nearest_k,
                }
            except (ValueError, KeyError) as exc:
                st.error(f"H12 inputs are invalid: {exc}")
        if "h12_report" in st.session_state and st.session_state.get("h12_input_hash") == h12_input_hash:
            st.write(st.session_state["h12_report"])
            if not st.session_state["h12_predictions"].empty:
                render_oos_diagnostics(st.session_state["h12_report"], "H12", "paired_comparisons_vs_target_only")
                st.download_button("Download H12 predictions",
                    st.session_state["h12_predictions"].to_csv(index=False),
                    file_name="h12_oos_predictions.csv", mime="text/csv")


st.divider()
st.markdown("## H17 · Cross-asset liquidity commonality")
st.caption("Upload at least three aligned daily OHLCV CSVs. File names identify assets; the target's future volatility is forecast using own-asset versus common-liquidity features.")
h17_uploads = st.file_uploader("Multi-asset daily OHLCV files", type=["csv"], accept_multiple_files=True, key="h17_multi_asset")
h17_input_hash = None
if h17_uploads:
    h17_assets = {file.name.rsplit(".", 1)[0]: read_uploaded_frame(file.getvalue(), file.name)
                  for file in h17_uploads}
    h17_target = st.selectbox("Target asset", sorted(h17_assets), key="h17_target_asset")
    h17_input_hash = hashlib.sha256(b"".join(file.name.encode() + file.getvalue() for file in sorted(h17_uploads, key=lambda item: item.name))).hexdigest()
    h17_horizon = st.selectbox("H17 risk horizon (days)", [1, 3, 5, 10], index=2, key="h17_horizon")
    if st.button("Run H17 liquidity commonality experiment"):
        try:
            h17_predictions, h17_report = run_liquidity_commonality_experiment(
                h17_assets, h17_target, horizon=h17_horizon,
                n_splits=3, min_train=80, rolling_window=60, min_assets=2)
            st.session_state["h17_predictions"] = h17_predictions
            st.session_state["h17_report"] = h17_report
            st.session_state["h17_input_hash"] = h17_input_hash
            st.session_state["h17_config"] = {"hypothesis_id": "H17", "target_asset": h17_target, "assets": sorted(h17_assets), "dataset_sha256": h17_input_hash, "horizon_days": h17_horizon, "walk_forward_folds": 3, "min_train": 80, "rolling_window": 60, "min_assets": 3}
        except (ValueError, KeyError) as exc:
            st.error(f"H17 inputs are invalid: {exc}")
    if "h17_report" in st.session_state and st.session_state.get("h17_input_hash") == h17_input_hash:
        st.write(st.session_state["h17_report"])
        if not st.session_state["h17_predictions"].empty:
            render_oos_diagnostics(st.session_state["h17_report"], "H17", "paired_comparisons_vs_baseline")
            st.download_button("Download H17 OOS predictions",
                st.session_state["h17_predictions"].to_csv(index=False),
                file_name="h17_oos_predictions.csv", mime="text/csv")

st.divider()
st.markdown("## Data-gated feature laboratory · H05 / H08 / H13 / H18")
st.caption("These builders require actual multi-venue, order-book or participant-classified message fields. They do not infer depth or message classes from OHLCV or aggTrades.")
book_upload = st.file_uploader("Order-book / multi-venue snapshots (.csv)", type=["csv"], key="book_snapshots")
book_kind = st.selectbox("Feature builder", ["H05 · Multi-venue lead-lag",
                                             "H08 · Entropy imbalance",
                                             "H13 · Liquidity replenishment", "H18 · Message pressure"])
if book_upload is not None and st.button("Build data-gated features"):
    try:
        snapshots = read_uploaded_frame(book_upload.getvalue(), book_upload.name)
        if book_kind.startswith("H05"):
            gated_features = build_fragmentation_leadlag_features(snapshots)
        elif book_kind.startswith("H08"):
            gated_features = build_entropy_imbalance_features(snapshots)
        elif book_kind.startswith("H13"):
            gated_features = build_replenishment_features(snapshots)
        else:
            gated_features = build_message_pressure_features(snapshots)
        st.dataframe(gated_features.tail(100), use_container_width=True)
        st.download_button("Download gated features", gated_features.to_csv(index=True),
                           file_name="alphaforge_data_gated_features.csv", mime="text/csv")
    except Exception as exc:  # noqa: BLE001 - surface malformed uploads in the dashboard
        st.error(f"Required market-data schema not satisfied: {exc}")


st.divider()
st.markdown("## Data-gated feature laboratory · H19 World currency order flow")
st.caption("Requires daily international currency net-order-flow data and a crypto asset/date return panel. Dates must be aligned to a common information cutoff.")
h19_flow_file = st.file_uploader("Currency order-flow panel (date, currency, net_order_flow)", type=["csv"], key="h19_currency_flow")
h19_crypto_file = st.file_uploader("Crypto asset panel (date, asset, return_1)", type=["csv"], key="h19_crypto_panel")
if h19_flow_file is not None and h19_crypto_file is not None and st.button("Build H19 world-flow features"):
    try:
        h19_flows = read_uploaded_frame(h19_flow_file.getvalue(), h19_flow_file.name)
        h19_crypto = read_uploaded_frame(h19_crypto_file.getvalue(), h19_crypto_file.name)
        h19_features = build_world_order_flow_features(h19_flows, h19_crypto)
        st.caption("Currency flow SHA-256: " + hashlib.sha256(h19_flow_file.getvalue()).hexdigest() + " · Crypto panel SHA-256: " + hashlib.sha256(h19_crypto_file.getvalue()).hexdigest())
        st.dataframe(h19_features.tail(100), use_container_width=True, hide_index=True)
        st.download_button("Download H19 features", h19_features.to_csv(index=False),
            file_name="h19_world_order_flow_features.csv", mime="text/csv")
    except (ValueError, KeyError) as exc:
        st.error(f"H19 inputs are invalid: {exc}")

st.markdown("### Research discipline")
st.info("No alpha is assumed. All claims require out-of-sample validation, explicit execution assumptions, realistic costs, regime stability and multiple-testing controls.")
with st.expander("Hypothesis details"):
    for h in HYPOTHESES:
        st.markdown(f"**{h.id} — {h.title}**")
        st.write(h.statement)
        st.caption(f"Mechanism: {h.mechanism} | Features: {', '.join(h.features)} | Data: {h.data_tier}")


st.divider()
st.markdown('<div id="execution-laboratory-common-cost-model"></div>', unsafe_allow_html=True)
st.markdown("## Execution laboratory · Common cost model")
st.caption(
    "Upload out-of-sample predictions from any ALPHAFORGE experiment and matching "
    "bar prices. The default one-bar delay prevents same-close execution."
)
execution_predictions_file = st.file_uploader(
    "OOS predictions CSV (timestamp, prediction)", type=["csv"], key="execution_predictions"
)
execution_prices_file = st.file_uploader(
    "Price bars CSV (timestamp, close; optional base-asset volume)",
    type=["csv"], key="execution_prices"
)
if execution_predictions_file is not None and execution_prices_file is not None:
    try:
        execution_predictions = read_uploaded_frame(execution_predictions_file.getvalue(), execution_predictions_file.name)
        execution_prices = read_uploaded_frame(execution_prices_file.getvalue(), execution_prices_file.name)
        execution_input_hashes = {"predictions": hashlib.sha256(execution_predictions_file.getvalue()).hexdigest(), "prices": hashlib.sha256(execution_prices_file.getvalue()).hexdigest()}
        ec1, ec2, ec3 = st.columns(3)
        execution_delay = ec1.selectbox("Execution delay (bars)", [0, 1, 2], index=1)
        execution_capital = ec2.number_input(
            "Capital (quote currency)", min_value=1_000.0,
            value=1_000_000.0, step=10_000.0
        )
        execution_leverage = ec3.slider(
            "Maximum gross exposure", min_value=0.1, max_value=2.0,
            value=1.0, step=0.1
        )
        ec4, ec5, ec6, ec7 = st.columns(4)
        execution_fee = ec4.number_input("Fee (bps)", min_value=0.0, value=1.0, step=0.5)
        execution_spread = ec5.number_input(
            "Half-spread (bps)", min_value=0.0, value=2.0, step=0.5
        )
        execution_slippage = ec6.number_input(
            "Slippage (bps)", min_value=0.0, value=1.0, step=0.5
        )
        execution_impact = ec7.number_input(
            "Impact coefficient (bps)", min_value=0.0, value=10.0, step=1.0
        )
        execution_mode = st.selectbox("Position construction", ["sign", "linear"])
        if st.button("Run common execution simulation"):
            execution_path, execution_report = simulate_execution(
                execution_predictions, execution_prices,
                execution_delay=execution_delay,
                position_mode=execution_mode,
                max_leverage=execution_leverage,
                fee_bps=execution_fee,
                half_spread_bps=execution_spread,
                slippage_bps=execution_slippage,
                impact_coefficient_bps=execution_impact,
                capital=execution_capital,
            )
            st.session_state["execution_path"] = execution_path
            st.session_state["execution_report"] = execution_report
            st.session_state["execution_input_hashes"] = execution_input_hashes
            st.session_state["execution_config"] = {"experiment": "execution_simulation", "execution_delay": execution_delay, "position_mode": execution_mode, "max_leverage": execution_leverage, "fee_bps": execution_fee, "half_spread_bps": execution_spread, "slippage_bps": execution_slippage, "impact_coefficient_bps": execution_impact, "capital": execution_capital, "predictions_sha256": execution_input_hashes["predictions"], "prices_sha256": execution_input_hashes["prices"]}
        if "execution_report" in st.session_state and st.session_state.get("execution_input_hashes") == execution_input_hashes:
            execution_report = st.session_state["execution_report"]
            st.write(execution_report)
            if execution_report.get("status") == "completed":
                execution_path = st.session_state["execution_path"]
                eq1, eq2, eq3, eq4 = st.columns(4)
                eq1.metric("Gross return", f"{execution_report['gross_return']:.2%}")
                eq2.metric("Net return", f"{execution_report['net_return']:.2%}")
                eq3.metric("Annualised Sharpe", f"{execution_report['annualised_sharpe']:.2f}")
                eq4.metric("Maximum drawdown", f"{execution_report['max_drawdown']:.2%}")
                st.plotly_chart(
                    px.line(execution_path, x=execution_path.index,
                            y="equity_curve", title="Net equity curve"),
                    use_container_width=True
                )
                st.dataframe(execution_path.reset_index().tail(100),
                             use_container_width=True, hide_index=True)
                st.download_button(
                    "Download execution ledger",
                    execution_path.to_csv(index=True),
                    file_name="alphaforge_execution_ledger.csv",
                    mime="text/csv",
                )
    except (ValueError, KeyError) as exc:
        st.error(f"Execution inputs are invalid: {exc}")


st.divider()
st.markdown('## Experiment ledger')
st.caption('Append-only local record of configurations, data fingerprints and results.')
ledger_path = 'data/alphaforge_ledger.sqlite'

with st.expander("Pre-register a research variant before running it", expanded=False):
    st.caption(
        "Register the exact configuration, family, primary endpoint and rationale "
        "before execution. Each variant gets its own immutable trial ID."
    )
    with st.form("trial_preregistration_form"):
        hypothesis_options = [hypothesis.id for hypothesis in HYPOTHESES] + ["META-SELECTION"]
        trial_hypothesis = st.selectbox("Hypothesis", hypothesis_options)
        trial_family = st.text_input(
            "Prospective research family ID",
            value=f"{trial_hypothesis}-EXPLORATORY-2026-01",
        )
        trial_config_text = st.text_area(
            "Exact configuration JSON",
            value="{}",
            height=120,
            help="Include every searched choice: data, universe, horizon, features, model, parameters, seeds and filters.",
        )
        trial_rationale = st.text_input("Why is this variant being tested?")
        default_trial_metric = (
            "white_reality_check_p_value"
            if trial_hypothesis == "META-SELECTION"
            else "paired_oos_spearman_ic"
        )
        trial_metric = st.text_input(
            "Primary metric / endpoint", value=default_trial_metric
        )
        trial_direction = st.selectbox(
            "Expected direction", ["greater", "less", "two-sided"]
        )
        submit_trial = st.form_submit_button("Pre-register variant")
    if submit_trial:
        try:
            trial_config = json.loads(trial_config_text)
            if not isinstance(trial_config, dict):
                raise TypeError("Configuration JSON must be an object.")
            result = preregister_trial(
                ledger_path, trial_hypothesis, trial_family, trial_config,
                rationale=trial_rationale, primary_metric=trial_metric,
                direction=trial_direction,
            )
            st.success(
                f"Trial registered: {result['trial_id']} · "
                f"config {result['config_hash'][:12]}"
            )
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            st.error(f"Could not pre-register trial: {exc}")

trials = list_trials(ledger_path)
if trials:
    with st.expander("Record a trial lifecycle event", expanded=False):
        st.caption(
            "Append 'started' immediately before execution. Register the result only "
            "after the run completes. A changed configuration requires a new trial."
        )
        trial_labels = {
            trial["trial_id"]: (
                f"{trial['hypothesis_id']} · {trial['family_id']} · "
                f"{trial['config_hash'][:10]} · {trial['latest_event']}"
            )
            for trial in trials
        }
        selected_trial_id = st.selectbox(
            "Trial", list(trial_labels),
            format_func=lambda trial_id: trial_labels[trial_id],
        )
        event_type = st.selectbox(
            "Event", ["started", "failed", "abandoned", "excluded"]
        )
        event_details = st.text_input(
            "Event details", placeholder="e.g. API timeout; empty sample; protocol deviation"
        )
        if st.button("Append trial event", key="append_trial_event"):
            try:
                details = {"note": event_details} if event_details else {}
                record_trial_event(
                    ledger_path, selected_trial_id, event_type, details=details
                )
                st.success("Trial event appended.")
                st.rerun()
            except (KeyError, ValueError, TypeError) as exc:
                st.error(f"Could not append event: {exc}")

if (uploaded is not None and 'h02_report' in st.session_state
        and 'h02_config' in st.session_state
        and st.session_state.get('h02_source_hash') == hashlib.sha256(uploaded.getvalue()).hexdigest()
        and st.button('Register latest H02 run', key='register_h02')):
    config = st.session_state["h02_config"]
    metrics = {
        "status": st.session_state["h02_report"].get("status"),
        "results": st.session_state["h02_report"].get("results", []),
        "experiment_metadata": {
            key: value for key, value in st.session_state["h02_report"].items()
            if key != "results"
        },
    }
    register_dashboard_run(ledger_path, config, metrics, notes="Registered from dashboard.")
    st.success("H02 run appended to the experiment ledger.")
if (uploaded is not None and "h16_report" in st.session_state
        and "h16_config" in st.session_state
        and st.session_state.get("h16_source_hash") == hashlib.sha256(uploaded.getvalue()).hexdigest()
        and st.button("Register latest H16 run", key="register_h16")):
    register_dashboard_run(ledger_path, st.session_state["h16_config"],
                 st.session_state["h16_report"],
                 notes="Intraday seasonal liquidity experiment; see H16 protocol.")
    st.success("H16 run appended to the experiment ledger.")
if (h12_input_hash is not None and "h12_report" in st.session_state
        and "h12_config" in st.session_state
        and st.session_state.get("h12_input_hash") == h12_input_hash
        and st.button("Register latest H12 run", key="register_h12")):
    register_dashboard_run(ledger_path, st.session_state["h12_config"],
                 st.session_state["h12_report"],
                 notes="Similarity-conditioned daily OHLCV transfer; see H12 protocol.")
    st.success("H12 run appended to the experiment ledger.")
if (h17_input_hash is not None and "h17_report" in st.session_state
        and "h17_config" in st.session_state
        and st.session_state.get("h17_input_hash") == h17_input_hash
        and st.button("Register latest H17 run", key="register_h17")):
    register_dashboard_run(ledger_path, st.session_state["h17_config"],
                 st.session_state["h17_report"],
                 notes="Cross-asset daily liquidity commonality; see H17 protocol.")
    st.success("H17 run appended to the experiment ledger.")
if (execution_predictions_file is not None and execution_prices_file is not None
        and "execution_config" in st.session_state
        and "execution_report" in st.session_state
        and st.session_state["execution_report"].get("status") == "completed"
        and st.session_state.get("execution_input_hashes") == {
            "predictions": hashlib.sha256(execution_predictions_file.getvalue()).hexdigest(),
            "prices": hashlib.sha256(execution_prices_file.getvalue()).hexdigest(),
        }
        and st.button("Register latest execution run", key="register_execution")):
    register_dashboard_run(ledger_path, st.session_state["execution_config"],
                 st.session_state["execution_report"],
                 notes="Execution assumptions are user-supplied; see execution protocol.")
    st.success("Execution run appended to the experiment ledger.")
runs = list_runs(ledger_path, limit=100)
family_tests = ledger_test_results(ledger_path)
if family_tests:
    st.markdown("### Registered test family · Benjamini–Hochberg and Benjamini–Yekutieli")
    st.caption("Global and family BH/BY adjustments cover every p-value in registered runs. BY is the conservative sensitivity for arbitrary dependence, assuming valid marginal p-values. Family corrections group runs by the exact preregistered trial family; legacy runs remain explicitly labelled legacy-unregistered. Neither correction can account for trials never entered into the registry.")
    st.dataframe(pd.DataFrame(family_tests), use_container_width=True, hide_index=True)
if trials:
    trial_view = pd.DataFrame([{
        "Pre-registered (UTC)": trial["preregistered_at"],
        "Hypothesis": trial["hypothesis_id"],
        "Family": trial["family_id"],
        "Status": trial["latest_event"],
        "Primary endpoint": trial["primary_metric"],
        "Config hash": trial["config_hash"][:12],
        "Trial ID": trial["trial_id"][:12],
    } for trial in trials])
    st.markdown("### Complete pre-registered trial history")
    st.dataframe(trial_view, use_container_width=True, hide_index=True)
    st.download_button(
        "Export all trials and lifecycle events (JSON)",
        json.dumps(trials, indent=2, allow_nan=False),
        file_name="alphaforge_preregistered_trials.json",
        mime="application/json",
    )
if runs:
    ledger_view = pd.DataFrame([{'Created (UTC)': run['created_at'], 'Evidence stage': run['config'].get('evidence_stage', 'exploratory'), 'Status': run['status'], 'Hypothesis / experiment': run['config'].get('hypothesis_id', run['config'].get('experiment', 'unspecified')), 'Config hash': run['config_hash'][:12], 'Run ID': run['run_id'][:12]} for run in runs])
    st.dataframe(ledger_view, use_container_width=True, hide_index=True)
    all_runs = list_runs(ledger_path, limit=None)
    st.download_button("Export complete ledger (JSON)", json.dumps(all_runs, indent=2, allow_nan=False), file_name="alphaforge_experiment_ledger.json", mime="application/json")
    with st.expander('Inspect immutable run records'):
        selected_run = st.selectbox('Run', range(len(runs)), format_func=lambda i: runs[i]['created_at'] + ' · ' + runs[i]['run_id'][:12])
        st.json(runs[selected_run])
else:
    st.info('No runs registered yet. Run an experiment, then append it here.')

with st.expander("Register a confirmatory research family"):
    st.caption(
        "Upload a completed family manifest. Registration is immutable; exploratory "
        "runs remain exploratory and cannot be promoted retroactively."
    )
    family_manifest_file = st.file_uploader(
        "Confirmatory family manifest (JSON)", type=["json"],
        key="confirmatory_family_manifest",
    )
    if family_manifest_file is not None:
        try:
            family_manifest = json.loads(family_manifest_file.getvalue())
            validate_manifest(family_manifest)
            st.success(
                f"Manifest valid · {family_manifest['family_id']} · "
                f"{family_manifest['primary_endpoint']}"
            )
            if st.button("Register immutable family", key="register_confirmatory_family"):
                family_path = (
                    "data/research_families/"
                    + family_manifest["family_id"] + ".json"
                )
                registration = register_manifest(family_path, family_manifest)
                st.success(
                    "Family registered · SHA-256 "
                    + registration["manifest_hash"]
                )
        except (json.JSONDecodeError, TypeError, ValueError, FileExistsError) as exc:
            st.error(f"Manifest cannot be registered: {exc}")

st.divider()
st.markdown("## Selection-bias laboratory")
st.caption(
    "Upload a time-by-strategy matrix of net periodic returns. PBO diagnoses "
    "selection instability across variants; PSR/DSR quantify Sharpe uncertainty "
    "under their IID approximation; White's Reality Check tests the best variant "
    "against the selected benchmark. These are not substitutes for a final holdout."
)
selection_returns_file = st.file_uploader(
    "Strategy return matrix (.csv)", type=["csv"], key="selection_returns_matrix"
)
if selection_returns_file is not None:
    try:
        strategy_frame = pd.read_csv(BytesIO(selection_returns_file.getvalue()))
        date_columns = [
            column for column in strategy_frame.columns
            if (
                str(column).lower() in {"date", "timestamp", "datetime", "time"}
                or str(column).lower().startswith("unnamed:")
            )
        ]
        if date_columns:
            strategy_frame = strategy_frame.drop(columns=date_columns)
        strategy_returns = strategy_frame.apply(pd.to_numeric, errors="coerce")
        if strategy_returns.shape[1] < 2:
            raise ValueError("CSV must contain at least two strategy return columns")
        if strategy_returns.empty or not np.isfinite(strategy_returns.to_numpy()).all():
            raise ValueError("strategy return matrix must be non-empty and fully numeric")
        pbo_left, pbo_middle, pbo_right = st.columns(3)
        pbo_blocks = pbo_left.selectbox(
            "CSCV contiguous blocks", [4, 6, 8, 10, 12], index=2
        )
        pbo_metric = pbo_middle.selectbox(
            "PBO ranking metric", ["sharpe", "mean"]
        )
        periods_per_year = pbo_right.selectbox(
            "Periods per year", [12, 52, 252, 365], index=2
        )
        benchmark_choice = st.selectbox(
            "Reality Check benchmark (excluded from candidate variants)", ["Zero benchmark", *strategy_returns.columns]
        )
        strategy_variants = (
            strategy_returns if benchmark_choice == "Zero benchmark"
            else strategy_returns.drop(columns=[benchmark_choice])
        )
        if strategy_variants.shape[1] < 2:
            raise ValueError("at least two strategy columns must remain after selecting the benchmark")
        candidate = st.selectbox(
            "Candidate strategy for PSR / DSR", list(strategy_variants.columns)
        )
        average_block_length = st.selectbox(
            "Reality Check average block length", [5, 10, 20], index=1
        )
        selection_config = {
            "hypothesis_id": "META-SELECTION",
            "experiment": "selection_bias_diagnostics",
            "dataset_sha256": hashlib.sha256(
                selection_returns_file.getvalue()
            ).hexdigest(),
            "candidate": str(candidate),
            "benchmark": str(benchmark_choice),
            "strategy_columns": [str(column) for column in strategy_variants.columns],
            "n_blocks": pbo_blocks,
            "pbo_metric": pbo_metric,
            "periods_per_year": periods_per_year,
            "average_block_length": average_block_length,
            "n_bootstrap": 999,
        }
        with st.expander("Exact configuration to pre-register before execution"):
            st.code(json.dumps(selection_config, indent=2), language="json")
        if st.button("Run selection-bias diagnostics", key="run_selection_bias"):
            try:
                pbo_report = probability_of_backtest_overfitting(
                    strategy_variants.to_numpy(),
                    n_blocks=pbo_blocks,
                    metric=pbo_metric,
                )
                trial_sharpes = (
                    strategy_variants.mean(axis=0)
                    / strategy_variants.std(axis=0, ddof=1)
                ).to_numpy(dtype=float)
                candidate_returns = strategy_variants[candidate].to_numpy()
                psr_report = probabilistic_sharpe_ratio(
                    candidate_returns, periods_per_year=periods_per_year,
                )
                dsr_report = deflated_sharpe_ratio(
                    candidate_returns, trial_sharpes,
                    periods_per_year=periods_per_year,
                )
                benchmark_returns = (
                    np.zeros(len(strategy_variants))
                    if benchmark_choice == "Zero benchmark"
                    else strategy_returns[benchmark_choice].to_numpy()
                )
                reality_check_report = white_reality_check(
                    strategy_variants.to_numpy(), benchmark_returns,
                    n_bootstrap=999, average_block_length=average_block_length,
                )
                st.session_state["selection_bias_report"] = {
                    "pbo": pbo_report, "psr": psr_report, "dsr": dsr_report,
                    "reality_check": reality_check_report,
                    "candidate": str(candidate), "benchmark": str(benchmark_choice),
                    "config": selection_config,
                    "settings": {
                        "candidate": str(candidate), "benchmark": str(benchmark_choice),
                        "n_blocks": pbo_blocks, "metric": pbo_metric,
                        "periods_per_year": periods_per_year,
                        "average_block_length": average_block_length,
                    },
                    "input_sha256": hashlib.sha256(
                        selection_returns_file.getvalue()
                    ).hexdigest(),
                }
            except ValueError as exc:
                st.error(f"Selection-bias diagnostics could not run: {exc}")
        report = st.session_state.get("selection_bias_report")
        current_hash = hashlib.sha256(selection_returns_file.getvalue()).hexdigest()
        current_settings = {
            "candidate": str(candidate), "benchmark": str(benchmark_choice),
            "n_blocks": pbo_blocks, "metric": pbo_metric,
            "periods_per_year": periods_per_year,
            "average_block_length": average_block_length,
        }
        if (
            report
            and report.get("input_sha256") == current_hash
            and report.get("settings") == current_settings
        ):
            pbo_report = report["pbo"]
            psr_report = report["psr"]
            dsr_report = report["dsr"]
            reality_check_report = report["reality_check"]
            metric_cols = st.columns(5)
            metric_cols[0].metric("PBO", f"{pbo_report['pbo']:.1%}")
            metric_cols[1].metric(
                "PSR · Sharpe > 0",
                f"{psr_report['probability_sharpe_exceeds_benchmark']:.1%}",
            )
            metric_cols[2].metric(
                "DSR · selection-adjusted",
                f"{dsr_report['deflated_sharpe_ratio']:.1%}",
            )
            metric_cols[3].metric(
                "White RC p-value", f"{reality_check_report['p_value']:.3f}"
            )
            metric_cols[4].metric(
                "Declared variants", dsr_report["n_trials"]
            )
            st.caption(
                f"Candidate: {report['candidate']} · "
                f"{pbo_report['n_partitions']} CSCV partitions · "
                f"benchmark: {report['benchmark']} · "
                f"annualised Sharpe {dsr_report['sharpe_annualised']:.3f} · "
                f"expected maximum benchmark {dsr_report['expected_max_sharpe']:.5f} per period"
            )
            logits = pd.DataFrame(pbo_report["split_results"])
            st.plotly_chart(
                px.histogram(
                    logits, x="oos_rank_logit", nbins=20,
                    title="CSCV out-of-sample rank logits",
                    labels={"oos_rank_logit": "logit(OOS relative rank)"},
                ),
                use_container_width=True,
            )
            st.dataframe(logits, use_container_width=True, hide_index=True)
            with st.expander("Full PSR / DSR / Reality Check reports"):
                st.json({
                    "psr": psr_report, "dsr": dsr_report,
                    "white_reality_check": reality_check_report,
                })
            st.download_button(
                "Download selection-bias report (JSON)",
                json.dumps(report, indent=2, allow_nan=False),
                file_name="alphaforge_selection_bias_report.json",
                mime="application/json",
            )
            if st.button(
                "Register selection-bias diagnostics in ledger",
                key="register_selection_bias",
            ):
                register_dashboard_run(
                    ledger_path, report["config"],
                    {
                        "pbo": pbo_report,
                        "psr": psr_report,
                        "dsr": dsr_report,
                        "white_reality_check": reality_check_report,
                    },
                    notes=(
                        "Selection-bias diagnostics on supplied strategy return "
                        "matrix; inspect complete trial coverage and IID assumptions."
                    ),
                )
        elif report:
            st.warning("The return matrix or diagnostic settings changed. Rerun the selection-bias analysis.")
    except (ValueError, pd.errors.ParserError) as exc:
        st.error(f"Return matrix is invalid: {exc}")

st.divider()
st.markdown('<div id="public-data-workbench"></div>', unsafe_allow_html=True)
st.markdown("## Public data workbench")
st.write("Acquire macroeconomic and market-price data directly from free public sources. Every download includes request metadata and a SHA-256 fingerprint.")
data_tab_fred, data_tab_yahoo = st.tabs(["FRED / ALFRED · Macro", "Yahoo Finance · Market prices"])

with data_tab_fred:
    st.caption("FRED requires a free API key. Set FRED_API_KEY in the environment or enter it for this session. ALFRED vintage mode requests the historical values known at a selected vintage date.")
    st.caption("This product uses the FRED® API but is not endorsed or certified by the Federal Reserve Bank of St. Louis. [FRED API Terms of Use](https://fred.stlouisfed.org/docs/api/terms_of_use.html).")
    fred_key = st.text_input("FRED API key", value="", type="password",
                             help="Session-only input; preferably configure FRED_API_KEY as an environment variable.")
    fred_ids = st.text_input("FRED series IDs", value="DGS10,DGS2,DGS3MO,BAA10Y,AAA10Y,CPIAUCSL,UNRATE,FEDFUNDS")
    fred_left, fred_middle, fred_right = st.columns(3)
    fred_start = fred_left.date_input("Observation start", value=pd.Timestamp("2000-01-01").date(), key="fred_start")
    fred_end = fred_middle.date_input("Observation end", value=pd.Timestamp.today().date(), key="fred_end")
    use_vintage = fred_right.checkbox("Use one historical vintage")
    use_all_vintages = st.checkbox("Download complete revision history (for point-in-time backtests)")
    vintage = st.date_input("Vintage date", value=pd.Timestamp("2020-03-15").date(),
                            disabled=not use_vintage or use_all_vintages, key="fred_vintage")
    if st.button("Fetch FRED series", type="primary", key="fetch_fred"):
        try:
            with st.spinner("Fetching FRED observations..."):
                frame, metadata = fetch_fred_series(
                    [x.strip() for x in fred_ids.split(",") if x.strip()],
                    str(fred_start), str(fred_end),
                    api_key=fred_key or None,
                    vintage_date=str(vintage) if use_vintage and not use_all_vintages else None,
                    all_vintages=use_all_vintages,
                )
            st.session_state["public_fred_frame"] = frame
            st.session_state["public_fred_metadata"] = metadata
        except (ValueError, requests.RequestException) as exc:
            st.error(f"FRED download failed: {exc}")
    if "public_fred_frame" in st.session_state:
        frame = st.session_state["public_fred_frame"]
        metadata = st.session_state["public_fred_metadata"]
        st.caption(f"{metadata['rows']:,} observations · SHA-256 {metadata['sha256']}")
        if not frame.empty:
            chart_data = frame.sort_values("realtime_start").pivot_table(
                index="date", columns="series_id", values="value", aggfunc="last"
            )
            st.plotly_chart(px.line(chart_data, title="FRED observations",
                                    labels={"value": "Value", "date": "Observation date"}),
                            use_container_width=True)
            st.dataframe(frame, use_container_width=True, hide_index=True)
        else:
            st.info("The provider returned no observations for this request.")
        st.download_button("Download FRED CSV", frame.to_csv(index=False),
                           file_name="alphaforge_fred_observations.csv", mime="text/csv")
        st.download_button("Download FRED provenance", metadata_json(metadata),
                           file_name="alphaforge_fred_provenance.json", mime="application/json")

with data_tab_yahoo:
    st.caption("Examples: SPY, QQQ, ^VIX, EURUSD=X, BTC-USD. End date is exclusive. Intraday history is limited by Yahoo's retention rules.")
    yahoo_tickers = st.text_input("Yahoo tickers", value="SPY,QQQ,^VIX,EURUSD=X,BTC-USD")
    yahoo_left, yahoo_middle, yahoo_right = st.columns(3)
    yahoo_start = yahoo_left.date_input("Start date", value=pd.Timestamp("2018-01-01").date(), key="yahoo_start")
    yahoo_end = yahoo_middle.date_input("End date (exclusive)", value=pd.Timestamp.today().date(), key="yahoo_end")
    yahoo_interval = yahoo_right.selectbox("Interval", ["1d", "1wk", "1mo", "1h", "30m", "15m", "5m", "1m"])
    adjusted = st.checkbox("Auto-adjust OHLC prices", value=False,
                           help="Off by default: retain raw OHLC and adjusted close separately.")
    if st.button("Fetch Yahoo history", type="primary", key="fetch_yahoo"):
        try:
            with st.spinner("Downloading historical market prices..."):
                frame, metadata = fetch_yahoo_history(
                    [x.strip() for x in yahoo_tickers.split(",") if x.strip()],
                    str(yahoo_start), str(yahoo_end),
                    interval=yahoo_interval, auto_adjust=adjusted,
                )
            st.session_state["public_yahoo_frame"] = frame
            st.session_state["public_yahoo_metadata"] = metadata
        except (ValueError, RuntimeError, requests.RequestException) as exc:
            st.error(f"Yahoo Finance download failed: {exc}")
    if "public_yahoo_frame" in st.session_state:
        frame = st.session_state["public_yahoo_frame"]
        metadata = st.session_state["public_yahoo_metadata"]
        st.caption(f"{metadata['rows']:,} rows · SHA-256 {metadata['sha256']}")
        if not frame.empty:
            chosen = st.selectbox("Chart ticker", sorted(frame["ticker"].unique()), key="public_yahoo_chart_ticker")
            chart = frame[frame["ticker"] == chosen].set_index("timestamp")
            st.plotly_chart(px.line(chart, y="close", title=f"{chosen} · Close price",
                                    labels={"timestamp": "Timestamp (UTC)", "close": "Close"}),
                            use_container_width=True)
            st.dataframe(frame, use_container_width=True, hide_index=True)
        else:
            st.info("The provider returned no rows. Check ticker symbols and interval availability.")
        st.download_button("Download Yahoo CSV", frame.to_csv(index=False),
                           file_name="alphaforge_yahoo_history.csv", mime="text/csv")
        st.download_button("Download Yahoo provenance", metadata_json(metadata),
                           file_name="alphaforge_yahoo_provenance.json", mime="application/json")


st.divider()
st.markdown("## Macro-financial research")
st.write("Test whether point-in-time macro variables add information beyond lagged market returns and volatility.")
st.caption("Requires a FRED download with complete revision history and daily Yahoo market bars (interval 1d). Same-day macro releases are excluded because the source provides dates, not intraday publication timestamps.")
if "public_fred_frame" not in st.session_state or not st.session_state.get(
    "public_fred_metadata", {}
).get("request", {}).get("all_vintages", False):
    st.info("Fetch FRED series with **Download complete revision history** enabled in the FRED / ALFRED tab.")
elif "public_yahoo_frame" not in st.session_state or st.session_state["public_yahoo_frame"].empty:
    st.info("Fetch market prices in the Yahoo Finance tab to enable the macro-financial experiment.")
else:
    macro_vintages = st.session_state["public_fred_frame"]
    market_data = st.session_state["public_yahoo_frame"]
    available_tickers = sorted(market_data["ticker"].unique())
    macro_left, macro_middle, macro_right = st.columns(3)
    selected_ticker = macro_left.selectbox("Market instrument", available_tickers, key="macro_market_ticker")
    price_basis = macro_middle.selectbox("Price basis", ["Adjusted close", "Raw close"], help="Adjusted close is preferred for total-return analysis when the provider supplies it.")
    macro_horizon = macro_right.selectbox("Forward horizon (sessions)", [1, 5, 10], key="macro_horizon")
    macro_folds = st.selectbox("Walk-forward folds", [3, 4, 5], index=2, key="macro_folds")
    daily_col, weekly_col, monthly_col, quarterly_col = st.columns(4)
    daily_series = daily_col.text_input("Daily series IDs", "DGS10,DGS2,DGS3MO,BAA10Y,AAA10Y")
    weekly_series = weekly_col.text_input("Weekly series IDs", "")
    monthly_series = monthly_col.text_input("Monthly series IDs", "CPIAUCSL,UNRATE,FEDFUNDS")
    quarterly_series = quarterly_col.text_input("Quarterly series IDs", "")
    yoy_lags = {}
    for series_id in [x.strip().upper() for x in daily_series.split(",") if x.strip()]:
        yoy_lags[series_id] = 252
    for series_id in [x.strip().upper() for x in weekly_series.split(",") if x.strip()]:
        yoy_lags[series_id] = 52
    for series_id in [x.strip().upper() for x in monthly_series.split(",") if x.strip()]:
        yoy_lags[series_id] = 12
    for series_id in [x.strip().upper() for x in quarterly_series.split(",") if x.strip()]:
        yoy_lags[series_id] = 4
    if st.button("Build point-in-time panel and run macro test", type="primary", key="run_macro_experiment"):
        try:
            price_column = "adj_close" if price_basis == "Adjusted close" else "close"
            selected_market = market_data.loc[
                market_data["ticker"] == selected_ticker, ["timestamp", price_column]
            ].rename(columns={price_column: "close"}).copy()
            selected_market["date"] = pd.to_datetime(
                selected_market.pop("timestamp"), utc=True
            ).dt.normalize()
            if selected_market["date"].duplicated().any():
                raise ValueError("H20 currently requires daily market bars. Fetch Yahoo history with interval 1d.")
            panel = build_macro_market_panel(
                macro_vintages, selected_market,
                horizon=macro_horizon, transforms=("level", "change", "yoy_pct_change"),
                yoy_periods=yoy_lags,
            )
            with st.spinner("Running expanding-window macro versus market-only tests..."):
                predictions, report = run_macro_financial_experiment(
                    panel, horizon=macro_horizon, n_splits=macro_folds,
                    min_train=100, n_bootstrap=300, n_permutations=499,
                )
            st.session_state["macro_panel"] = panel
            st.session_state["macro_predictions"] = predictions
            st.session_state["macro_report"] = report
            st.session_state["macro_config"] = {
                "hypothesis_id": "H20", "experiment": "macro_financial_incremental_information",
                "ticker": selected_ticker, "price_basis": price_basis,
                "horizon": macro_horizon,
                "folds": macro_folds, "ridge_alpha": 10.0,
                "macro_series": sorted(macro_vintages["series_id"].unique()),
                "macro_transforms": ["level", "change", "yoy_pct_change"],
                "yoy_periods": yoy_lags,
                "same_day_release_policy": "exclude; source has date-only vintages",
                "regime_rules": {
                    "volatility": "fold-training median of lagged realised volatility",
                    "policy": "fold-training 75th percentile of absolute FEDFUNDS change",
                    "inflation": "fold-training median of annual CPI inflation rate",
                    "credit": "fold-training median of BAA10Y-AAA10Y spread",
                },
                "fred_sha256": st.session_state["public_fred_metadata"]["sha256"],
                "market_sha256": st.session_state["public_yahoo_metadata"]["sha256"],
                "decision_time": "daily close; macro realtime_start strictly before decision date",
            }
        except (ValueError, RuntimeError) as exc:
            st.error(f"Macro experiment could not run: {exc}")
    macro_run_config = st.session_state.get("macro_config", {})
    macro_inputs_current = (
        macro_run_config.get("ticker") == selected_ticker
        and macro_run_config.get("price_basis") == price_basis
        and macro_run_config.get("horizon") == macro_horizon
        and macro_run_config.get("folds") == macro_folds
        and macro_run_config.get("yoy_periods") == yoy_lags
        and macro_run_config.get("fred_sha256") == st.session_state["public_fred_metadata"]["sha256"]
        and macro_run_config.get("market_sha256") == st.session_state["public_yahoo_metadata"]["sha256"]
    )
    if "macro_report" in st.session_state and not macro_inputs_current:
        st.warning("Inputs or settings changed since the last run. Rerun H20 before interpreting or registering these results.")
    elif "macro_report" in st.session_state:
        report = st.session_state["macro_report"]
        if report.get("status") != "completed":
            st.warning(f"Insufficient data for the selected folds: {report}")
        else:
            st.metric("OOS timestamps", report["observations"])
            st.caption(
                f"{report['folds']} expanding folds · {len(report['macro_features'])} macro features · "
                f"embargo {macro_horizon} sessions"
            )
            results = pd.DataFrame(report["results"])
            st.dataframe(results, use_container_width=True, hide_index=True)
            if not results.empty:
                st.plotly_chart(px.bar(
                    results, x="family", y="spearman_ic",
                    error_y=(results["ic_ci_upper"] - results["spearman_ic"]).clip(lower=0),
                    error_y_minus=(results["spearman_ic"] - results["ic_ci_lower"]).clip(lower=0),
                    title="Macro-financial experiment · pooled OOS rank IC",
                    labels={"family": "Model", "spearman_ic": "Spearman IC"},
                ), use_container_width=True)
            paired = pd.DataFrame(report["paired_comparisons"])
            if not paired.empty:
                st.metric(
                    "Incremental OOS IC",
                    f"{paired.iloc[0]['delta_spearman_ic']:.4f}",
                    help="Macro-augmented model minus market-only baseline; paired moving-block bootstrap interval is shown below.",
                )
                st.write({
                    "95% lower": paired.iloc[0]["delta_ic_ci_lower"],
                    "95% upper": paired.iloc[0]["delta_ic_ci_upper"],
                    "Matched observations": paired.iloc[0]["observations"],
                })
            regime_results = pd.DataFrame(report.get("regime_results", []))
            if not regime_results.empty:
                st.markdown("### Prespecified macro-state robustness")
                st.caption("Every state threshold is estimated within the corresponding training fold only. These are conditional diagnostics, not threshold searches.")
                st.dataframe(regime_results, use_container_width=True, hide_index=True)
            regime_comparisons = pd.DataFrame(report.get("regime_comparisons", []))
            if not regime_comparisons.empty:
                regime_comparisons["state"] = (
                    regime_comparisons["regime_axis"] + " · " + regime_comparisons["regime"]
                )
                st.plotly_chart(px.bar(
                    regime_comparisons, x="delta_spearman_ic", y="state",
                    orientation="h", facet_col="regime_axis",
                    error_x=(regime_comparisons["delta_ic_ci_upper"] - regime_comparisons["delta_spearman_ic"]).clip(lower=0),
                    error_x_minus=(regime_comparisons["delta_spearman_ic"] - regime_comparisons["delta_ic_ci_lower"]).clip(lower=0),
                    title="Macro incremental IC by held-out economic state",
                    labels={"state": "Held-out state", "delta_spearman_ic": "Δ Spearman IC"},
                ), use_container_width=True)
                st.dataframe(regime_comparisons, use_container_width=True, hide_index=True)
            conditional_loss = pd.DataFrame(report.get("conditional_loss_tests", []))
            if not conditional_loss.empty:
                st.markdown("### Conditional forecast-loss test")
                st.caption("Positive MAE improvement means the macro model has lower absolute forecast error. HAC standard errors use at least five lags; groups with fewer than 20 observations are descriptive only.")
                st.dataframe(conditional_loss, use_container_width=True, hide_index=True)
                eligible_loss = conditional_loss.dropna(subset=["hac_t"])
                if not eligible_loss.empty:
                    eligible_loss = eligible_loss.copy()
                    eligible_loss["state"] = (
                        eligible_loss["regime_axis"] + " · " + eligible_loss["regime"]
                    )
                    st.plotly_chart(px.bar(
                        eligible_loss, x="mae_improvement", y="state",
                        orientation="h",
                        error_x=(eligible_loss["ci_upper"] - eligible_loss["mae_improvement"]).clip(lower=0),
                        error_x_minus=(eligible_loss["mae_improvement"] - eligible_loss["ci_lower"]).clip(lower=0),
                        title="Paired MAE improvement by held-out state · HAC 95% CI",
                        labels={"state": "Held-out state", "mae_improvement": "Baseline MAE − macro MAE"},
                    ), use_container_width=True)
            with st.expander("Fold-specific regime thresholds"):
                st.json(report.get("regime_thresholds", {}))
            st.download_button(
                "Download point-in-time macro-market panel",
                st.session_state["macro_panel"].to_csv(index=False),
                file_name="alphaforge_macro_market_panel.csv", mime="text/csv",
            )
            st.download_button(
                "Download OOS predictions",
                st.session_state["macro_predictions"].to_csv(index=False),
                file_name="alphaforge_macro_oos_predictions.csv", mime="text/csv",
            )
            if st.button("Register macro experiment in immutable ledger", key="register_macro_experiment"):
                register_dashboard_run(
                    ledger_path, st.session_state["macro_config"],
                    {"results": report["results"],
                     "paired_comparisons": report["paired_comparisons"],
                     "regime_results": report["regime_results"],
                     "regime_comparisons": report["regime_comparisons"],
                     "regime_thresholds": report["regime_thresholds"],
                     "conditional_loss_tests": report["conditional_loss_tests"],
                     "folds": report["folds"], "observations": report["observations"]},
                    notes="Exploratory macro-financial test. Not an untouched holdout; review publication timing and regime stability.",
                )
                st.success("Macro experiment appended to the ledger.")


# H24 · Displayed-depth incremental information
st.divider()
st.header("H24 · Does displayed depth add information beyond trade flow?")
st.caption(
    "Upload a same-venue Bybit microstructure Parquet panel. The model compares "
    "price/quote state, executed trade flow, and four L2 depth bands using "
    "purged chronological folds. This is a predictive diagnostic, not an execution backtest."
)

h24_upload = st.file_uploader(
    "Bybit trade + L2 panel (.parquet)",
    type=["parquet"],
    key="h24_microstructure_panel_upload",
)
if h24_upload is None:
    st.info(
        "Build a panel with scripts/build_bybit_microstructure_panel.py, then upload "
        "the resulting *_microstructure.parquet file. No H24 empirical result is "
        "available until a real panel is processed."
    )
else:
    h24_payload = h24_upload.getvalue()
    h24_panel_hash = hashlib.sha256(h24_payload).hexdigest()
    h24_panel = read_uploaded_frame(h24_payload, h24_upload.name)
    h24_symbol = (
        str(h24_panel["symbol"].dropna().iloc[0])
        if "symbol" in h24_panel and h24_panel["symbol"].notna().any()
        else "unknown"
    )
    st.write(
        f"Loaded **{h24_symbol}** · {len(h24_panel):,} rows · "
        f"SHA-256 {h24_panel_hash[:16]}…"
    )
    try:
        h24_audit = audit_bybit_microstructure_panel(h24_panel)
        audit_col1, audit_col2, audit_col3, audit_col4 = st.columns(4)
        audit_col1.metric("Regular bar grid", "Ready" if h24_audit["h25_grid_ready"] else "Invalid")
        audit_col2.metric("Valid book share", f"{h24_audit['valid_book_fraction']:.1%}")
        audit_col3.metric("Five-shell completeness", f"{h24_audit['complete_five_shell_fraction']:.1%}")
        audit_col4.metric("Duplicate timestamps", f"{h24_audit['duplicate_timestamp_rows']:,}")
        if h24_audit["warnings"]:
            for warning in h24_audit["warnings"]:
                st.warning(warning)
        with st.expander("Panel quality audit details"):
            st.json({
                key: value for key, value in h24_audit.items()
                if key not in {"daily_coverage", "source"}
            })
            daily_coverage = pd.DataFrame(h24_audit["daily_coverage"])
            st.dataframe(daily_coverage, use_container_width=True, hide_index=True)
            st.download_button(
                "Download daily panel coverage",
                daily_coverage.to_csv(index=False),
                file_name=f"h24_{h24_symbol}_daily_coverage.csv",
                mime="text/csv",
            )
    except (ValueError, KeyError, TypeError) as exc:
        st.warning(f"Panel quality audit could not be completed: {exc}")

    h24_col1, h24_col2, h24_col3 = st.columns(3)
    with h24_col1:
        h24_horizons = st.multiselect(
            "Forward horizons (bars)",
            options=[1, 5, 10],
            default=[1, 5, 10],
            key="h24_horizons",
        )
    with h24_col2:
        h24_depths = st.multiselect(
            "Depth bands",
            options=[1, 5, 10, 20],
            default=[1, 5, 10, 20],
            key="h24_depth_bands",
        )
    with h24_col3:
        h24_folds = st.slider(
            "Expanding folds", min_value=2, max_value=8, value=5,
            key="h24_n_splits",
        )

    h24_col4, h24_col5, h24_col6 = st.columns(3)
    with h24_col4:
        h24_min_train = st.number_input(
            "Minimum valid training bars", min_value=20, max_value=50000,
            value=500, step=100, key="h24_min_train",
        )
    with h24_col5:
        h24_bootstrap = st.select_slider(
            "Block bootstrap draws", options=[100, 200, 300, 500, 1000],
            value=300, key="h24_bootstrap",
        )
    with h24_col6:
        h24_permutations = st.select_slider(
            "Circular-shift draws", options=[59, 99, 199, 499, 999],
            value=499, key="h24_permutations",
        )

    h24_config = {
        "hypothesis_id": "H24",
        "symbol": h24_symbol,
        "panel_sha256": h24_panel_hash,
        "horizons_bars": list(h24_horizons),
        "depth_bands": list(h24_depths),
        "n_splits": int(h24_folds),
        "min_train_bars": int(h24_min_train),
        "n_bootstrap": int(h24_bootstrap),
        "n_permutations": int(h24_permutations),
        "decision_clock": "bar_end",
        "book_join": "backward_asof",
    }
    h24_config_hash = configuration_hash(h24_config)

    if st.button(
        "Run H24 L2 imbalance suite",
        type="primary",
        disabled=not h24_horizons or not h24_depths,
        key="run_h24_l2_suite",
    ):
        try:
            with st.spinner("Running matched purged walk-forward models…"):
                h24_predictions, h24_report = run_h24_l2_imbalance_suite(
                    h24_panel,
                    horizons_bars=tuple(h24_horizons),
                    depth_bands=tuple(h24_depths),
                    n_splits=int(h24_folds),
                    min_train_bars=int(h24_min_train),
                    n_bootstrap=int(h24_bootstrap),
                    n_permutations=int(h24_permutations),
                )
            st.session_state["h24_predictions"] = h24_predictions
            st.session_state["h24_report"] = h24_report
            st.session_state["h24_config"] = h24_config
            st.session_state["h24_config_hash"] = h24_config_hash
        except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
            st.error(f"H24 run failed validation: {type(exc).__name__}: {exc}")

    if "h24_report" in st.session_state:
        if st.session_state.get("h24_config_hash") != h24_config_hash:
            st.warning(
                "The uploaded panel or settings changed after the last H24 run. "
                "Rerun before interpreting or registering these results."
            )
        else:
            h24_report = st.session_state["h24_report"]
            h24_predictions = st.session_state["h24_predictions"]
            if h24_report.get("status") != "completed":
                st.warning(h24_report.get("limitations", h24_report))
            else:
                diagnostics = h24_report["feature_diagnostics"]
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Valid book share", f"{diagnostics['valid_book_share']:.1%}")
                m2.metric("Median book age", f"{diagnostics['median_book_age_ms']:.0f} ms")
                m3.metric("OOS predictions", f"{len(h24_predictions):,}")
                m4.metric(
                    "Global BY discoveries",
                    f"{h24_report['primary_global_by_significant']}/"
                    f"{h24_report['primary_comparison_count']}",
                )
                if diagnostics["valid_book_share"] < 0.95:
                    st.warning(
                        "Less than 95% of panel rows have a valid book. Inspect "
                        "sequence gaps, archive coverage and join staleness before interpreting IC."
                    )
                if diagnostics.get("trade_bar_observed_share") is not None:
                    st.caption(
                        f"Trade-active seconds: {diagnostics['trade_bar_observed_share']:.1%} · "
                        f"mean quoted spread: {diagnostics['mean_spread_bps']:.3f} bps"
                    )

                h24_results = pd.DataFrame(h24_report["results"])
                st.subheader("Out-of-sample model comparison")
                st.dataframe(
                    h24_results.sort_values(["horizon_seconds", "family"]),
                    use_container_width=True,
                    hide_index=True,
                )
                st.plotly_chart(
                    px.bar(
                        h24_results,
                        x="horizon_seconds",
                        y="spearman_ic",
                        color="family",
                        barmode="group",
                        error_y=(
                            h24_results["ic_ci_upper"] - h24_results["spearman_ic"]
                        ).clip(lower=0),
                        error_y_minus=(
                            h24_results["spearman_ic"] - h24_results["ic_ci_lower"]
                        ).clip(lower=0),
                        title="OOS rank IC by horizon · global model-family correction",
                        labels={
                            "horizon_seconds": "Horizon (seconds)",
                            "spearman_ic": "Spearman IC",
                            "family": "Model family",
                        },
                    ),
                    use_container_width=True,
                )

                paired = pd.DataFrame(
                    h24_report["paired_comparisons_vs_trade_flow"]
                )
                primary = paired.loc[
                    paired["challenger"].astype(str).str.startswith("H24_depth_")
                ].copy()
                st.subheader("Incremental L2 information beyond trade flow")
                st.caption(
                    "Primary comparison: paired OOS Δ Spearman IC against the "
                    "same-venue trade-flow baseline. Intervals use a moving-block "
                    "bootstrap; q-values correct the complete depth-band × horizon family."
                )
                st.dataframe(
                    primary[
                        [
                            "challenger", "horizon_seconds", "delta_spearman_ic",
                            "delta_ic_ci_lower", "delta_ic_ci_upper", "p_value",
                            "global_bh_q_value", "global_by_q_value", "observations",
                        ]
                    ].sort_values(["horizon_seconds", "challenger"]),
                    use_container_width=True,
                    hide_index=True,
                )
                if not primary.empty:
                    primary["depth_band"] = primary["challenger"].str.replace(
                        "H24_depth_", "", regex=False
                    )
                    heat = primary.pivot(
                        index="depth_band",
                        columns="horizon_seconds",
                        values="delta_spearman_ic",
                    )
                    st.plotly_chart(
                        px.imshow(
                            heat,
                            text_auto=".4f",
                            aspect="auto",
                            color_continuous_scale="RdBu",
                            color_continuous_midpoint=0,
                            title="Paired incremental OOS IC · L2 depth vs trade flow",
                            labels={
                                "x": "Horizon (seconds)",
                                "y": "Depth band (levels)",
                                "color": "Δ Spearman IC",
                            },
                        ),
                        use_container_width=True,
                    )

                st.download_button(
                    "Download H24 OOS predictions",
                    h24_predictions.to_csv(index=False),
                    file_name=f"h24_{h24_symbol}_oos_predictions.csv",
                    mime="text/csv",
                )
                st.download_button(
                    "Download H24 inference report",
                    json.dumps(h24_report, indent=2, allow_nan=False),
                    file_name=f"h24_{h24_symbol}_report.json",
                    mime="application/json",
                )
                if st.button(
                    "Register H24 run in immutable ledger",
                    key="register_h24_run",
                ):
                    register_dashboard_run(
                        ledger_path,
                        st.session_state["h24_config"],
                        {
                            "results": h24_report["results"],
                            "paired_comparisons_vs_trade_flow": primary.to_dict("records"),
                            "global_inference": {
                                "primary_comparison_count": h24_report["primary_comparison_count"],
                                "primary_global_bh_significant": h24_report["primary_global_bh_significant"],
                                "primary_global_by_significant": h24_report["primary_global_by_significant"],
                            },
                            "feature_diagnostics": diagnostics,
                            "fold_diagnostics": h24_report["fold_diagnostics"],
                        },
                        notes=(
                            "H24 prototype on same-venue Bybit L2/trade panel. "
                            "Synthetic tests validate software only; this run is "
                            "exploratory unless matched to a preregistered trial. "
                            "No execution or capacity claim."
                        ),
                    )
                    st.success("H24 run appended to the immutable ledger.")
