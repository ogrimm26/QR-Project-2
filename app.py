"""ALPHAFORGE research overview and first experiment dashboard."""
from io import BytesIO
import hashlib
import json
import streamlit as st
import pandas as pd
import plotly.express as px
import requests
from alphaforge.hypotheses import HYPOTHESES
from alphaforge.experiment_ledger import ledger_test_results, list_runs, register_run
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
from alphaforge.public_data import fetch_fred_series, fetch_yahoo_history, metadata_json
from alphaforge.macro_features import build_macro_market_panel
from alphaforge.macro_experiment import run_macro_financial_experiment
from alphaforge.evaluation import paired_multi_horizon_comparisons, summarize_multi_horizon_predictions, summarize_research_suite_predictions
from alphaforge.robustness import quantile_spread_report, regime_stability_report

st.set_page_config(page_title="ALPHAFORGE | Research Lab", page_icon="⌁", layout="wide")

@st.cache_data(show_spinner=False, max_entries=8)
def read_uploaded_frame(payload: bytes, filename: str) -> pd.DataFrame:
    """Cache upload parsing by content so widget reruns stay responsive."""
    if filename.lower().endswith(".parquet"):
        return pd.read_parquet(BytesIO(payload))
    return pd.read_csv(BytesIO(payload))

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
        h02_horizons = st.multiselect(
            "H02 horizon suite (bars)", [1, 2, 5, 10, 20],
            default=[1, 5, 10], key="h02_horizon_suite",
            help="Each horizon receives its own expanding walk-forward evaluation. Multiple-testing adjustment spans every horizon × feature-family × model comparison.",
        )
        if st.button("Run H02 multi-horizon suite", type="primary"):
            if not h02_horizons:
                st.warning("Select at least one H02 horizon.")
            else:
                all_predictions = []
                run_reports = []
                skipped_horizons = []
                with st.spinner("Running fold-isolated models across forecast horizons..."):
                    for horizon_value in sorted(set(h02_horizons)):
                        horizon_predictions, horizon_report = run_entropy_experiment(
                            raw, bar_seconds=bar_seconds, horizon=int(horizon_value),
                            n_splits=folds, min_train_bars=50,
                            include_diagnostics=False,
                        )
                        if horizon_report["status"] == "completed":
                            horizon_predictions = horizon_predictions.copy()
                            horizon_predictions["horizon_bars"] = int(horizon_value)
                            all_predictions.append(horizon_predictions)
                            run_reports.append(horizon_report)
                        else:
                            skipped_horizons.append(int(horizon_value))
                if not all_predictions:
                    st.warning("Insufficient sample for all selected horizons.")
                else:
                    predictions = pd.concat(all_predictions, ignore_index=True)
                    result = pd.DataFrame(summarize_multi_horizon_predictions(
                        predictions, horizon_column="horizon_bars",
                        group_columns=("family", "model"),
                        n_bootstrap=300, n_permutations=499, random_state=19,
                    ))
                    paired_result = pd.DataFrame(paired_multi_horizon_comparisons(
                        predictions, baseline="momentum",
                        horizon_column="horizon_bars",
                        family_column="family", strata_columns=("model",),
                        n_bootstrap=300, random_state=19,
                    ))
                    st.session_state["h02_results"] = result
                    st.session_state["h02_paired_results"] = paired_result
                    st.session_state["h02_predictions"] = predictions
                    st.session_state["h02_report"] = {
                        "status": "completed",
                        "horizons_bars": sorted(predictions["horizon_bars"].unique().tolist()),
                        "skipped_horizons_bars": skipped_horizons,
                        "per_horizon_reports": run_reports,
                        "paired_comparisons_vs_momentum": paired_result.to_dict(orient="records"),
                        "multiplicity_family": "all horizon × feature-family × model comparisons",
                    }
                    st.session_state["h02_source_hash"] = hashlib.sha256(uploaded.getvalue()).hexdigest()
                    st.session_state["h02_config"] = {
                        "hypothesis_id": "H02", "dataset_name": uploaded.name,
                        "dataset_sha256": st.session_state["h02_source_hash"],
                        "bar_seconds": bar_seconds,
                        "forecast_horizons_bars": sorted(predictions["horizon_bars"].unique().tolist()),
                        "walk_forward_folds": folds,
                        "model_families": ["ridge", "hist_gradient_boosting"],
                        "target": "log(close[t+h]/close[t]) for each horizon h",
                        "decision_time": "bar_close",
                        "multiple_testing_family": "horizon × feature-family × model",
                    }
        if "h02_results" in st.session_state and st.session_state.get("h02_source_hash") == hashlib.sha256(uploaded.getvalue()).hexdigest():
            st.markdown("### Multi-horizon out-of-sample comparison")
            if st.session_state["h02_report"].get("skipped_horizons_bars"):
                st.warning(
                    "Insufficient data for horizons: "
                    + ", ".join(map(str, st.session_state["h02_report"]["skipped_horizons_bars"]))
                    + " bars. These horizons were excluded, not scored as zero."
                )
            st.caption("BH q-values are adjusted jointly across the completed horizons, feature families and model types. Confidence intervals are descriptive per comparison and do not correct for selection.")
            st.dataframe(st.session_state["h02_results"], use_container_width=True, hide_index=True)
            chart = st.session_state["h02_results"].copy()
            chart["model_family"] = chart["family"] + " · " + chart["model"]
            st.plotly_chart(px.line(
                chart, x="horizon_bars", y="spearman_ic", color="model_family",
                markers=True, hover_data=["observations", "ic_ci_lower",
                                          "ic_ci_upper", "bh_q_value"],
                title="H02 · Out-of-sample rank IC decay by forecast horizon",
                labels={"horizon_bars": "Forecast horizon (bars)",
                        "spearman_ic": "Spearman IC",
                        "model_family": "Feature family · model"},
            ).add_hline(y=0, line_dash="dash", opacity=0.6),
                use_container_width=True)
            st.markdown("### Incremental information versus momentum")
            st.caption("Paired moving-block bootstrap on identical timestamps and realised targets. This tests whether the challenger adds predictive rank information; it is not a net-return comparison.")
            paired_chart = st.session_state["h02_paired_results"].copy()
            if not paired_chart.empty:
                paired_chart["ci_plus"] = (
                    paired_chart["delta_ic_ci_upper"] - paired_chart["delta_spearman_ic"]
                ).clip(lower=0)
                paired_chart["ci_minus"] = (
                    paired_chart["delta_spearman_ic"] - paired_chart["delta_ic_ci_lower"]
                ).clip(lower=0)
                st.plotly_chart(px.line(
                    paired_chart, x="horizon_bars", y="delta_spearman_ic",
                    color="challenger", line_dash="model", markers=True,
                    error_y="ci_plus", error_y_minus="ci_minus",
                    title="Paired incremental rank IC versus momentum",
                    labels={"horizon_bars": "Forecast horizon (bars)",
                            "delta_spearman_ic": "Δ Spearman IC",
                            "challenger": "Feature family", "model": "Model"},
                ).add_hline(y=0, line_dash="dash", opacity=0.6),
                    use_container_width=True)
                st.dataframe(paired_chart, use_container_width=True, hide_index=True)
            st.download_button("Download predictions",
                st.session_state["h02_predictions"].to_csv(index=False),
                file_name="h02_oos_predictions.csv", mime="text/csv")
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
        st.markdown("## Cross-hypothesis trade-mechanism suite · H01 / H03 / H04 / H07")
        st.write("Run the four trade-based mechanisms on the same upload, then apply one shared inference contract. Each hypothesis remains a separate experiment; clock-time and event-time results receive separate multiple-testing correction.")
        st.caption("H03 uses a complete clock-time grid including zero-trade intervals. H01, H04 and H07 use event-time trade bars. Their IC values are not pooled into one score.")
        if st.button("Run shared H01 / H03 / H04 / H07 suite", type="primary"):
            suite_predictions = []
            suite_runs = [
                ("H01", "event_bars", run_recovery_asymmetry_experiment, {
                    "bar_seconds": bar_seconds, "horizon": horizon,
                    "n_splits": folds, "min_train_bars": 50,
                }),
                ("H03", "clock_bars", run_event_clustering_experiment, {
                    "bar_seconds": bar_seconds, "horizon": horizon,
                    "n_splits": folds, "min_train_bars": 50,
                    "decay_seconds": 300.0,
                }),
                ("H04", "event_bars", run_impact_convexity_experiment, {
                    "bar_seconds": bar_seconds, "horizon": horizon,
                    "n_splits": folds, "min_train_bars": 50,
                    "impact_window": 30,
                }),
                ("H07", "event_bars", run_response_kernel_experiment, {
                    "bar_seconds": bar_seconds, "horizon": horizon,
                    "n_splits": folds, "min_train_bars": 50,
                    "kernel_lags": 6, "estimation_window": 120,
                }),
            ]
            suite_reports = {}
            with st.spinner("Running four independent walk-forward experiments and shared inference..."):
                for experiment_id, sampling_unit, runner, kwargs in suite_runs:
                    predictions, report = runner(raw, **kwargs)
                    suite_reports[experiment_id] = report
                    if report.get("status") == "completed" and not predictions.empty:
                        enriched = predictions.copy()
                        enriched["experiment"] = experiment_id
                        enriched["sampling_unit"] = sampling_unit
                        enriched["horizon_bars"] = int(horizon)
                        suite_predictions.append(enriched)
            if not suite_predictions:
                st.warning("No experiment produced sufficient out-of-sample predictions.")
            else:
                suite_frame = pd.concat(suite_predictions, ignore_index=True)
                suite_summary, suite_paired = summarize_research_suite_predictions(
                    suite_frame,
                    experiment_column="experiment",
                    sampling_unit_column="sampling_unit",
                    horizon_column="horizon_bars",
                    group_columns=("family",),
                    baseline="baseline",
                    n_bootstrap=300,
                    n_permutations=499,
                    random_state=19,
                )
                st.session_state["trade_suite_predictions"] = suite_frame
                st.session_state["trade_suite_summary"] = pd.DataFrame(suite_summary)
                st.session_state["trade_suite_paired"] = pd.DataFrame(suite_paired)
                st.session_state["trade_suite_reports"] = suite_reports
                st.session_state["trade_suite_source_hash"] = hashlib.sha256(uploaded.getvalue()).hexdigest()
        if st.session_state.get("trade_suite_source_hash") == hashlib.sha256(uploaded.getvalue()).hexdigest():
            suite_summary = st.session_state["trade_suite_summary"]
            suite_paired = st.session_state["trade_suite_paired"]
            st.markdown("### Shared out-of-sample results")
            st.caption("BH q-values are corrected across all available experiment × feature-family results within each sampling unit. Paired ΔIC uses matched timestamps and targets within each experiment.")
            if not suite_summary.empty:
                st.dataframe(suite_summary, use_container_width=True, hide_index=True)
                st.plotly_chart(px.bar(
                    suite_summary, x="family", y="spearman_ic", color="experiment",
                    facet_col="sampling_unit", barmode="group",
                    title="Cross-hypothesis OOS rank IC (separate sampling units)",
                    hover_data=["observations", "ic_ci_lower", "ic_ci_upper", "bh_q_value"],
                    labels={"family": "Feature family", "spearman_ic": "Spearman IC"},
                ).add_hline(y=0, line_dash="dash", opacity=0.6),
                    use_container_width=True)
            if not suite_paired.empty:
                st.markdown("### Incremental information versus each experiment's baseline")
                st.dataframe(suite_paired, use_container_width=True, hide_index=True)
                st.plotly_chart(px.bar(
                    suite_paired, x="delta_spearman_ic", y="challenger",
                    color="experiment", facet_col="sampling_unit",
                    orientation="h", barmode="group",
                    title="Paired incremental rank IC by mechanism",
                    hover_data=["observations", "delta_ic_ci_lower", "delta_ic_ci_upper"],
                    labels={"challenger": "Feature family", "delta_spearman_ic": "Δ Spearman IC"},
                ).add_vline(x=0, line_dash="dash", opacity=0.6),
                    use_container_width=True)
            st.download_button(
                "Download cross-hypothesis predictions",
                st.session_state["trade_suite_predictions"].to_csv(index=False),
                file_name="alphaforge_trade_mechanism_suite_predictions.csv",
                mime="text/csv",
            )
            st.download_button(
                "Download shared inference summary",
                suite_summary.to_csv(index=False),
                file_name="alphaforge_trade_mechanism_suite_summary.csv",
                mime="text/csv",
            )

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

ledger_path = "data/alphaforge_ledger.sqlite"

st.divider()
st.markdown("## Regime robustness workbench")
st.write(
    "Check whether an out-of-sample signal behaves consistently across market "
    "states. Upload predictions with their realised targets and a regime label "
    "computed using information available at each decision timestamp."
)
st.caption(
    "Required columns: timestamp, prediction, target, regime. Optional columns: "
    "family (or another grouping field) and net_return_bps. This is a conditional "
    "diagnostic, not a causal regime-discovery model or proof of tradability."
)
regime_file = st.file_uploader(
    "Regime-labelled OOS predictions (.csv or .parquet)",
    type=["csv", "parquet"], key="regime_oos_predictions",
)
if regime_file is not None:
    try:
        regime_frame = read_uploaded_frame(regime_file.getvalue(), regime_file.name)
        required_regime_columns = {"timestamp", "prediction", "target", "regime"}
        missing_regime_columns = required_regime_columns.difference(regime_frame.columns)
        if missing_regime_columns:
            st.error(f"Missing required columns: {sorted(missing_regime_columns)}")
        else:
            optional_groups = [column for column in regime_frame.columns
                               if column not in required_regime_columns
                               and column != "net_return_bps"]
            default_groups = ["family"] if "family" in optional_groups else ["No grouping"]
            group_choice = st.multiselect(
                "Group results by (optional)",
                ["No grouping"] + optional_groups,
                default=default_groups,
                key="regime_group_columns",
            )
            minimum_regime_n = st.number_input(
                "Minimum observations per reported group",
                min_value=10, max_value=1000, value=30, step=10,
                key="regime_minimum_n",
            )
            regime_hash = hashlib.sha256(regime_file.getvalue()).hexdigest()
            if st.button("Evaluate regime stability", type="primary",
                         key="run_regime_stability"):
                group_columns = (
                    () if not group_choice or "No grouping" in group_choice
                    else tuple(group_choice)
                )
                regime_results = regime_stability_report(
                    regime_frame,
                    group_columns=group_columns,
                    min_observations=int(minimum_regime_n),
                )
                quantile_results = quantile_spread_report(
                    regime_frame,
                    group_columns=group_columns,
                    n_quantiles=5,
                    min_observations=max(50, int(minimum_regime_n)),
                )
                st.session_state["regime_stability_results"] = regime_results
                st.session_state["regime_quantile_results"] = quantile_results
                st.session_state["regime_stability_hash"] = regime_hash
                st.session_state["regime_stability_config"] = {
                    "experiment": "regime_stability_diagnostic",
                    "dataset_sha256": regime_hash,
                    "group_columns": list(group_columns),
                    "min_observations": int(minimum_regime_n),
                    "regime_column": "regime",
                    "net_return_column": (
                        "net_return_bps" if "net_return_bps" in regime_frame.columns else None
                    ),
                }
            if (st.session_state.get("regime_stability_hash") == regime_hash
                    and "regime_stability_results" in st.session_state):
                regime_results = pd.DataFrame(
                    st.session_state["regime_stability_results"]
                )
                completed = regime_results[regime_results["status"] == "completed"]
                if completed.empty:
                    st.warning("No group meets the minimum observation threshold.")
                else:
                    st.metric("Completed regime/group rows", len(completed))
                    if "spearman_ic" in completed:
                        chart = completed.copy()
                        chart["display_group"] = chart.apply(
                            lambda row: " · ".join(
                                str(row[column]) for column in chart.columns
                                if column not in {
                                    "regime", "observations", "status", "spearman_ic",
                                    "directional_accuracy", "mae", "target_std",
                                    "net_return_observations", "mean_net_return_bps",
                                    "positive_net_fraction",
                                }
                            ) + " · " + str(row["regime"]), axis=1
                        )
                        st.plotly_chart(
                            px.bar(
                                chart, x="display_group", y="spearman_ic",
                                title="Out-of-sample rank IC by observed regime",
                                labels={"display_group": "Group · regime",
                                        "spearman_ic": "Spearman IC"},
                            ).add_hline(y=0, line_dash="dash", opacity=0.6),
                            use_container_width=True,
                        )
                    st.dataframe(regime_results, use_container_width=True,
                                 hide_index=True)
                    st.markdown("### Forecast quantile spread")
                    st.caption(
                        "Realised target means by forecast-score bucket. The top-minus-bottom "
                        "spread is descriptive and excludes execution costs, turnover and capacity."
                    )
                    quantile_results = pd.DataFrame(
                        st.session_state["regime_quantile_results"]
                    )
                    st.dataframe(quantile_results, use_container_width=True,
                                 hide_index=True)
                    st.download_button(
                        "Download regime diagnostics",
                        regime_results.to_csv(index=False),
                        file_name="alphaforge_regime_stability.csv",
                        mime="text/csv",
                    )
                    st.download_button(
                        "Download forecast quantile diagnostics",
                        quantile_results.to_csv(index=False),
                        file_name="alphaforge_forecast_quantiles.csv",
                        mime="text/csv",
                    )
                    if st.button("Register regime diagnostic in ledger",
                                 key="register_regime_stability"):
                        register_run(
                            ledger_path,
                            st.session_state["regime_stability_config"],
                            {
                                "results": st.session_state["regime_stability_results"],
                                "quantile_results": st.session_state["regime_quantile_results"],
                            },
                            notes=(
                                "Conditional OOS diagnostic. Regime labels are user-supplied; "
                                "verify point-in-time construction. Not a causal or tradability claim."
                            ),
                        )
                        st.success("Regime diagnostic appended to the experiment ledger.")
    except (ValueError, KeyError, TypeError) as exc:
        st.error(f"Regime diagnostic inputs are invalid: {exc}")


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
    register_run(ledger_path, config, metrics, notes="Registered from dashboard.")
    st.success("H02 run appended to the experiment ledger.")
if (uploaded is not None and "h16_report" in st.session_state
        and "h16_config" in st.session_state
        and st.session_state.get("h16_source_hash") == hashlib.sha256(uploaded.getvalue()).hexdigest()
        and st.button("Register latest H16 run", key="register_h16")):
    register_run(ledger_path, st.session_state["h16_config"],
                 st.session_state["h16_report"],
                 notes="Intraday seasonal liquidity experiment; see H16 protocol.")
    st.success("H16 run appended to the experiment ledger.")
if (h12_input_hash is not None and "h12_report" in st.session_state
        and "h12_config" in st.session_state
        and st.session_state.get("h12_input_hash") == h12_input_hash
        and st.button("Register latest H12 run", key="register_h12")):
    register_run(ledger_path, st.session_state["h12_config"],
                 st.session_state["h12_report"],
                 notes="Similarity-conditioned daily OHLCV transfer; see H12 protocol.")
    st.success("H12 run appended to the experiment ledger.")
if (h17_input_hash is not None and "h17_report" in st.session_state
        and "h17_config" in st.session_state
        and st.session_state.get("h17_input_hash") == h17_input_hash
        and st.button("Register latest H17 run", key="register_h17")):
    register_run(ledger_path, st.session_state["h17_config"],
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
    register_run(ledger_path, st.session_state["execution_config"],
                 st.session_state["execution_report"],
                 notes="Execution assumptions are user-supplied; see execution protocol.")
    st.success("Execution run appended to the experiment ledger.")
runs = list_runs(ledger_path, limit=100)
family_tests = ledger_test_results(ledger_path)
if family_tests:
    st.markdown("### Registered test family · Benjamini–Hochberg")
    st.caption("Recomputed across all p-values currently registered in this ledger. Unregistered trials are not included.")
    st.dataframe(pd.DataFrame(family_tests), use_container_width=True, hide_index=True)
if runs:
    ledger_view = pd.DataFrame([{'Created (UTC)': run['created_at'], 'Status': run['status'], 'Hypothesis / experiment': run['config'].get('hypothesis_id', run['config'].get('experiment', 'unspecified')), 'Config hash': run['config_hash'][:12], 'Run ID': run['run_id'][:12]} for run in runs])
    st.dataframe(ledger_view, use_container_width=True, hide_index=True)
    all_runs = list_runs(ledger_path, limit=None)
    st.download_button("Export complete ledger (JSON)", json.dumps(all_runs, indent=2, allow_nan=False), file_name="alphaforge_experiment_ledger.json", mime="application/json")
    with st.expander('Inspect immutable run records'):
        selected_run = st.selectbox('Run', range(len(runs)), format_func=lambda i: runs[i]['created_at'] + ' · ' + runs[i]['run_id'][:12])
        st.json(runs[selected_run])
else:
    st.info('No runs registered yet. Run an experiment, then append it here.')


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
st.caption("Requires a FRED download with complete revision history and a Yahoo market-price download. Same-day macro releases are excluded because the source provides dates, not intraday publication timestamps.")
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
    macro_horizon = macro_middle.selectbox("Forward horizon (sessions)", [1, 5, 10], key="macro_horizon")
    macro_folds = macro_right.selectbox("Walk-forward folds", [3, 4, 5], index=2, key="macro_folds")
    if st.button("Build point-in-time panel and run macro test", type="primary", key="run_macro_experiment"):
        try:
            selected_market = market_data.loc[
                market_data["ticker"] == selected_ticker, ["timestamp", "close"]
            ].copy()
            selected_market["date"] = pd.to_datetime(
                selected_market.pop("timestamp"), utc=True
            ).dt.normalize()
            panel = build_macro_market_panel(
                macro_vintages, selected_market,
                horizon=macro_horizon, transforms=("level", "change"),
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
                "ticker": selected_ticker, "horizon": macro_horizon,
                "folds": macro_folds, "ridge_alpha": 10.0,
                "macro_series": sorted(macro_vintages["series_id"].unique()),
                "fred_sha256": st.session_state["public_fred_metadata"]["sha256"],
                "market_sha256": st.session_state["public_yahoo_metadata"]["sha256"],
                "decision_time": "daily close; macro realtime_start strictly before decision date",
            }
        except (ValueError, RuntimeError) as exc:
            st.error(f"Macro experiment could not run: {exc}")
    if "macro_report" in st.session_state:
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
                register_run(
                    ledger_path, st.session_state["macro_config"],
                    {"results": report["results"],
                     "paired_comparisons": report["paired_comparisons"],
                     "folds": report["folds"], "observations": report["observations"]},
                    notes="Exploratory macro-financial test. Not an untouched holdout; review publication timing and regime stability.",
                )
                st.success("Macro experiment appended to the ledger.")
