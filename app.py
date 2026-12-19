"""ALPHAFORGE research overview and first experiment dashboard."""
from io import BytesIO
import streamlit as st
import pandas as pd
import plotly.express as px
from alphaforge.hypotheses import HYPOTHESES
from alphaforge.experiments import run_entropy_experiment
from alphaforge.h03_event_clustering import run_event_clustering_experiment
from alphaforge.h04_impact_convexity import run_impact_convexity_experiment
from alphaforge.h07_response_kernel import run_response_kernel_experiment
from alphaforge.h10_state_transitions import run_state_transition_experiment

st.set_page_config(page_title="ALPHAFORGE | Research Lab", page_icon="⌁", layout="wide")
st.title("ALPHAFORGE")
st.caption("Information-driven · nonlinear · event-aware alpha research")
c1, c2, c3 = st.columns(3)
c1.metric("Research hypotheses", len(HYPOTHESES))
c2.metric("Daily-data candidates", sum(h.data_tier == "daily_ohlcv" for h in HYPOTHESES))
c3.metric("Order-book gated", sum(h.data_tier in {"order_book", "multi_venue"} for h in HYPOTHESES))
st.markdown("### Research thesis")
st.write("Predictability may reside not only in price direction, but in how liquidity absorbs shocks, how order flow becomes concentrated, and how these dynamics change across market states.")

st.markdown("### Hypothesis map")
data = pd.DataFrame([{"ID": h.id, "Hypothesis": h.title, "Data tier": h.data_tier,
                      "Horizon": h.horizon, "Status": h.status} for h in HYPOTHESES])
tier = st.multiselect("Data requirements", sorted(data["Data tier"].unique()),
                      default=sorted(data["Data tier"].unique()))
st.dataframe(data[data["Data tier"].isin(tier)], use_container_width=True, hide_index=True)
counts = data["Data tier"].value_counts().rename_axis("Data tier").reset_index(name="Hypotheses")
st.plotly_chart(px.bar(counts, x="Data tier", y="Hypotheses",
                       title="Hypotheses by data requirement"), use_container_width=True)

st.divider()
st.markdown("## Experiment 01 · Trade-sign entropy")
st.write("Does the concentration and unpredictability of buyer- versus seller-initiated trades add predictive information beyond momentum and order-flow imbalance?")
st.caption("Upload timestamped trade prints with columns timestamp, price, size, side (+1 buyer-initiated / -1 seller-initiated). Or fetch a recent public sample using the repository script.")
uploaded = st.file_uploader("Trade data (.csv or .parquet)", type=["csv", "parquet"])
if uploaded is not None:
    try:
        raw = (pd.read_parquet(BytesIO(uploaded.getvalue())) if uploaded.name.endswith(".parquet")
               else pd.read_csv(BytesIO(uploaded.getvalue())))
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
        if "h02_results" in st.session_state:
            st.markdown("### Out-of-sample comparison")
            st.dataframe(st.session_state["h02_results"], use_container_width=True, hide_index=True)
            chart = st.session_state["h02_results"].copy()
            chart["model_family"] = chart["family"] + " · " + chart["model"]
            st.plotly_chart(px.bar(chart, x="model_family", y="spearman_ic",
                                   title="Pooled walk-forward Spearman IC",
                                   hover_data=["observations", "directional_accuracy"]),
                            use_container_width=True)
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
    except Exception as exc:
        st.error(f"Could not process the uploaded file: {exc}")
else:
    st.info("No empirical result is displayed until timestamped trade data is supplied and the experiment is run.")

st.markdown("### Research discipline")
st.info("No alpha is assumed. All claims require out-of-sample validation, explicit execution assumptions, realistic costs, regime stability and multiple-testing controls.")
with st.expander("Hypothesis details"):
    for h in HYPOTHESES:
        st.markdown(f"**{h.id} — {h.title}**")
        st.write(h.statement)
        st.caption(f"Mechanism: {h.mechanism} | Features: {', '.join(h.features)} | Data: {h.data_tier}")
