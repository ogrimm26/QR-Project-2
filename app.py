"""ALPHAFORGE research overview and first experiment dashboard."""
from io import BytesIO
import streamlit as st
import pandas as pd
import plotly.express as px
from alphaforge.hypotheses import HYPOTHESES
from alphaforge.experiments import run_entropy_experiment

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
