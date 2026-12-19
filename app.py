"""ALPHAFORGE research overview dashboard."""
import streamlit as st
import pandas as pd
import plotly.express as px
from alphaforge.hypotheses import HYPOTHESES, hypotheses_by_tier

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
tier = st.multiselect("Data availability", sorted(data["Data tier"].unique()),
                      default=sorted(data["Data tier"].unique()))
st.dataframe(data[data["Data tier"].isin(tier)], use_container_width=True, hide_index=True)
counts = data["Data tier"].value_counts().rename_axis("Data tier").reset_index(name="Hypotheses")
st.plotly_chart(px.bar(counts, x="Data tier", y="Hypotheses", title="Hypotheses by data requirement"),
                use_container_width=True)
st.markdown("### Research discipline")
st.info("No empirical results are shown yet. The registry is a research agenda, not evidence of alpha. Order-book hypotheses require event-level order-book data; daily OHLCV cannot validate them.")
with st.expander("Hypothesis details"):
    for h in HYPOTHESES:
        st.markdown(f"**{h.id} — {h.title}**")
        st.write(h.statement)
        st.caption(f"Mechanism: {h.mechanism} | Features: {', '.join(h.features)} | Data: {h.data_tier}")
