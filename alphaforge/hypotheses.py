"""Falsifiable research registry; data requirements are explicit."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Hypothesis:
    id: str
    title: str
    statement: str
    mechanism: str
    features: tuple[str, ...]
    horizon: str
    data_tier: str
    status: str = "proposed"

HYPOTHESES = (
    Hypothesis("H01", "Liquidity recovery asymmetry", "Downside liquidity shocks recover differently from upside shocks, and the asymmetry predicts returns.", "Liquidity providers react asymmetrically to adverse selection.", ("recovery_asymmetry", "shock_size"), "5-60 min", "order_book", "proxy_only"),
    Hypothesis("H02", "Trade-sign entropy innovation", "Unexpected changes in trade-sign entropy add information beyond signed volume.", "Order flow becomes more one-sided before information is fully reflected in price.", ("sign_entropy", "entropy_innovation"), "1-30 min", "trades", "prototype"),
    Hypothesis("H03", "State-conditioned event clustering", "Event intensity predicts continuation only when liquidity is resilient.", "Clustered informed activity has different impact depending on replenishment capacity.", ("event_intensity", "liquidity_state"), "1-30 min", "trades", "prototype"),
    Hypothesis("H04", "Impact convexity", "Convex price impact predicts whether shocks continue or mean-revert.", "Nonlinear adverse selection and inventory costs.", ("impact_convexity", "signed_flow"), "5-60 min", "trades", "prototype"),
    Hypothesis("H05", "Fragmentation-conditioned lead-lag", "Cross-venue lead-lag strengthens during fragmented liquidity.", "Price discovery migrates across venues as liquidity fragments.", ("venue_lead_lag", "fragmentation"), "1-30 min", "multi_venue", "data_gated"),
    Hypothesis("H06", "Liquidity volatility", "Volatility in liquidity proxies predicts future volatility and returns.", "Unstable liquidity changes the market's shock-absorption capacity.", ("liquidity_volatility",), "1 day", "daily_ohlcv", "prototype"),
    Hypothesis("H07", "Response-kernel term structure", "The shape of the lagged response to flow innovations contains predictive information.", "Transient impact and delayed information incorporation.", ("response_kernel", "kernel_energy", "kernel_peak_lag"), "1-60 min", "trades", "prototype"),
    Hypothesis("H08", "Entropy-conditional imbalance", "Order-flow imbalance is more predictive when conditioned on flow entropy.", "The same imbalance has different meaning in noisy and informed flow regimes.", ("ofi", "sign_entropy", "ofi_entropy_interaction"), "1-30 min", "order_book", "data_gated"),
    Hypothesis("H09", "Shock recovery half-life", "Normalised recovery half-life after extreme shocks predicts reversal.", "Temporary price pressure decays at a state-dependent rate.", ("recovery_half_life", "shock_zscore"), "5-60 min", "order_book", "proxy_only"),
    Hypothesis("H10", "State-transition discontinuity", "Alpha changes around market-state transitions.", "Participants adapt with delay to changing market conditions.", ("state_transition", "state_transition_distance", "state_surprise"), "1-60 min", "trades", "prototype"),
    Hypothesis("H11", "Complexity-regularised symbolic alpha", "Quality-diversity search under a complexity budget yields more stable expressions.", "Constrained search reduces redundant, brittle formulas.", ("symbolic_expression", "complexity"), "multi-horizon", "daily_ohlcv", "prototype"),
    Hypothesis("H12", "Similarity-conditioned cross-asset transfer", "Transfer from assets with similar daily OHLCV fingerprints improves target forecasts more than indiscriminate pooling.", "Assets with similar volatility, range, volume and Amihud-proxy fingerprints may share more stable daily dynamics.", ("asset_similarity", "pooled_transfer", "nearest_transfer"), "daily", "multi_asset", "prototype"),
    Hypothesis("H13", "Liquidity replenishment alpha", "Replenishment after aggressive flow predicts execution-adjusted returns.", "Passive liquidity response reveals resilience and adverse-selection risk.", ("replenishment_rate", "aggressive_flow"), "1-30 min", "order_book", "data_gated"),
    Hypothesis("H14", "Forecast disagreement timing", "Ensemble disagreement identifies when directional forecasts are unreliable or unusually informative.", "Model uncertainty varies with latent market state.", ("ensemble_disagreement", "forecast_mean"), "multi-horizon", "daily_ohlcv"),
    Hypothesis("H15", "Mechanism-diverse ensemble", "Combining weak signals from distinct mechanisms improves net robustness.", "Diversified sources of predictability are less exposed to common failure modes.", ("mechanism_diversity", "conditional_ensemble"), "multi-horizon", "daily_ohlcv", "prototype"),
    Hypothesis("H16", "Intraday seasonal liquidity shocks", "Unexpected activity and price response relative to prior same-time-of-day norms contain incremental information.", "Intraday activity has strong periodic structure; deviations from expected activity can reveal transient liquidity stress.", ("event_count_tod_z", "volume_tod_z", "seasonal_liquidity_shock"), "5-60 min", "trades", "prototype"),
    Hypothesis("H17", "Cross-asset liquidity commonality", "A common component in cross-asset liquidity stress predicts target-asset risk beyond own-asset liquidity proxies.", "Systemic liquidity demand and shared market-making constraints create correlated liquidity conditions.", ("common_liquidity_stress", "liquidity_stress_breadth", "cross_asset_liquidity_dispersion"), "1-5 days", "multi_asset", "prototype"),
    Hypothesis("H18", "Unexpected message-traffic pressure", "Unexpected participant-class net order pressure forecasts short-term illiquidity beyond aggressive trade flow.", "Aggressive orders, passive additions, cancellations and size updates reveal changing immediacy supply and adverse-selection pressure.", ("high_speed_pressure_surprise", "other_pressure_surprise"), "1-30 min", "order_messages", "data_gated"),
    Hypothesis("H19", "World currency order-flow transmission", "Common and currency-specific global order-flow shocks predict cross-sectional crypto returns.", "International order flow can transmit information and risk across currencies into crypto markets.", ("world_flow_factor", "positive_currency_breadth", "cross_currency_flow_dispersion"), "1-5 days", "currency_order_flow", "data_gated"),
    Hypothesis("H20", "Macro-financial incremental information", "Point-in-time macro releases and yield-curve state improve market-return forecasts beyond lagged market information.", "Interest-rate expectations, inflation and economic conditions may alter discount rates, risk appetite and cash-flow expectations.", ("macro_levels", "macro_changes", "yield_curve_spreads"), "1-10 sessions", "macro_market", "prototype"),
    Hypothesis("H21", "Flow-tail-conditioned information", "Signed executed flow has different incremental predictive content when its magnitude is extreme relative to the prior flow distribution.", "Large observed flow may reflect liquidity demand as well as information; the distinction should be tested conditionally.", ("flow_extremeness", "flow_tail_state", "tail_conditioned_flow"), "1-5 event bars", "trades", "prototype"),
    Hypothesis("H22", "Asymmetric regime-dependent flow impact", "Buy- and sell-initiated flow have different return associations across causal volatility and flow-tail states.", "Inventory and adverse-selection conditions can make directional flow responses state-dependent.", ("buy_flow", "sell_flow", "high_volatility_state", "flow_tail_state"), "1-5 event bars", "trades", "prototype"),
    Hypothesis("H23", "Lagged flow transmission", "Lagged signed flow adds predictive information beyond contemporaneous flow, with transmission varying by flow-tail state.", "Persistent order flow can transmit information over multiple event bars, while its effect may decay or reverse.", ("ofi_lag_1", "ofi_lag_2", "ofi_lag_3", "tail_lagged_flow"), "1-5 event bars", "trades", "prototype"),
    Hypothesis("H24", "Displayed-depth incremental information", "Same-venue L2 depth imbalance and microprice add out-of-sample information about short-horizon mid-price returns beyond price history and executed trade flow.", "Displayed supply-demand asymmetry and queue-weighted quotes may reveal short-horizon price pressure not captured by executed trades alone.", ("depth_imbalance_1", "depth_imbalance_5", "depth_imbalance_10", "depth_imbalance_20", "microprice_basis_points"), "1-10 seconds", "order_book", "prototype"),
)

def hypotheses_by_tier():
    return {tier: tuple(h for h in HYPOTHESES if h.data_tier == tier)
            for tier in sorted({h.data_tier for h in HYPOTHESES})}
