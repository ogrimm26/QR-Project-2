# H18 — Unexpected message-traffic pressure

## Research question

Does unexpected net pressure from aggressive orders, passive additions and cancellations predict short-term illiquidity beyond executed trade flow?

## Required event schema

The feature builder requires:
- UTC event timestamp;
- provider-supplied participant class (for example, high-speed versus other);
- event type: aggressive, add, cancel or update;
- side: +1 bid/buy, -1 ask/sell;
- event size in consistent units.

Signed pressure is side × size for aggressive orders and additions; cancellations reverse that sign; limit-order updates use side × signed size_delta. Pressure surprises are standardised against lagged rolling observations for each participant class. The builder deliberately does not infer HFT identity from message frequency.

## Falsifiable tests

1. Does unexpected pressure predict future quoted spread, effective spread or realised price impact?
2. Does the participant-class split add value beyond signed executed volume and total message count?
3. Does market-wide pressure add value to instrument-specific pressure?
4. Does the result survive participant classification changes, event-type ablations, venue controls and execution costs?

## Data gate and limitations

This is not executable with public aggTrades alone. It requires order-message data, consistent event semantics and a credible participant classification. The current code is a schema-strict causal feature builder only. It supports aggressive orders, additions, cancellations and signed size updates; it does not infer HFT identity. It rejects message-feed gaps longer than one hour by default rather than silently treating missing chunks as zero messages. The motivating empirical study uses classified NSE message traffic, so this mechanism is particularly relevant to Indian equity-market data but cannot be assumed to transfer to crypto. The current builder no forecast experiment is claimed. A full study must define a point-in-time liquidity target and account for message batching, feed latency, hidden liquidity and venue-specific message rules.

## Research grounding

- Abad, Massot, Nawn, Pascual & Yagüe (2025), *Message traffic and short-term illiquidity in high-speed markets*, Emerging Markets Review 65, 101251. https://doi.org/10.1016/j.ememar.2024.101251. The study motivates separating unexpected high-speed trader pressure and message components when forecasting immediacy costs and price impact.

The paper's participant classifications and venue-specific findings cannot be assumed available or transferable to the current crypto trade archive.
