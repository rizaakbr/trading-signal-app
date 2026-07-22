"""
Indicator Guide - explains every technical indicator used by the prediction model.
This page requires no model artifacts; it's pure reference content.
"""

import streamlit as st

st.title("📖 Indicator Guide")
st.caption(
    "What each technical indicator used by the model actually measures, "
    "and how traders typically interpret it."
)

st.info(
    "🔀 This model is trained on a **pool of multiple stocks** at once (not just "
    "one ticker). Because of that, every indicator below is expressed as a "
    "**relative/percentage value** rather than a raw price level — that's what "
    "lets one model make sense of stocks trading at very different price scales "
    "(e.g. a stock around Rp 9,000 vs. one around Rp 50)."
)

with st.expander("📈 Trend indicators — SMA & EMA", expanded=True):
    st.markdown("""
**SMA (Simple Moving Average)** / **EMA (Exponential Moving Average)** — the
(weighted) average close price over the last `w` periods. It smooths out
day-to-day noise to reveal the underlying trend direction. EMA weights recent
prices more heavily, so it reacts faster to new price action than SMA.

Rather than feeding the model the raw average (which is in Rupiah and not
comparable across stocks), the model uses **`price_vs_sma_w`** / **`price_vs_ema_w`**
— how far, in percent, the current price sits above or below that average.
Computed for windows **5, 10, 20, and 50** to capture short- vs medium-term trend.
A positive value means price is trading above its average (uptrend-ish); a large
positive value can also mean the stock is overextended and due for a pullback.
""")

with st.expander("⚡ Momentum indicators — RSI & MACD", expanded=True):
    st.markdown("""
**RSI (Relative Strength Index, 14-period)** — a momentum oscillator between
0-100 that compares the magnitude of recent gains to recent losses. Already
scale-free by construction, so no adjustment needed. Traditionally:
- RSI > 70 → potentially **overbought** (pullback/Sell zone)
- RSI < 30 → potentially **oversold** (bounce/Buy zone)

**MACD (Moving Average Convergence Divergence)** — normally the difference
between the 12-period and 26-period EMA, which is naturally expressed in price
units (Rupiah). The model instead uses **`macd_pct`**, **`macd_signal_pct`**, and
**`macd_hist_pct`** — the same MACD logic, but divided by the current price so
it's a percentage, comparable across stocks regardless of price level. The gap
between `macd_pct` and `macd_signal_pct` (i.e. `macd_hist_pct`) is a common
trend-momentum signal: `macd_pct` crossing above `macd_signal_pct` is often read
as bullish momentum building, and vice versa.
""")

with st.expander("📊 Volatility indicators — Bollinger Bands & rolling volatility", expanded=True):
    st.markdown("""
**Bollinger Bands** — a 20-period SMA with bands placed 2 standard deviations
above and below it. Already expressed in relative terms, no adjustment needed:
- `bb_width` — how wide the bands are relative to the average price (how volatile
  the stock currently is; narrow bands often precede a big move)
- `bb_pct` — where price sits within the bands (close to 1 = near the upper
  band/possibly overbought, close to 0 = near the lower band/possibly oversold)

**Rolling volatility (`volatility_10`)** — the standard deviation of daily
*percentage* returns (not price) over the last 10 days — already scale-free.
Higher volatility generally means bigger expected price swings.
""")

with st.expander("📦 Volume & momentum-lag features", expanded=True):
    st.markdown("""
**Volume features** — `volume_change` (day-over-day % change) and `volume_ratio`
(current volume relative to its own 10-day average) are both relative to the
stock's own volume baseline, so they're comparable across stocks with very
different typical trading volumes. A price move on unusually high relative
volume is generally considered more significant/credible than the same move on
thin volume.

**Lag return features (`return_lag_1/2/3/5`)** — the stock's own past
*percentage* returns over the last 1, 2, 3, and 5 days — already scale-free.
These let the model pick up on short-term momentum or mean-reversion patterns
directly from recent price action.
""")

st.divider()
st.info(
    "These indicators are combined by the model rather than used individually — "
    "no single indicator drives the Buy/Sell/Hold signal on its own. "
    "Head back to the Home page to run a prediction."
)
