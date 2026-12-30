# BTC 15-Minute Kalshi Signal Bot (v4)

A read-only Streamlit dashboard that polls public market-data endpoints, locks predictions once made, tracks wins/losses over time, and adapts its weights using statistics, time-of-day performance, and chart patterns.

## What's New in v4

- **Prediction Lock:** Once a market reaches **≤ 12 minutes remaining** and the bot issues a prediction, that call is **locked** to the market ticker and saved to `bot_learning_history.json`. It will not flip-flop during the rest of the 15-minute window.
- **Win / Loss Tracker:** Automatically checks settled markets after close (first trying Kalshi's official `result` field, then falling back to spot vs. locked strike) and updates total **Wins**, **Losses**, and **Win Rate**.
- **Adaptive Learning:** Over time, the bot updates:
  - **Feature weights** (`ema_trend`, `rsi_bias`, `macd_bias`, `mom_5m`, `mom_15m`, `exchange_agreement`, `strike_distance`) via online updates after every win/loss.
  - **Time-of-day stats** (UTC hour win rates) that gently adjust confidence once an hour has ≥ 3 settled trades.
  - **Chart pattern stats** (hammer, shooting star, bullish/bearish engulfing, range breakout/breakdown, staircase trends, volume surges) that adjust confidence once a pattern has ≥ 3 settled trades.
- **Independent API Routing:** Prediction (default: Coinbase) and Flip/Reversal Indicator (default: Kraken) remain on separate API feeds.

## Important note on cloud hosting

On ephemeral containers (like free Streamlit Cloud restarts), `bot_learning_history.json` resets when the container restarts. For permanent history, run locally or mount a persistent volume.
