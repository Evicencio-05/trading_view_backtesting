This Pine Script v6 strategy, titled "Breakout Sniper v8.3 [Audited]", is a sophisticated, adaptive momentum breakout trading system designed primarily for high-volatility intraday environments like 0DTE (Zero Days to Expiration) options on indices such as SPX, /ES, or QQQ. It uses a weighted heuristic scoring engine to generate directional long/short signals based on confluence across price action, volume, trend, and risk filters. The goal is to capture "sniper-like" high-conviction breakouts while minimizing whipsaws through trap avoidance, asymmetric risk-reward, and time-based theta decay protection.
Core Objectives

Entry Generation: Identify breakout opportunities with "fuzzy" logic via additive scores (separate for longs/shorts), rather than rigid rules, to balance win rate and trade frequency.
Adaptability: Operate in three user-selectable modes (Front-Run for aggressive early entries, Balanced for standard operation, Safe for high-precision filtering) to suit varying market conditions.
Risk Optimization: Enforce capital preservation with wide ATR-based stops, dynamic breakeven at 1R, fixed R:R targets (e.g., 1:4.1), and automatic exits for stagnant trades or session ends.
Visualization & Monitoring: Provide a real-time dashboard for scores, indicators, and filters, plus plot signals and levels for manual oversight.
0DTE Focus: Incorporate temporal decay hedges (e.g., max 45-min hold) to counter option time erosion in fast-moving sessions.

Key Components & Logic Flow

Inputs & Modes:
User-configurable parameters for scoring thresholds, filters, risk multiples, session times, etc.
Modes alter entry sensitivity: Front-Run uses delta overrides for quick triggers; Safe requires extreme confluence (score ≥7 + RVOL >2).

Calculations & Indicators:
Breakout Levels: 15-bar (configurable) highest high/low for resistance/support.
Volume Delta: Intra-bar proxy for order flow (signed volume based on candle range position), smoothed over 20 bars.
RVOL: Current volume vs. 50-bar average for conviction.
Vegas Wave: EMA(144/169) tunnel for institutional trend alignment.
MTF Trend: 15-min close vs. SMA(20) for higher-timeframe context.
ATR(14): Volatility for stops/targets.
VWAP: HLC3-based for extension filters.

Scoring Engine (Additive Integer System, Max ~8):
Primary (+2 each): Price crossover/under breakout levels; Volume delta above/below SMA.
Secondary (+1 each): RVOL > threshold (non-directional); Close above/below VWAP; Vegas bull/bear; MTF bull/bear.
Triggers only if score meets mode-specific threshold.

Trap Filters (Hard Gates):
Bad wick: >40% range rejection on entry candle.
Over-extension: >2% from VWAP.
Session check: Trades only within 09:30-16:00 (configurable).

Execution & Risk Management:
Entries: Long/short on valid triggers (flat position only).
Stops: Close ± ATR × 3.6 (wide to avoid hunting).
Targets: Initial risk × 4.1 R:R.
Breakeven: SL moves to entry at +1R.
Exits: TP/SL hit; Time/stagnant (after 45 min if move <0.6 ATR); EOD/session close (e.g., 15:55).
Position Sizing: 10% equity (configurable) with 0.04% commission.

Visuals & Alerts:
Plots: Signals (triangles), Vegas EMAs, VWAP, breakout levels.
Dashboard: Table with live scores, RVOL, delta bias, trends, traps, session status.
Alerts: Conditions for long/short entries.


Intended Use & Tuning

Backtesting: Optimize on 1-5 min charts with recent data (e.g., 2024-2026) focusing on Profit Factor >1.5 and drawdown <20%.
Tuning Tips: Adjust minScore (3-7) for frequency; rvolThresh (1.2-2.5) for quality; maxTradeMins (30-90) for theta; atrMultSL (2.5-5) for volatility tolerance.
Limitations: Relies on volume (best on liquid symbols); no pyramiding; assumes TradingView's calc_on_every_tick for realtime.
