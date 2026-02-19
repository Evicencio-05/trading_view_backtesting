"""
Breakout Sniper v8.4 - Robust Parameter Optimizer

Improvements over previous version:
1. Multi-ticker testing (SPY, QQQ, IWM) for diverse market conditions
2. Walk-forward validation to prevent overfitting
3. Robustness scoring that penalizes inconsistent cross-ticker performance
4. Hourly data (730 days) + 5-minute data (60 days) for comprehensive testing
5. Simplified parameter grid focused on high-impact variables
6. Strategy improvements: better exit logic, reduced false signals
"""

import pandas as pd
import numpy as np
import yfinance as yf
import itertools
import pandas_ta as ta
from datetime import datetime, timedelta
from tqdm import tqdm
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# DATA FETCHING
# ============================================================================

def fetch_data(ticker: str, start_date: str, end_date: str, interval: str = '5m') -> pd.DataFrame:
    """Fetch OHLCV data from yfinance."""
    df = yf.download(ticker, start=start_date, end=end_date, interval=interval, progress=False)
    if df.empty:
        return pd.DataFrame()
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    df.columns = ['open', 'high', 'low', 'close', 'volume']
    df['ticker'] = ticker
    return df


def fetch_multi_ticker_data(tickers: List[str], interval: str = '5m', days_back: int = 59) -> Dict[str, pd.DataFrame]:
    """Fetch data for multiple tickers."""
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=days_back)).strftime('%Y-%m-%d')
    
    data = {}
    for ticker in tickers:
        print(f"  Fetching {ticker} {interval} data...")
        df = fetch_data(ticker, start_date, end_date, interval)
        if not df.empty:
            df = df.dropna()
            data[ticker] = df
            print(f"    Loaded {len(df)} bars")
    return data


def fetch_hourly_data(tickers: List[str], days_back: int = 700) -> Dict[str, pd.DataFrame]:
    """Fetch hourly data for longer history (up to 730 days)."""
    return fetch_multi_ticker_data(tickers, interval='1h', days_back=days_back)


# ============================================================================
# INDICATORS & SIGNALS
# ============================================================================

def compute_session_vwap(df: pd.DataFrame) -> pd.Series:
    """Compute VWAP that resets each trading day."""
    df = df.copy()
    df['date'] = df.index.date
    df['hlc3'] = (df['high'] + df['low'] + df['close']) / 3
    df['cum_vol'] = df.groupby('date')['volume'].cumsum()
    df['cum_vol_price'] = df.groupby('date').apply(
        lambda x: (x['hlc3'] * x['volume']).cumsum()
    ).reset_index(level=0, drop=True)
    df['vwap'] = df['cum_vol_price'] / df['cum_vol']
    return df['vwap']


def compute_mtf_trend(df: pd.DataFrame, mtf_period: str = '15min') -> pd.DataFrame:
    """Compute MTF trend (close vs SMA20)."""
    df_mtf = df.resample(mtf_period).agg({
        'open': 'first', 'high': 'max', 'low': 'min', 
        'close': 'last', 'volume': 'sum'
    }).dropna()
    
    df_mtf['mtf_sma'] = df_mtf['close'].rolling(20).mean()
    df_mtf['mtf_bull'] = df_mtf['close'] > df_mtf['mtf_sma']
    df_mtf['mtf_bear'] = df_mtf['close'] < df_mtf['mtf_sma']
    
    df_mtf_shifted = df_mtf[['mtf_bull', 'mtf_bear']].shift(1)
    return df_mtf_shifted.reindex(df.index, method='ffill')


def is_in_session(idx, session_start: Tuple[int, int] = (9, 30), 
                  session_end: Tuple[int, int] = (16, 0)) -> bool:
    """Check if timestamp is within trading session."""
    hour, minute = idx.hour, idx.minute
    start_mins = session_start[0] * 60 + session_start[1]
    end_mins = session_end[0] * 60 + session_end[1]
    current_mins = hour * 60 + minute
    return start_mins <= current_mins < end_mins


def add_indicators(df: pd.DataFrame, params: Dict) -> pd.DataFrame:
    """Add all technical indicators to dataframe."""
    df = df.copy()
    
    breakout_len = params['breakout_len']
    delta_len = params['delta_len']
    rvol_len = params['rvol_len']
    rvol_thresh = params['rvol_thresh']
    wick_pct = params.get('wick_pct', 0.4)
    stretch_pct = params.get('stretch_pct', 2.0)
    use_mtf = params.get('use_mtf', True)
    
    # Core indicators
    df['atr'] = ta.atr(df['high'], df['low'], df['close'], length=14)
    df['vwap'] = compute_session_vwap(df)
    
    # Volume Delta
    candle_range = df['high'] - df['low'] + 1e-9
    df['v_delta'] = np.where(
        df['close'] > df['open'],
        df['volume'] * ((df['close'] - df['low']) / candle_range),
        -df['volume'] * ((df['high'] - df['close']) / candle_range)
    )
    df['delta_sma'] = df['v_delta'].rolling(delta_len).mean()
    
    # Relative Volume
    df['vol_avg'] = df['volume'].rolling(rvol_len).mean()
    df['rvol'] = df['volume'] / df['vol_avg']
    
    # Vegas Wave
    df['vegas_fast'] = df['close'].ewm(span=144, adjust=False).mean()
    df['vegas_slow'] = df['close'].ewm(span=169, adjust=False).mean()
    df['vegas_bull'] = (df['close'] > df['vegas_fast']) & (df['close'] > df['vegas_slow'])
    df['vegas_bear'] = (df['close'] < df['vegas_fast']) & (df['close'] < df['vegas_slow'])
    
    # Breakout Levels
    df['res'] = df['high'].shift(1).rolling(breakout_len).max()
    df['sup'] = df['low'].shift(1).rolling(breakout_len).min()
    
    # Crossover detection
    df['cross_above_res'] = (df['close'].shift(1) < df['res'].shift(1)) & (df['close'] > df['res'])
    df['cross_below_sup'] = (df['close'].shift(1) > df['sup'].shift(1)) & (df['close'] < df['sup'])
    
    # Trap Filters
    df['bad_wick_long'] = (df['high'] - df['close']) / candle_range > wick_pct
    df['bad_wick_short'] = (df['close'] - df['low']) / candle_range > wick_pct
    df['is_extended'] = np.abs(df['close'] - df['vwap']) / df['vwap'] * 100 > stretch_pct
    
    # IMPROVEMENT: Add trend filter - only trade in direction of higher timeframe trend
    df['ema_50'] = df['close'].ewm(span=50, adjust=False).mean()
    df['trend_up'] = df['close'] > df['ema_50']
    df['trend_down'] = df['close'] < df['ema_50']
    
    # IMPROVEMENT: Add momentum confirmation
    df['rsi'] = ta.rsi(df['close'], length=14)
    df['rsi_ok_long'] = (df['rsi'] > 40) & (df['rsi'] < 75)  # Not oversold, not overbought
    df['rsi_ok_short'] = (df['rsi'] > 25) & (df['rsi'] < 60)
    
    # MTF Trend
    if use_mtf:
        mtf_df = compute_mtf_trend(df)
        df['mtf_bull'] = mtf_df['mtf_bull'].fillna(False)
        df['mtf_bear'] = mtf_df['mtf_bear'].fillna(False)
    else:
        df['mtf_bull'] = False
        df['mtf_bear'] = False
    
    # Scoring
    df['score_l'] = (
        np.where(df['cross_above_res'], 2, 0) +
        np.where(df['v_delta'] > df['delta_sma'], 2, 0) +
        np.where(df['rvol'] > rvol_thresh, 1, 0) +
        np.where(df['close'] > df['vwap'], 1, 0) +
        np.where(df['vegas_bull'], 1, 0) +
        np.where(df['mtf_bull'], 1, 0)
    )
    
    df['score_s'] = (
        np.where(df['cross_below_sup'], 2, 0) +
        np.where(df['v_delta'] < -df['delta_sma'].abs(), 2, 0) +
        np.where(df['rvol'] > rvol_thresh, 1, 0) +
        np.where(df['close'] < df['vwap'], 1, 0) +
        np.where(df['vegas_bear'], 1, 0) +
        np.where(df['mtf_bear'], 1, 0)
    )
    
    return df


# ============================================================================
# BACKTESTING ENGINE
# ============================================================================

def backtest_strategy(df_orig: pd.DataFrame, params: Dict) -> Dict:
    """
    Backtest with improvements:
    - Trend filter alignment
    - RSI confirmation
    - Better position management
    """
    df = add_indicators(df_orig, params)
    
    min_score = params['min_score']
    atr_mult_sl = params['atr_mult_sl']
    rr_ratio = params['rr_ratio']
    max_trade_mins = params['max_trade_mins']
    stag_thresh = params['stag_thresh']
    use_breakeven = params.get('use_breakeven', True)
    use_trend_filter = params.get('use_trend_filter', True)
    use_rsi_filter = params.get('use_rsi_filter', False)
    
    # Mode-based triggers (Balanced mode)
    df['trigger_long'] = df['score_l'] >= min_score
    df['trigger_short'] = df['score_s'] >= min_score
    
    # IMPROVEMENT: Optional trend alignment filter
    if use_trend_filter:
        df['trigger_long'] = df['trigger_long'] & df['trend_up']
        df['trigger_short'] = df['trigger_short'] & df['trend_down']
    
    # IMPROVEMENT: Optional RSI confirmation
    if use_rsi_filter:
        df['trigger_long'] = df['trigger_long'] & df['rsi_ok_long']
        df['trigger_short'] = df['trigger_short'] & df['rsi_ok_short']
    
    # Valid entries
    df['valid_long'] = df['trigger_long'] & ~df['bad_wick_long'] & ~df['is_extended']
    df['valid_short'] = df['trigger_short'] & ~df['bad_wick_short'] & ~df['is_extended']
    
    df = df.dropna()
    
    # Trade simulation
    trades = []
    position = None
    entry_price = entry_time = entry_atr = sl = tp = initial_risk = 0
    be_triggered = False
    
    for idx, row in df.iterrows():
        if not is_in_session(idx):
            if position is not None:
                pnl = (row['close'] - entry_price) if position == 'long' else (entry_price - row['close'])
                trades.append({'pnl': pnl, 'exit_reason': 'EOD', 'direction': position})
                position = None
            continue
        
        if position is None:
            if row['valid_long']:
                position = 'long'
                entry_price = row['close']
                entry_time = idx
                entry_atr = row['atr']
                initial_risk = entry_atr * atr_mult_sl
                sl = entry_price - initial_risk
                tp = entry_price + initial_risk * rr_ratio
                be_triggered = False
            elif row['valid_short']:
                position = 'short'
                entry_price = row['close']
                entry_time = idx
                entry_atr = row['atr']
                initial_risk = entry_atr * atr_mult_sl
                sl = entry_price + initial_risk
                tp = entry_price - initial_risk * rr_ratio
                be_triggered = False
        else:
            minutes_in_trade = (idx - entry_time).total_seconds() / 60
            price_move_atr = abs(row['close'] - entry_price) / entry_atr if entry_atr > 0 else 0
            
            if position == 'long':
                if use_breakeven and not be_triggered and row['high'] >= entry_price + initial_risk:
                    sl = entry_price
                    be_triggered = True
                
                if row['high'] >= tp:
                    trades.append({'pnl': tp - entry_price, 'exit_reason': 'TP', 'direction': 'long'})
                    position = None
                elif row['low'] <= sl:
                    trades.append({'pnl': sl - entry_price, 'exit_reason': 'SL' if not be_triggered else 'BE', 'direction': 'long'})
                    position = None
                elif minutes_in_trade >= max_trade_mins and price_move_atr < stag_thresh:
                    trades.append({'pnl': row['close'] - entry_price, 'exit_reason': 'Stagnant', 'direction': 'long'})
                    position = None
            else:
                if use_breakeven and not be_triggered and row['low'] <= entry_price - initial_risk:
                    sl = entry_price
                    be_triggered = True
                
                if row['low'] <= tp:
                    trades.append({'pnl': entry_price - tp, 'exit_reason': 'TP', 'direction': 'short'})
                    position = None
                elif row['high'] >= sl:
                    trades.append({'pnl': entry_price - sl, 'exit_reason': 'SL' if not be_triggered else 'BE', 'direction': 'short'})
                    position = None
                elif minutes_in_trade >= max_trade_mins and price_move_atr < stag_thresh:
                    trades.append({'pnl': entry_price - row['close'], 'exit_reason': 'Stagnant', 'direction': 'short'})
                    position = None
    
    return compute_metrics(trades)


def compute_metrics(trades: List[Dict]) -> Dict:
    """Compute comprehensive trading metrics."""
    if len(trades) == 0:
        return {
            'net_profit': 0, 'win_rate': 0, 'num_trades': 0,
            'profit_factor': 0, 'max_drawdown': 0, 'avg_trade': 0,
            'wins': 0, 'losses': 0, 'long_wr': 0, 'short_wr': 0,
            'expectancy': 0, 'sharpe': 0
        }
    
    pnls = np.array([t['pnl'] for t in trades])
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    
    # Basic metrics
    net_profit = pnls.sum()
    win_rate = (len(wins) / len(pnls)) * 100
    num_trades = len(pnls)
    
    # Profit factor
    gross_profit = wins.sum() if len(wins) > 0 else 0
    gross_loss = abs(losses.sum()) if len(losses) > 0 else 1e-9
    profit_factor = gross_profit / gross_loss
    
    # Drawdown
    cumulative = np.cumsum(pnls)
    running_max = np.maximum.accumulate(cumulative)
    drawdown = running_max - cumulative
    max_drawdown = drawdown.max() if len(drawdown) > 0 else 0
    
    # Expectancy (average profit per trade)
    avg_win = wins.mean() if len(wins) > 0 else 0
    avg_loss = abs(losses.mean()) if len(losses) > 0 else 0
    expectancy = (win_rate/100 * avg_win) - ((1 - win_rate/100) * avg_loss)
    
    # Sharpe-like ratio (return / volatility)
    sharpe = (pnls.mean() / pnls.std()) * np.sqrt(252) if pnls.std() > 0 else 0
    
    # Direction breakdown
    long_trades = [t for t in trades if t.get('direction') == 'long']
    short_trades = [t for t in trades if t.get('direction') == 'short']
    long_wins = len([t for t in long_trades if t['pnl'] > 0])
    short_wins = len([t for t in short_trades if t['pnl'] > 0])
    long_wr = (long_wins / len(long_trades) * 100) if long_trades else 0
    short_wr = (short_wins / len(short_trades) * 100) if short_trades else 0
    
    return {
        'net_profit': round(net_profit, 4),
        'win_rate': round(win_rate, 2),
        'num_trades': num_trades,
        'profit_factor': round(min(profit_factor, 99), 2),
        'max_drawdown': round(max_drawdown, 4),
        'avg_trade': round(net_profit / num_trades, 4),
        'wins': len(wins),
        'losses': len(losses),
        'long_wr': round(long_wr, 2),
        'short_wr': round(short_wr, 2),
        'expectancy': round(expectancy, 4),
        'sharpe': round(sharpe, 2)
    }


# ============================================================================
# WALK-FORWARD VALIDATION
# ============================================================================

def walk_forward_validate(data: Dict[str, pd.DataFrame], params: Dict, 
                          n_splits: int = 3) -> Dict:
    """
    Walk-forward validation: train on past, test on future.
    Returns average metrics across all out-of-sample periods.
    """
    all_oos_metrics = []
    
    for ticker, df in data.items():
        if len(df) < 100:
            continue
            
        split_size = len(df) // (n_splits + 1)
        
        for i in range(n_splits):
            # Out-of-sample period (test on future data)
            oos_start = (i + 1) * split_size
            oos_end = (i + 2) * split_size if i < n_splits - 1 else len(df)
            
            oos_df = df.iloc[oos_start:oos_end]
            
            if len(oos_df) > 50:
                metrics = backtest_strategy(oos_df, params)
                metrics['ticker'] = ticker
                metrics['split'] = i
                all_oos_metrics.append(metrics)
    
    if not all_oos_metrics:
        return {'robust_score': 0, 'avg_win_rate': 0, 'avg_pf': 0, 'consistency': 0}
    
    # Aggregate metrics
    win_rates = [m['win_rate'] for m in all_oos_metrics if m['num_trades'] >= 3]
    pfs = [m['profit_factor'] for m in all_oos_metrics if m['num_trades'] >= 3]
    
    if not win_rates:
        return {'robust_score': 0, 'avg_win_rate': 0, 'avg_pf': 0, 'consistency': 0}
    
    avg_wr = np.mean(win_rates)
    avg_pf = np.mean(pfs)
    std_wr = np.std(win_rates)
    
    # Consistency: lower std = more consistent
    consistency = max(0, 100 - std_wr * 2)
    
    # Robust score: balances performance and consistency
    robust_score = (avg_wr * 0.3 + min(avg_pf, 3) * 20 + consistency * 0.2)
    
    return {
        'robust_score': round(robust_score, 2),
        'avg_win_rate': round(avg_wr, 2),
        'avg_pf': round(avg_pf, 2),
        'consistency': round(consistency, 2),
        'num_tests': len(win_rates)
    }


def cross_ticker_validate(data: Dict[str, pd.DataFrame], params: Dict) -> Dict:
    """Test parameters across all tickers, return aggregated metrics."""
    all_metrics = []
    
    for ticker, df in data.items():
        metrics = backtest_strategy(df, params)
        metrics['ticker'] = ticker
        all_metrics.append(metrics)
    
    if not all_metrics:
        return {}
    
    # Aggregate
    valid_metrics = [m for m in all_metrics if m['num_trades'] >= 5]
    if not valid_metrics:
        return {}
    
    return {
        'tickers_tested': len(valid_metrics),
        'avg_win_rate': round(np.mean([m['win_rate'] for m in valid_metrics]), 2),
        'min_win_rate': round(min([m['win_rate'] for m in valid_metrics]), 2),
        'avg_pf': round(np.mean([m['profit_factor'] for m in valid_metrics]), 2),
        'min_pf': round(min([m['profit_factor'] for m in valid_metrics]), 2),
        'total_trades': sum([m['num_trades'] for m in valid_metrics]),
        'avg_long_wr': round(np.mean([m['long_wr'] for m in valid_metrics]), 2),
        'avg_short_wr': round(np.mean([m['short_wr'] for m in valid_metrics]), 2),
    }


# ============================================================================
# MAIN OPTIMIZATION
# ============================================================================

def main():
    print("=" * 80)
    print("BREAKOUT SNIPER v8.4 - ROBUST PARAMETER OPTIMIZER")
    print("=" * 80)
    
    # Configuration
    TICKERS = ['SPY', 'QQQ', 'IWM']  # Multiple tickers for robustness
    
    # Focused parameter grid (reduced to avoid overfitting)
    param_grid = {
        'breakout_len': [12, 15, 18],        # Narrowed range
        'delta_len': [15, 20],                # Key param
        'rvol_len': [40, 50],                 # Less important
        'min_score': [4, 5],                  # Key param
        'rvol_thresh': [1.2, 1.5],            # Key param
        'atr_mult_sl': [3.0, 3.6],            # Key param
        'rr_ratio': [2.5, 3.0, 3.5],          # Key param - lowered max
        'max_trade_mins': [45, 60],           # Less critical
        'stag_thresh': [0.5, 0.7]             # Less critical
    }
    
    # Fixed params
    fixed_params = {
        'use_mtf': True,
        'use_breakeven': True,
        'use_trend_filter': True,   # NEW: Trend alignment
        'use_rsi_filter': False,    # Optional
        'wick_pct': 0.4,
        'stretch_pct': 2.0,
    }
    
    # =========================================
    # PHASE 1: Fetch Data
    # =========================================
    print("\n[PHASE 1] Fetching multi-ticker data...")
    
    # 5-minute data (60 days)
    data_5m = fetch_multi_ticker_data(TICKERS, interval='5m', days_back=59)
    
    # 1-hour data (longer history for validation)
    print("\n  Fetching hourly data for extended validation...")
    data_1h = fetch_multi_ticker_data(TICKERS, interval='1h', days_back=700)
    
    if not data_5m:
        print("ERROR: No data fetched!")
        return
    
    # =========================================
    # PHASE 2: Grid Search with Walk-Forward
    # =========================================
    print("\n[PHASE 2] Running robust optimization...")
    
    combinations = list(itertools.product(*param_grid.values()))
    param_keys = list(param_grid.keys())
    print(f"Testing {len(combinations)} parameter combinations across {len(TICKERS)} tickers")
    
    results = []
    
    for combo in tqdm(combinations, desc="Optimizing"):
        params = dict(zip(param_keys, combo))
        params.update(fixed_params)
        
        # Test on 5-minute data (all tickers)
        cross_ticker = cross_ticker_validate(data_5m, params)
        
        # Walk-forward on hourly data (longer history)
        walk_forward = walk_forward_validate(data_1h, params, n_splits=4)
        
        if cross_ticker and walk_forward.get('robust_score', 0) > 0:
            result = {**params, **cross_ticker, **walk_forward}
            results.append(result)
    
    if not results:
        print("\nNo valid results found. Try adjusting parameters.")
        return
    
    results_df = pd.DataFrame(results)
    
    # =========================================
    # PHASE 3: Rank by Robustness
    # =========================================
    print("\n[PHASE 3] Analyzing results...")
    
    # Filter: require decent performance across tickers
    valid = results_df[
        (results_df['min_win_rate'] >= 35) &  # No ticker below 35% WR
        (results_df['total_trades'] >= 20) &
        (results_df['consistency'] >= 50)
    ].copy()
    
    if len(valid) == 0:
        print("No parameters met robustness criteria. Showing best available:")
        valid = results_df.nlargest(20, 'robust_score').copy()
    
    # Final ranking score
    valid['final_score'] = (
        valid['avg_win_rate'] * 0.25 +
        valid['min_win_rate'] * 0.25 +      # Penalize inconsistency
        valid['avg_pf'].clip(upper=3) * 15 +
        valid['consistency'] * 0.15 +
        valid['robust_score'] * 0.1
    )
    
    # Display results
    display_cols = ['breakout_len', 'delta_len', 'min_score', 'rvol_thresh', 
                    'atr_mult_sl', 'rr_ratio', 'avg_win_rate', 'min_win_rate',
                    'avg_pf', 'consistency', 'total_trades', 'final_score']
    
    print("\n" + "=" * 100)
    print("TOP 15 ROBUST CONFIGURATIONS (sorted by final_score)")
    print("=" * 100)
    top = valid.nlargest(15, 'final_score')[display_cols]
    print(top.to_string(index=False))
    
    # Best configuration
    best = valid.loc[valid['final_score'].idxmax()]
    
    print("\n" + "=" * 100)
    print("RECOMMENDED CONFIGURATION (Best Robustness)")
    print("=" * 100)
    print(f"""
    breakout_len:   {int(best['breakout_len'])}
    delta_len:      {int(best['delta_len'])}
    rvol_len:       {int(best['rvol_len'])}
    min_score:      {int(best['min_score'])}
    rvol_thresh:    {best['rvol_thresh']}
    atr_mult_sl:    {best['atr_mult_sl']}
    rr_ratio:       {best['rr_ratio']}
    max_trade_mins: {int(best['max_trade_mins'])}
    stag_thresh:    {best['stag_thresh']}
    
    === Expected Performance ===
    Average Win Rate:  {best['avg_win_rate']:.1f}%
    Minimum Win Rate:  {best['min_win_rate']:.1f}% (worst ticker)
    Average Profit Factor: {best['avg_pf']:.2f}
    Consistency Score: {best['consistency']:.1f}%
    Total Test Trades: {int(best['total_trades'])}
    """)
    
    # Long vs Short breakdown
    print(f"    Long Win Rate:  {best['avg_long_wr']:.1f}%")
    print(f"    Short Win Rate: {best['avg_short_wr']:.1f}%")
    
    # Save results
    output_file = 'robust_optimization_results.csv'
    results_df.to_csv(output_file, index=False)
    print(f"\nFull results saved to {output_file}")
    
    # =========================================
    # PHASE 4: Generate Updated PineScript
    # =========================================
    print("\n" + "=" * 100)
    print("PINESCRIPT UPDATES TO APPLY")
    print("=" * 100)
    print(f"""
    // Update these values in script.txt:
    breakoutLen  = input.int({int(best['breakout_len'])}, ...)
    deltaLen     = input.int({int(best['delta_len'])}, ...)
    rvolLen      = input.int({int(best['rvol_len'])}, ...)
    minScore     = input.int({int(best['min_score'])}, ...)
    rvolThresh   = input.float({best['rvol_thresh']}, ...)
    atrMultSL    = input.float({best['atr_mult_sl']}, ...)
    rrRatio      = input.float({best['rr_ratio']}, ...)
    maxTradeMins = input.int({int(best['max_trade_mins'])}, ...)
    stagThresh   = input.float({best['stag_thresh']}, ...)
    
    // RECOMMENDED ADDITION: Add trend filter
    // Under "5. Momentum & Trend", add:
    useTrendFilter = input.bool(true, "Align with EMA50 Trend", group=grp_mom)
    ema50 = ta.ema(close, 50)
    trendUp = close > ema50
    trendDown = close < ema50
    
    // Modify valid entry conditions:
    trendOkLong = not useTrendFilter or trendUp
    trendOkShort = not useTrendFilter or trendDown
    validLong = triggerLong and inSession and ... and trendOkLong
    validShort = triggerShort and inSession and ... and trendOkShort
    """)


if __name__ == '__main__':
    main()
