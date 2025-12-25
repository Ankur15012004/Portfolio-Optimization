import pandas as pd
import numpy as np
import os
from datetime import datetime
from typing import Tuple, List, Dict
from dataclasses import dataclass

# --- IMPORTS FROM YOUR MODULES ---
from src.production_hmm import get_historical_regimes_dataframe

from src.optimizer import (
    prepare_core_returns_and_regimes,
    compute_regime_statistics_hard,
    get_core_weights_for_regime,
    build_full_portfolio_weights
)

from src.regime_allocator import (
    _map_regime_label_to_simple,
    _get_regime_budgets,
    SATELLITE_UNIVERSE,
    CRYPTO_ACTIVE,
    DEFAULT_SATELLITE_PREFERENCE,
    DEFAULT_CRYPTO_PREFERENCE
)

# Define path to data
DATA_FILE_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'eigen_fund_equity_prices.csv')

# ==============================================================================
# CLASS DEFINITIONS
# ==============================================================================

@dataclass
class PortfolioState:
    """
    Represents the state of the fund at a specific point in time.
    """
    date: datetime
    holdings: pd.Series  # Index = Ticker, Value = Number of Shares
    cash: float          # USD cash balance
    nav: float           # Total Net Asset Value
    last_regime: str     # The regime used for the last allocation
    last_rebalance_date: datetime

# ==============================================================================
# MAIN BACKTEST FUNCTION
# ==============================================================================

def run_backtest(initial_nav: float = 100_000.0, cash_buffer: float = 0.02) -> pd.DataFrame:
    """
    Executes the full event-driven backtest.
    """
    print(f"\n--- 🚀 STARTING BACKTEST SIMULATION ---")
    print(f"💰 Initial Capital: ${initial_nav:,.2f}")
    print(f"🛡️  Cash Buffer:    {cash_buffer:.1%}")

    # -------------------------------------------------------------------------
    # 1. Load & Align Data
    # -------------------------------------------------------------------------
    prices = load_price_data()
    regimes = load_regime_history()
    prices, regimes = align_prices_and_regimes(prices, regimes)
    
    trading_dates = prices.index
    print(f"✅ Data aligned. Trading days: {len(trading_dates)}")

    # -------------------------------------------------------------------------
    # 2. Precompute Regime Statistics (The "Brain")
    # -------------------------------------------------------------------------
    print("   ... Precomputing regime statistics from history ...")
    core_returns, regime_labels_for_stats = prepare_core_returns_and_regimes()
    regime_stats = compute_regime_statistics_hard(core_returns, regime_labels_for_stats)
    print("   ✅ Regime stats computed.")

    # -------------------------------------------------------------------------
    # 3. Initialize Portfolio (t=0)
    # -------------------------------------------------------------------------
    t0 = trading_dates[0]
    t0_price = prices.loc[t0]
    
    # Map verbose HMM label to simple "Bull/Bear/Neutral"
    t0_regime_verbose = regimes.loc[t0]
    t0_regime_simple = _map_regime_label_to_simple(t0_regime_verbose)
    
    print(f"   ... Initializing on {t0.date()} in {t0_regime_simple} regime ...")

    # Generate Initial Weights using specific logic
    initial_target_weights = generate_target_weights(
        regime_simple=t0_regime_simple,
        regime_stats=regime_stats
    )

    # Buy the initial portfolio
    state = initialize_portfolio(
        initial_nav=initial_nav,
        first_date=t0,
        first_prices=t0_price,
        target_weights=initial_target_weights,
        cash_buffer=cash_buffer,
        first_regime_label=t0_regime_simple
    )

    # -------------------------------------------------------------------------
    # 4. The Loop (t=1 to T)
    # -------------------------------------------------------------------------
    history = {
        "date": [t0],
        "NAV": [state.nav],
        "return": [0.0],
        "regime": [t0_regime_simple],
        "turnover": [0.0],
        "trade_cost": [0.0],
        "cash": [state.cash]
    }

    previous_nav = state.nav
    
    # Loop over subsequent days
    for date in trading_dates[1:]:
        # A. Get Today's Data
        price_t = prices.loc[date]
        regime_verbose_t = regimes.loc[date]
        regime_simple_t = _map_regime_label_to_simple(regime_verbose_t)
        
        # B. Mark-to-Market (Update NAV based on price moves before trading)
        nav_before_trade = compute_nav(state.holdings, state.cash, price_t)
        
        # C. Check for Regime Change
        # Logic: We rebalance immediately if the economic regime changes.
        # (You can add MIN_DAYS logic here later if you want to reduce turnover)
        if regime_simple_t != state.last_regime:
            # 1. Generate new target weights for the new regime
            target_weights = generate_target_weights(
                regime_simple=regime_simple_t,
                regime_stats=regime_stats
            )
            
            # 2. Execute Trades
            state, turnover, cost = rebalance_to_target_weights(
                current_state=state,
                target_weights=target_weights,
                current_prices=price_t,
                cash_buffer=cash_buffer,
                date=date,
                regime_label=regime_simple_t
            )
        else:
            # No Trade: Update metadata only
            state.nav = nav_before_trade
            state.date = date
            turnover = 0.0
            cost = 0.0

        # D. Calculate Daily Return
        daily_ret = (state.nav / previous_nav) - 1 if previous_nav > 0 else 0.0
        previous_nav = state.nav

        # E. Record Data
        history["date"].append(date)
        history["NAV"].append(state.nav)
        history["return"].append(daily_ret)
        history["regime"].append(regime_simple_t)
        history["turnover"].append(turnover)
        history["trade_cost"].append(cost)
        history["cash"].append(state.cash)

    # -------------------------------------------------------------------------
    # 5. Assembly & Analytics
    # -------------------------------------------------------------------------
    results_df = pd.DataFrame(history)
    results_df.set_index("date", inplace=True)
    
    print("\n✅ Backtest Complete.")
    
    # Quick Performance Stats
    total_ret = (state.nav / initial_nav) - 1
    days = len(results_df)
    ann_ret = (1 + total_ret) ** (252 / days) - 1
    ann_vol = results_df["return"].std() * np.sqrt(252)
    sharpe = (ann_ret - 0.02) / ann_vol if ann_vol > 0 else 0.0 # Assuming 2% Rf
    
    print(f"   Final NAV:    ${state.nav:,.2f}")
    print(f"   Total Return: {total_ret:.2%}")
    print(f"   Ann. Return:  {ann_ret:.2%}")
    print(f"   Ann. Vol:     {ann_vol:.2%}")
    print(f"   Sharpe Ratio: {sharpe:.2f}")
    
    return results_df

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def generate_target_weights(regime_simple: str, regime_stats: dict) -> pd.Series:
    """
    Bridge function: Connects Backtest Engine -> Regime Allocator -> Optimizer.
    It fetches the specific budgets (Sat/Crypto) for the regime and builds full weights.
    """
    # 1. Get Core Weights (Optimizer)
    core_weights = get_core_weights_for_regime(regime_simple, regime_stats)
    
    # 2. Get Budgets (Regime Allocator)
    # This ensures we use the exact configuration from production (e.g. 20% Sat in Bull)
    sat_budget, crypto_budget = _get_regime_budgets(regime_simple)
    
    # 3. Build Full Portfolio (Optimizer)
    full_weights = build_full_portfolio_weights(
        core_weights=core_weights,
        satellite_universe=SATELLITE_UNIVERSE,
        crypto_universe=CRYPTO_ACTIVE,
        satellite_budget=sat_budget,
        crypto_budget=crypto_budget,
        satellite_preference=DEFAULT_SATELLITE_PREFERENCE,
        crypto_preference=DEFAULT_CRYPTO_PREFERENCE
    )
    
    return full_weights

def load_price_data() -> pd.DataFrame:
    if not os.path.exists(DATA_FILE_PATH):
        raise FileNotFoundError(f"❌ Critical: Price file not found at {DATA_FILE_PATH}")
    
    df = pd.read_csv(DATA_FILE_PATH, parse_dates=True, index_col=0)
    df.sort_index(inplace=True)
    df = df.apply(pd.to_numeric, errors='coerce')
    df[df <= 0] = np.nan
    return df

def load_regime_history() -> pd.Series:
    hmm_df = get_historical_regimes_dataframe()
    if 'Regime_Label' not in hmm_df.columns:
        raise KeyError("❌ 'Regime_Label' column missing from HMM output.")
    regime_series = hmm_df['Regime_Label']
    if not isinstance(regime_series.index, pd.DatetimeIndex):
        regime_series.index = pd.to_datetime(regime_series.index)
    return regime_series

def align_prices_and_regimes(prices: pd.DataFrame, regimes: pd.Series):
    common_index = prices.index.intersection(regimes.index)
    if len(common_index) == 0:
        raise ValueError("❌ No overlapping dates found!")
    return prices.loc[common_index].sort_index(), regimes.loc[common_index].sort_index()

def compute_nav(holdings: pd.Series, cash: float, current_prices: pd.Series) -> float:
    aligned_prices = current_prices.reindex(holdings.index).fillna(0.0)
    equity_value = (holdings * aligned_prices).sum()
    return equity_value + cash

def initialize_portfolio(initial_nav: float, first_date: datetime, first_prices: pd.Series, 
                         target_weights: pd.Series, cash_buffer: float, first_regime_label: str) -> PortfolioState:
    investable_capital = initial_nav * (1 - cash_buffer)
    valid_prices = first_prices.dropna()
    target_weights = target_weights.reindex(valid_prices.index).fillna(0.0)
    
    target_dollars = investable_capital * target_weights
    shares = np.floor(target_dollars / valid_prices)
    
    cost_to_buy = shares * valid_prices
    starting_cash = initial_nav - cost_to_buy.sum()
    
    state = PortfolioState(
        date=first_date,
        holdings=shares,
        cash=starting_cash,
        nav=cost_to_buy.sum() + starting_cash,
        last_regime=first_regime_label,
        last_rebalance_date=first_date
    )
    return state

def rebalance_to_target_weights(current_state: PortfolioState, target_weights: pd.Series, 
                                current_prices: pd.Series, cash_buffer: float, 
                                date: datetime, regime_label: str, tc_rate: float = 0.001) -> Tuple[PortfolioState, float, float]:
    
    # 1. Mark-to-Market
    nav_before = compute_nav(current_state.holdings, current_state.cash, current_prices)
    target_invested_capital = nav_before * (1 - cash_buffer)
    
    # 2. Filter for Validity (The IPO Check)
    valid_prices = current_prices.dropna()
    
    # Align target weights to what actually exists today
    target_weights = target_weights.reindex(valid_prices.index).fillna(0.0)
    
    # --- 🛠️ THE FIX IS HERE 🛠️ ---
    # If we dropped assets (like pre-IPO PLTR), the weights might sum to 0.90 instead of 1.0.
    # We must re-normalize so we invest 100% of our risk capital into the *available* assets.
    current_sum = target_weights.sum()
    if current_sum > 0:
        target_weights = target_weights / current_sum
    # -----------------------------
    
    # 3. Calculate Target Dollars
    target_dollars = target_invested_capital * target_weights
    target_shares = np.floor(target_dollars / valid_prices)
    
    # ... (Rest of the function stays exactly the same) ...
    
    current_holdings = current_state.holdings.reindex(valid_prices.index).fillna(0.0)
    delta_shares = target_shares - current_holdings
    
    total_trade_value = (delta_shares.abs() * valid_prices).sum()
    trade_cost = total_trade_value * tc_rate
    cash_flow_from_trades = -(delta_shares * valid_prices).sum()
    
    new_cash = current_state.cash + cash_flow_from_trades - trade_cost
    new_holdings = target_shares
    new_nav = compute_nav(new_holdings, new_cash, valid_prices)
    
    turnover_pct = total_trade_value / nav_before if nav_before > 0 else 0.0
    
    new_state = PortfolioState(
        date=date,
        holdings=new_holdings,
        cash=new_cash,
        nav=new_nav,
        last_regime=regime_label,
        last_rebalance_date=date
    )
    return new_state, turnover_pct, trade_cost

if __name__ == "__main__":
    # Test Run
    df = run_backtest(initial_nav=100000)
    # ... after running df = run_backtest(...)

    print("\n--- 💸 COST ANALYSIS ---")
    # 1. Total fees paid over 15 years
    total_fees = df['trade_cost'].sum()
    print(f"Total Transaction Costs Paid: ${total_fees:,.2f}")

    # 2. Average turnover when we DO trade
    avg_turnover = df[df['turnover'] > 0]['turnover'].mean()
    print(f"Avg Turnover (on rebalance days): {avg_turnover:.2%}")

    # 3. Show me a day where we actually traded!
    print("\n--- 📅 SAMPLE REBALANCE DAY ---")
    rebalance_days = df[df['turnover'] > 0]
    if not rebalance_days.empty:
        print(rebalance_days.head(1)) # Show the first rebalance event
    else:
        print("No rebalancing occurred (unlikely!)")
    print("\nLast 5 days of performance:")
    print(df.tail())