import pandas as pd
import os
import shutil
from datetime import datetime

from src.daily_runner import load_holdings, get_latest_prices
from src.live_system import generate_target_portfolio

# Define Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '..', 'data')
HOLDINGS_FILE = os.path.join(DATA_DIR, 'holdings.csv')
HISTORY_FILE = os.path.join(DATA_DIR, 'live_history.csv')
BACKUP_DIR = os.path.join(DATA_DIR, 'backups')
FEES_FILE = os.path.join(DATA_DIR, 'fees_history.csv')  # <--- NEW PATH

# CONFIG
TC_RATE = 0.001  # 0.1% Transaction Cost

def get_last_regime():
    """
    Reads the history to find the PREVIOUS regime.
    Handles the case where daily_runner just added today's row.
    """
    if not os.path.exists(HISTORY_FILE):
        return None
    df = pd.read_csv(HISTORY_FILE)
    if df.empty:
        return None
        
    # Check if the last row is TODAY (because daily_runner just ran)
    today_str = datetime.now().strftime('%Y-%m-%d')
    last_row = df.iloc[-1]
    
    if str(last_row['Date']) == today_str:
        # The runner just ran! We need to look at the row BEFORE this one.
        if len(df) < 2:
            return None # No history before today (Day 0)
        return df.iloc[-2]['Regime']
    else:
        # Runner hasn't run yet (or running manually), so last row is yesterday
        return last_row['Regime']

def execute_simulated_trades():
    print("\n💸 SIMULATING TRADE EXECUTION (Smart Logic)")
    print("============================================")

    # 1. Load Current State
    # Note: load_holdings returns 3 values now (assets, cash, df), so we use _ to ignore the 3rd
    current_assets, current_cash, _ = load_holdings() 
    prices = get_latest_prices()
    
    # Calculate Total NAV
    equity_val = sum([current_assets[t] * prices.get(t,0) for t in current_assets])
    total_nav = equity_val + current_cash
    
    # 2. DECISION LOGIC: SHOULD WE TRADE?
    target_weights, meta = generate_target_portfolio(force=True)
    
    if target_weights is None:
        print("System Error: No weights generated.")
        return

    today_regime = meta.get('simple_regime')
    last_regime = get_last_regime()
    
    # Check if we are starting fresh (Cash is > 98% of NAV)
    is_cash_heavy = (current_cash / total_nav) > 0.98
    
    print(f"   Today's Regime:     {today_regime}")
    print(f"   Yesterday's Regime: {last_regime}")
    
    should_trade = False
    
    if is_cash_heavy:
        print("   ✅ TRIGGER: Initializing Fund (Cash Heavy)")
        should_trade = True
    elif last_regime and today_regime != last_regime:
        print("   ✅ TRIGGER: Regime Change Detected")
        should_trade = True
    else:
        # One last check: If we have NO history (Day 0) but not cash heavy?
        if last_regime is None and not is_cash_heavy:
             # Assuming we are continuing a manual start
             print("   🛑 HOLD: No previous history to compare.")
             should_trade = False
        elif today_regime == last_regime:
             print("   🛑 HOLD: Regime Unchanged. Saving Fees.")
             should_trade = False

    if not should_trade:
        print("   No trades executed.")
        return

    # 3. IF TRADING: Execute Logic
    print(f"   ... Executing Rebalance to {today_regime} ...")
    
    CASH_BUFFER_PCT = 0.02
    investable_nav = total_nav * (1 - CASH_BUFFER_PCT)

    new_holdings = {}
    total_trade_volume = 0.0
    total_fees = 0.0
    
    all_tickers = set(target_weights.index).union(set(current_assets.keys()))
    
    for ticker in all_tickers:
        price = prices.get(ticker, 0.0)
        
        if price == 0:
            if ticker in current_assets:
                new_holdings[ticker] = current_assets[ticker]
            continue

        weight = target_weights.get(ticker, 0.0)
        target_val = investable_nav * weight
        
        # Fractional Crypto Logic
        if "-USD" in ticker:
            target_shares = round(target_val / price, 4)
        else:
            target_shares = int(target_val / price)
            
        current_share_count = current_assets.get(ticker, 0)
        
        # Differential Fee Logic
        diff_shares = target_shares - current_share_count
        
        if abs(diff_shares) > 0:
            trade_value = abs(diff_shares) * price
            fee = trade_value * TC_RATE
            total_trade_volume += trade_value
            total_fees += fee

        if target_shares > 0:
            new_holdings[ticker] = target_shares

    # Final Cash Calculation
    final_stock_value = sum([new_holdings[t] * prices.get(t,0) for t in new_holdings])
    final_cash = total_nav - final_stock_value - total_fees
    
    # Save Updates (Holdings)
    os.makedirs(BACKUP_DIR, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    shutil.copy(HOLDINGS_FILE, os.path.join(BACKUP_DIR, f'holdings_{timestamp}.csv'))
    
    with open(HOLDINGS_FILE, 'w') as f:
        f.write("Ticker,Shares\n")
        f.write(f"CASH,{final_cash:.2f}\n") 
        for ticker, shares in new_holdings.items():
            f.write(f"{ticker},{shares}\n")

    # --- 🆕 SAVE FEES TO HISTORY ---
    # This allows the dashboard to show "Total Fees Paid"
    if total_fees > 0:
        is_new_file = not os.path.exists(FEES_FILE)
        with open(FEES_FILE, 'a') as f:
            if is_new_file:
                f.write("Date,Fees\n")
            today_str = datetime.now().strftime('%Y-%m-%d')
            f.write(f"{today_str},{total_fees:.4f}\n")
    # -------------------------------
            
    print("\n✅ EXECUTION COMPLETE.")
    print(f"   Turnover Volume: ${total_trade_volume:,.2f}")
    print(f"   Transaction Fee: ${total_fees:,.2f} ({TC_RATE:.1%})") 
    print(f"   New Cash Bal:    ${final_cash:,.2f}")

if __name__ == "__main__":
    execute_simulated_trades()