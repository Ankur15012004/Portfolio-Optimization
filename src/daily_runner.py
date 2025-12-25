import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
from typing import Tuple

from data.data_importer import main as run_importer
from src.live_system import generate_target_portfolio

# Define Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '..', 'data')
HOLDINGS_FILE = os.path.join(DATA_DIR, 'holdings.csv')
HISTORY_FILE = os.path.join(DATA_DIR, 'live_history.csv')

# LOAD BOTH PRICE FILES
EQUITY_FILE = os.path.join(DATA_DIR, 'eigen_fund_equity_prices.csv')
CRYPTO_FILE = os.path.join(DATA_DIR, 'eigen_fund_crypto_prices.csv')

# 🏦 CONFIG: RISK FREE RATE (Interest on Cash)
ANNUAL_RISK_FREE_RATE = 0.04  # 4.0% APY

def load_holdings() -> Tuple[dict, float, pd.DataFrame]:
    """Returns assets, cash, AND the full dataframe (for saving back)."""
    if not os.path.exists(HOLDINGS_FILE):
        raise FileNotFoundError(f"❌ Missing {HOLDINGS_FILE}. Please create it!")
    
    df = pd.read_csv(HOLDINGS_FILE)
    cash_row = df[df['Ticker'] == 'CASH']
    current_cash = float(cash_row['Shares'].iloc[0]) if not cash_row.empty else 0.0
    assets = df[df['Ticker'] != 'CASH'].set_index('Ticker')['Shares'].to_dict()
    return assets, current_cash, df

def save_cash_update(new_cash: float, original_df: pd.DataFrame):
    """Updates the CASH row in the CSV."""
    df = original_df[original_df['Ticker'] != 'CASH'].copy()
    new_row = pd.DataFrame([{'Ticker': 'CASH', 'Shares': new_cash}])
    df = pd.concat([new_row, df], ignore_index=True)
    df.to_csv(HOLDINGS_FILE, index=False)

def get_latest_prices() -> dict:
    prices = {}
    if os.path.exists(EQUITY_FILE):
        df_eq = pd.read_csv(EQUITY_FILE, index_col=0, parse_dates=True)
        if not df_eq.empty: prices.update(df_eq.iloc[-1].to_dict())
    if os.path.exists(CRYPTO_FILE):
        df_cry = pd.read_csv(CRYPTO_FILE, index_col=0, parse_dates=True)
        if not df_cry.empty: prices.update(df_cry.iloc[-1].to_dict())
    return prices

def check_if_already_ran_today() -> bool:
    """Checks if today's date exists in history."""
    if not os.path.exists(HISTORY_FILE): return False
    try:
        df = pd.read_csv(HISTORY_FILE)
        if df.empty: return False
        
        # --- LOGIC UPDATE: CHECK AGAINST DATA DATE, NOT CLOCK ---
        # We need to know what 'today' means according to the market data
        today_str = datetime.now().strftime('%Y-%m-%d') # Default fallback
        if os.path.exists(EQUITY_FILE):
             df_prices = pd.read_csv(EQUITY_FILE, index_col=0, parse_dates=True)
             if not df_prices.empty:
                 today_str = df_prices.index[-1].strftime('%Y-%m-%d')

        # Check if the last row matches the DATA date
        return str(df.iloc[-1]['Date']) == today_str
    except Exception:
        return False

def main():
    print("\n🚀 EIGEN-FUND DAILY RUNNER (Robust V2)")
    print("========================================")
    
    # 1. UPDATE DATA
    print("\n1️⃣  Updating Market Data...")
    run_importer()
    
    # 2. ACCRUE INTEREST (With Safety Lock)
    print("\n2️⃣  Processing Overnight Interest...")
    assets, cash, df_holdings = load_holdings()
    
    # --- 🛡️ SAFETY CHECK 🛡️ ---
    if check_if_already_ran_today():
        print("    ⚠️  Pipeline already ran for this market date. Skipping Interest Payment.")
    elif cash > 0:
        daily_rate = ANNUAL_RISK_FREE_RATE / 365.0
        interest = cash * daily_rate
        new_cash = cash + interest
        
        print(f"    🏦 Cash Balance:   ${cash:,.2f}")
        print(f"    📈 Interest Earned: +${interest:.2f} (Rate: {ANNUAL_RISK_FREE_RATE:.1%})")
        print(f"    💰 New Balance:    ${new_cash:,.2f}")
        
        save_cash_update(new_cash, df_holdings)
        cash = new_cash 
    else:
        print("    No cash to earn interest.")
    # ---------------------------

    # 3. CALCULATE NAV
    print("\n3️⃣  Calculating Today's NAV...")
    prices = get_latest_prices()
    
    equity_value = 0.0
    print(f"    {'Ticker':<10} {'Shares':<10} {'Price':<10} {'Value':<10}")
    print("    " + "-"*40)
    
    for ticker, shares in assets.items():
        price = prices.get(ticker, 0.0)
        val = shares * price
        equity_value += val
        print(f"    {ticker:<10} {shares:<10.4f} ${price:<9.2f} ${val:,.2f}")
        
    total_nav = equity_value + cash
    print("    " + "-"*40)
    print(f"    💰 CASH:       ${cash:,.2f}")
    print(f"    📈 TOTAL NAV:  ${total_nav:,.2f}")

    # 4. RECORD HISTORY
    print("\n4️⃣  Updating Flight Recorder (History)...")
    
    # --- 🧠 QUANT FIX: USE DATA DATE ---
    # We ignore local time (IST/EST). We simply ask: "What is the latest date in the price file?"
    # This guarantees we align with S&P 500 data.
    if os.path.exists(EQUITY_FILE):
        df_prices = pd.read_csv(EQUITY_FILE, index_col=0, parse_dates=True)
        if not df_prices.empty:
            today_str = df_prices.index[-1].strftime('%Y-%m-%d')
        else:
            today_str = datetime.now().strftime('%Y-%m-%d')
    else:
        today_str = datetime.now().strftime('%Y-%m-%d')
    # -----------------------------------
    
    if os.path.exists(HISTORY_FILE):
        history_df = pd.read_csv(HISTORY_FILE)
    else:
        history_df = pd.DataFrame(columns=['Date', 'NAV', 'Cash', 'Regime', 'Daily_Return'])

    daily_ret = 0.0
    if not history_df.empty:
        # Find the last row that ISN'T today (yesterday)
        if str(history_df.iloc[-1]['Date']) == today_str and len(history_df) > 1:
            last_nav = history_df.iloc[-2]['NAV']
        elif str(history_df.iloc[-1]['Date']) != today_str:
            last_nav = history_df.iloc[-1]['NAV']
        else:
            last_nav = total_nav # Day 0 re-run case

        if last_nav > 0:
            daily_ret = (total_nav / last_nav) - 1

    weights_package = generate_target_portfolio(force=True)
    if weights_package[0] is None:
         regime = "Unknown"
         target_weights = None
    else:
         target_weights, meta = weights_package
         regime = meta.get('simple_regime', 'Unknown')

    new_row = {
        'Date': today_str, 'NAV': total_nav, 'Cash': cash, 'Regime': regime, 'Daily_Return': daily_ret
    }
    
    if not history_df.empty and str(history_df.iloc[-1]['Date']) == today_str:
        print(f"    ⚠️  Entry for {today_str} already exists. Overwriting...")
        history_df.iloc[-1] = new_row
    else:
        new_row_df = pd.DataFrame([new_row])
        history_df = pd.concat([history_df, new_row_df], ignore_index=True)
    
    history_df.to_csv(HISTORY_FILE, index=False)
    print(f"    ✅ Recorded: {today_str} | NAV: ${total_nav:,.2f} | {regime}")

    # 5. GENERATE TRADES
    print("\n5️⃣  Generating Trade Ticket (For Tomorrow)...")
    
    if target_weights is None:
        print("    😴 No trades needed (Regime unchanged).")
    else:
        print(f"    🎯 Target Regime: {regime}")
        print(f"    ℹ️  Logic: {meta.get('core_budget', 0):.0%} Core | {meta.get('satellite_budget', 0):.0%} Satellites | {meta.get('crypto_budget', 0):.0%} Crypto")
        print("    ------------------------------------------")
        print(f"    {'ACTION':<6} {'TICKER':<10} {'QTY':<8} {'EST. COST'}")
        
        investable_nav = total_nav * 0.98

        for ticker, weight in target_weights.items():
            price = prices.get(ticker, 0.0)
            if price == 0: 
                print(f"    ⚠️  SKIP: {ticker} (Price not found)")
                continue
            
            target_val = investable_nav * weight
            current_shares = assets.get(ticker, 0.0)
            current_val = current_shares * price
            diff_val = target_val - current_val
            
            if "-USD" in ticker:
                diff_shares = round(diff_val / price, 4)
            else:
                diff_shares = int(diff_val / price)
            
            if abs(diff_shares) > 0:
                action = "BUY" if diff_shares > 0 else "SELL"
                cost = abs(diff_shares) * price
                print(f"    {action:<6} {ticker:<10} {abs(diff_shares):<8} ${cost:,.2f}")

    print("\n✅ DAILY RUN COMPLETE.")

if __name__ == "__main__":
    main()