import yfinance as yf
import pandas as pd
import os
from datetime import datetime
import numpy as np 
import logging 

# =========================
# CONFIG
# =========================
WEATHERMAN_TICKERS = ['SPY', '^VIX']

# ... (TICKERS lists remain the same) ...
CORE_UNIVERSE_TICKERS = [
    # Stocks (40)
    'NVDA', 'AAPL', 'MSFT', 'PLTR', 'WDC', 'STX', 'MRVL', 'ANET',   # Info Tech
    'UNH', 'ISRG', 'JNJ', 'DHR', 'NVO',                             # Healthcare
    'JPM', 'BAC', 'WFC', 'C', 'V',                                  # Financials
    'TSLA', 'AMZN', 'RCL', 'TPR',                                   # Consumer Discretionary
    'GOOGL', 'META', 'DIS',                                         # Communication Services
    'GE', 'GEV', 'CAT', 'HON',                                      # Industrials
    'NRG', 'NEE', 'XOM',                                            # Energy
    'NEM', 'FNV', 'AEM',                                            # Materials
    'PG', 'WMT',                                                     # Consumer Staples
    'DUK', 'VST',                                                    # Utilities
    'PLD',                                                          # Real Estate
    # ETFs (10)
    'SPY', 'VTI', 'QQQ', 'VGT', 'XLF', 'XLV', 'XLE', 
    'BKCH', 'FDVV', 'SCHD'
]

CRYPTO_SATELLITE_TICKERS = [
    'BTC-USD', 'ETH-USD', 'SOL-USD', 'BNB-USD', 
    'XRP-USD', 'ADA-USD', 'DOT-USD', 'AVAX-USD'
]

MASTER_START_DATE = '2010-10-28'
TODAY_STRING = datetime.today().strftime('%Y-%m-%d')

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
EQUITY_DATA_FILE = os.path.join(CURRENT_DIR, "eigen_fund_equity_prices.csv")
CRYPTO_DATA_FILE = os.path.join(CURRENT_DIR, "eigen_fund_crypto_prices.csv")


PROJECT_ROOT = os.path.dirname(CURRENT_DIR) 
LOG_DIR = os.path.join(PROJECT_ROOT, 'logs')
os.makedirs(LOG_DIR, exist_ok=True) 

LOG_FILE = os.path.join(LOG_DIR, 'data_importer.log')

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO, # Record INFO, WARNING, and ERROR messages
    format='%(asctime)s - %(levelname)s - %(message)s'
)
# =========================
# FUNCTIONS
# =========================

def download_prices(tickers, start, end):
    """Download prices for given tickers and return a DataFrame."""
    # CHANGED: print to logging.info
    logging.info(f" Downloading {len(tickers)} tickers from {start} to {end} ...")
    data = yf.download(tickers, start=start, end=end, progress=False)
    return extract_close(data)

def extract_close(df):
    """Extract the 'Adj Close' or 'Close' prices from yfinance output."""
    if isinstance(df.columns, pd.MultiIndex):
        if 'Adj Close' in df.columns.get_level_values(0):
            # CHANGED: print to logging.info
            logging.info("✅ MultiIndex: Using Adjusted Close prices.")
            return df['Adj Close']
        elif 'Close' in df.columns.get_level_values(0):
            # CHANGED: print to logging.warning
            logging.warning("⚠️ MultiIndex: Adjusted Close not available — using Close prices.")
            return df['Close']
        else:
            # CHANGED: raise KeyError to include logging.error
            logging.error("❌ MultiIndex: Neither 'Adj Close' nor 'Close' found in data.")
            raise KeyError("Neither 'Adj Close' nor 'Close' found in data.")
    else:
        # CHANGED: print to logging.info
        logging.info("✅ Flat column structure detected.")
        if 'Adj Close' in df.columns:
            # CHANGED: print to logging.info
            logging.info("✅ Flat Index: Using Adjusted Close price.")
            return df['Adj Close']
        elif 'Close' in df.columns:
            # CHANGED: print to logging.warning
            logging.warning("⚠️ Flat Index: Adjusted Close not available — using Close price.")
            return df['Close']
        else:
            # CHANGED: raise KeyError to include logging.error
            logging.error("❌ Flat Index: Neither 'Adj Close' nor 'Close' found in flat data.")
            raise KeyError("Neither 'Adj Close' nor 'Close' found in flat data.")

def update_local_csv(new_data, filepath):

    """Append new data to an existing CSV without duplication."""
    if os.path.exists(filepath):
        # CHANGED: print to logging.info
        logging.info(f"📂 Updating existing file: {filepath}")
        existing = pd.read_csv(filepath, index_col=0, parse_dates=True)
        last_date = existing.index.max()
        new_data = new_data[new_data.index > last_date]
        if not new_data.empty:
            updated = pd.concat([existing, new_data])
            updated.to_csv(filepath)
            # CHANGED: print to logging.info
            logging.info(f"✅ Appended {len(new_data)} new rows. Total: {len(updated)}")
        else:
            # CHANGED: print to logging.info
            logging.info("🔁 No new data to append — already up to date.")
    else:
        # CHANGED: print to logging.info
        logging.info(f"🆕 File not found. Creating new file: {filepath}")
        new_data.to_csv(filepath)
        # CHANGED: print to logging.info
        logging.info(f"✅ Saved {len(new_data)} rows to new file.")
# =========================
# NEW HMM-SPECIFIC FUNCTION (Safe Addition)
# =================================================================================
def load_hmm_features_for_regime_model(filepath, lookback_days=None):
    """
    Loads the equity data, calculates the required HMM features (SPY Log Returns, VIX Level),
    and returns a DataFrame/array ready for the regime_model.
    
    Args:
        filepath (str): Path to the eigen_fund_equity_prices.csv file.
        lookback_days (int, optional): If specified, returns only the last N days 
                                       for fast weekly filtering. Defaults to None (all data).
                                       
    Returns:
        pd.DataFrame: A DataFrame indexed by Date with two columns: 'SPY_Log_Returns' and 
                      'VIX_Level', or its last N rows.
    """
    # 1. Load the data safely
    try:
        data = pd.read_csv(filepath, index_col=0, parse_dates=True)
    except FileNotFoundError:
        logging.error(f"❌ HMM Loader: Data file not found at {filepath}. Cannot load features.")
        return pd.DataFrame()
    
    logging.info("🧠 HMM Loader: Preparing SPY and VIX features...")
    
    # 2. Select the raw VIX level and SPY price (assuming SPY price is used for SPY returns)
    # The VIX level (^VIX) is used directly as one feature.
    # We use the SPY price from the downloaded data to calculate the log returns.
    required_cols = ['^VIX', 'SPY'] 
    
    if not all(col in data.columns for col in required_cols):
         logging.error("❌ HMM Loader: SPY or ^VIX columns missing in data. Check ticker list.")
         return pd.DataFrame()
         
    # 3. Feature Engineering: Calculate SPY Log Returns
    # R_t = ln(P_t / P_{t-1}). This is a column in the DataFrame.
    # Use .shift(1) to get the previous day's price.
    data['SPY_Log_Returns'] = np.log(data['SPY'] / data['SPY'].shift(1))

    # 4. Assemble the final HMM feature set
    # The HMM needs a multivariate observation vector (two columns).
    hmm_features = data[['SPY_Log_Returns', '^VIX']].copy()
    hmm_features.rename(columns={'^VIX': 'VIX_Level'}, inplace=True)
    
    # 5. Clean and Finalize
    # Drop the first row which has a NaN for the log return calculation.
    hmm_features = hmm_features.dropna()
    
    # 6. Apply lookback if requested (for fast weekly filtering)
    if lookback_days is not None and lookback_days > 0:
        logging.info(f"💡 HMM Loader: Extracting the last {lookback_days} observations for filtering.")
        return hmm_features.tail(lookback_days)
    
    logging.info(f"✅ HMM Loader: Full feature set (N={len(hmm_features)}) ready for training/filtering.")
    return hmm_features.copy()

    

def main():
    """Main data download + update routine."""
    logging.info("--- Data Importer Started ---") # NEW: Start marker
    try:
        all_equity_tickers = list(set(CORE_UNIVERSE_TICKERS + WEATHERMAN_TICKERS))
        
        # ---- EQUITY ----
        equity_data = download_prices(all_equity_tickers, MASTER_START_DATE, TODAY_STRING)
        update_local_csv(equity_data, EQUITY_DATA_FILE)
        
        # ---- CRYPTO ----
        crypto_data = download_prices(CRYPTO_SATELLITE_TICKERS, MASTER_START_DATE, TODAY_STRING)
        update_local_csv(crypto_data, CRYPTO_DATA_FILE)
        
        # CHANGED: print to logging.info
        logging.info("🎯 All downloads & updates complete!")
    except Exception as e:
        # NEW: Log any unexpected errors
        logging.error(f"FATAL ERROR in main routine: {e}", exc_info=True)
    finally:
        logging.info("--- Data Importer Finished ---") # NEW: End marker

# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    main()