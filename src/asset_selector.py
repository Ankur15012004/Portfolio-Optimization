import pandas as pd 
import numpy as np 
import os 
import logging 

# --- CONFIGURATION & PATH SETUP ---

# This script assumes it's in the 'src' folder and the data is in the 'data' folder
# We navigate up one level from 'src' to the project root, then down into 'data'.
# __file__ is typically '.../Bayesian-Portfolio/src/asset_selector.py'

CURRENT_SCRIPT_DIR=os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT=os.path.dirname(CURRENT_SCRIPT_DIR)
DATA_DIR=os.path.join(PROJECT_ROOT,'data')

# Define the paths to your downloaded data files
EQUITY_DATA_FILE = os.path.join(DATA_DIR, "eigen_fund_equity_prices.csv")
# Note: Crypto data is excluded from the selection process but loaded for reference.
CRYPTO_DATA_FILE = os.path.join(DATA_DIR, "eigen_fund_crypto_prices.csv")

RISK_FREE_RATE=0.035/252

# Define your initial high-conviction manual picks (The Growth Core)
MANUAL_CORE_PICKS = ['NVDA', 'AAPL', 'PLTR', 'MSFT','TSLA','JPM','GOOGL','AMZN']

# ==================================
# LOGGING SETUP (For Auditing)
# ==================================

LOG_DIR=os.path.join(PROJECT_ROOT,'logs')
os.makedirs(LOG_DIR,exist_ok=True)
LOG_FILE=os.path.join(LOG_DIR,'asset_selector.log')

logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# ==================================
# CORE FUNCTIONS
# ==================================

def load_data(filepath):
    """Loads CSV data, ensuring dates are parsed and returns a DataFrame"""
    try:
        df=pd.read_csv(filepath,index_col=0,parse_dates=True)
        if '^VIX' in df.columns:
            # Drop the VIX index if it exists, as it's not traded like stocks
            df=df.drop(columns=["^VIX"])
        logging.info(f"Loaded data from {os.path.basename(filepath)}. Shape: {df.shape}")
        return df
        
    except FileNotFoundError:
        logging.error(f" Data file not found at : {filepath}")
        return None
    
def calculate_returns(df):
    """ Calculates daily log returns from price data """

    # Use log returns for most quant applications due to their additive nature 
    returns=np.log(df/df.shift(1))
    logging.info(f"Calculated log returns. Total {len(returns)} trading days.")

    return returns

def calculate_metrics(returns_df,market_ticker='SPY'):
    """Calculates Sharpe ratio, Annualized Volatility , Beta, and MDD."""

    metrics=pd.DataFrame(index=returns_df.columns)
    trading_days=252
    metrics['Sharpe Ratio'] = (returns_df.mean() - RISK_FREE_RATE) / returns_df.std() * np.sqrt(trading_days)

    metrics['Annualized Volatility'] = returns_df.std() * np.sqrt(trading_days)

    # 3. Market Beta (Systematic Risk)
    market_returns = returns_df[market_ticker]

    for ticker in returns_df.columns:
        covariance=returns_df[ticker].cov(market_returns)
        #Calculate the variance of the market

        market_variance=market_returns.var()

        # Beta = Covariance / Market Variance
        metrics.loc[ticker, 'Beta'] = covariance / market_variance

    # 4. Maximum Drawdown (MDD)
    for ticker in returns_df.columns:
        # Calculate cumulative returns
        cum_returns = (returns_df[ticker]).cumsum().apply(np.exp)
        # Calculate maximum historical peak
        historical_peak = cum_returns.expanding(min_periods=1).max()
        # Calculate the drawdown
        drawdown = (cum_returns - historical_peak) / historical_peak
        # MDD is the worst drawdown
        metrics.loc[ticker, 'MDD (%)'] = drawdown.min() * 100


    logging.info("Calculated Sharpe, Volatility, Beta, and MDD for all assets.")
    return metrics

def calculate_diversification(returns_df,core_tickers):
    """Calculates the correlation of each asset to the average of the core assets."""

    ## Isolate the returns of the annual core picks 
    core_returns=returns_df[core_tickers]
    other_returns = returns_df.drop(columns=core_tickers)

    # Create an empty DataFrame to store results
    correlation_metrics = pd.DataFrame(index=other_returns.columns)

    for asset in other_returns.columns:
        # Calculate the correlation matrix between the asset and ALL core assets
        corr_to_core = returns_df[[asset] + core_tickers].corr().loc[asset, core_tickers]
        # Calculate the average of these correlations (measures how related the asset is to the core)
        correlation_metrics.loc[asset, 'Avg Corr to Core'] = corr_to_core.mean()
        
    logging.info("Calculated average correlation to the Manual Core picks.")
    return correlation_metrics


# ==================================
# MAIN EXECUTION
# ==================================

def run_asset_selection():
    """Main routine to load data, calculate metrics, and prepare the selection table."""
    logging.info("--- Asset Selector Started ---")

    # 1. Load Data
    price_data = load_data(EQUITY_DATA_FILE)
    if price_data is None:
        return
    
    # 2. Calculate Returns
    returns_df = calculate_returns(price_data)

    # 3. Calculate Core Metrics (Sharpe, Vol, Beta, MDD)
    metrics_df = calculate_metrics(returns_df)

    # 4. Calculate Diversification Metrics
    try:
        # We only need correlation metrics for non-core assets
        diversification_df = calculate_diversification(returns_df, MANUAL_CORE_PICKS)
    except KeyError as e:
        logging.error(f"❌ Error in diversification calculation: Core tickers {e} not found in data.")
        return
    
    # 5. Combine and Prepare Final Table
    # Split the results into Core Picks and Candidates
    core_metrics = metrics_df.loc[MANUAL_CORE_PICKS]
    candidate_metrics = metrics_df.drop(MANUAL_CORE_PICKS)
    
    # Join Candidate Metrics with their Correlation Scores
    final_candidates = candidate_metrics.join(diversification_df)
    
    # Sort the Candidates for easy selection (e.g., best Sharpe, then lowest Avg Corr)
    final_candidates = final_candidates.sort_values(
        by=['Sharpe Ratio', 'Avg Corr to Core'], 
        ascending=[False, True]
    )

    logging.info(f"Prepared final selection tables. {len(core_metrics)} core assets and {len(final_candidates)} candidates.")

    print("\n" + "="*80)
    print(f"🥇 MANUAL CORE PICKS (High Conviction Growth: {len(core_metrics)} assets)")
    print("="*80)
    print(core_metrics.to_markdown(floatfmt=".2f"))
    print("\n\n" + "="*80)
    print(f"📋 CANDIDATE ASSETS FOR DIVERSIFICATION ({len(final_candidates)} assets)")
    print("Sorted by Sharpe Ratio (Descending) and Avg Correlation to Core (Ascending)")
    print("="*80)
    print(final_candidates.to_markdown(floatfmt=".2f"))
    print("\n" + "="*80)
    print("\n🎯 NEXT STEP: Use the Candidate table to select ~16 assets:")
    print("   - Prioritize high Sharpe (top of list) and low Avg Corr (true diversifiers).")
    print("   - Ensure balance of Low Beta (<0.8, Defense) and Mid/High Beta (>1.0, Opportunistic).")
    
    logging.info("--- Asset Selector Finished ---")


if __name__ == "__main__":
    run_asset_selection()



    






