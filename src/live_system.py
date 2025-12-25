import pandas as pd
import numpy as np
import os
import joblib
from datetime import datetime
from typing import Dict, Any, Optional, Tuple

# Import your existing modules
# NOTICE: We point to 'data.data_importer' now
from src.production_hmm import fetch_latest_regime_signal
from src.regime_allocator import maybe_build_portfolio_for_today, compute_regime_stats
from data.data_importer import main as run_importer
from src.optimizer import prepare_core_returns_and_regimes, compute_regime_statistics_hard

# Define paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(CURRENT_DIR, '..', 'data')
LOG_FILE = os.path.join(CURRENT_DIR, '..', 'logs', 'data_importer.log')

def run_data_update():
    """Wrapper to run the data importer and catch errors."""
    try:
        run_importer()
        return {"status": "success", "message": "Data updated successfully!"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

def get_system_status() -> Dict[str, Any]:
    """Checks the health of the data files."""
    equity_file = os.path.join(DATA_DIR, 'eigen_fund_equity_prices.csv')
    
    status = {
        "data_last_updated": "Unknown",
        "file_exists": False,
        "n_rows": 0,
        "latest_date": None
    }
    
    if os.path.exists(equity_file):
        try:
            # fast read of just the index
            df = pd.read_csv(equity_file, index_col=0, parse_dates=True)
            status["file_exists"] = True
            status["n_rows"] = len(df)
            status["latest_date"] = df.index.max().date()
            
            # Check modification time
            mod_time = os.path.getmtime(equity_file)
            status["data_last_updated"] = datetime.fromtimestamp(mod_time).strftime('%Y-%m-%d %H:%M:%S')
        except Exception:
            pass
            
    return status

def get_latest_hmm_view() -> Dict[str, Any]:
    """
    Fetches the HMM signal and creates a display-friendly dictionary.
    """
    signal = fetch_latest_regime_signal()
    
    if "error" in signal:
        return {"error": signal["error"]}
        
    # Format for dashboard
    regime = signal.get("dominant_regime", "Unknown")
    probs = signal.get("labeled_probabilities", {})
    
    # Simple color coding helper
    color = "gray"
    if "Bull" in regime: color = "green"
    elif "Bear" in regime: color = "red"
    
    return {
        "regime": regime,
        "color": color,
        "probs": probs,
        "date": signal.get("date")
    }

def generate_target_portfolio(force=False):
    """
    Runs the full optimization stack to get target weights for TODAY.
    If force=True, ignores the 'already rebalanced today' check.
    """
    try:
        # 1. Force compute stats (to ensure freshness)
        stats = compute_regime_stats()
        
        # 2. Get Allocator Output
        weights, meta = maybe_build_portfolio_for_today(regime_stats=stats, force_rebalance=force)
        
        if weights is None:
            return None, "No Rebalance Needed (Regime Unchanged)"
            
        return weights, meta
        
    except Exception as e:
        return None, str(e)

def read_logs(n_lines=20):
    """Reads the tail of the log file."""
    if not os.path.exists(LOG_FILE):
        return ["Log file not found."]
        
    with open(LOG_FILE, 'r') as f:
        lines = f.readlines()
        return lines[-n_lines:]

# --- 🚀 THE MISSING FUNCTION ---
def get_live_history():
    """Reads the flight recorder CSV for the Dashboard."""
    history_file = os.path.join(DATA_DIR, 'live_history.csv')
    if not os.path.exists(history_file):
        return pd.DataFrame() # Return empty if no history yet
    
    try:
        return pd.read_csv(history_file)
    except Exception:
        return pd.DataFrame()