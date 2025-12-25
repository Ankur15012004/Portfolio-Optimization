"""
regime_allocator.py

High-level controller that:
  1. Reads the latest HMM regime signal.
  2. Maps that to a simple regime: "Bull", "Bear", "Neutral".
  3. Uses regime-specific μ, Σ and optimizers (from optimizer.py)
     to compute core equity weights.
  4. Adds satellites (PLTR-heavy) and crypto (BTC & ETH only)
     according to regime-dependent budgets.
  5. Optionally detects regime change to decide whether to rebalance today.

This file is meant to sit on top of your existing:
  - src.production_hmm
  - src.optimizer (the file you pasted earlier)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import pandas as pd

from src.production_hmm import fetch_latest_regime_signal
from src.optimizer import (
    prepare_core_returns_and_regimes,
    compute_regime_statistics_hard,
    get_core_weights_for_regime,
    build_full_portfolio_weights,
)

# -------------------------------------------------------------------
# 1. Configuration section
# -------------------------------------------------------------------

# Where to store last regime / last rebalance info.
STATE_FILE = Path("data") / "regime_allocator_state.json"

# Satellite & crypto universes
SATELLITE_UNIVERSE = ["PLTR", "TSLA", "ANET", "SCHD"]
CRYPTO_ACTIVE = ["BTC-USD", "ETH-USD"]

# Satellite preference: overweight PLTR.
DEFAULT_SATELLITE_PREFERENCE: Dict[str, float] = {
    "PLTR": 5.0,
    "TSLA": 2.0,
    "ANET": 1.5,
    "SCHD": 1.0,
}

# Crypto preference: BTC > ETH.
DEFAULT_CRYPTO_PREFERENCE: Dict[str, float] = {
    "BTC-USD": 0.6,
    "ETH-USD": 0.4,
}

# Regime-dependent budgets.
# NOTE: core_budget is inferred as 1 - satellite_budget - crypto_budget.
REGIME_BUDGET_CONFIG: Dict[str, Dict[str, float]] = {
    "Bull": {
        "satellite_budget": 0.20,
        "crypto_budget": 0.10,
    },
    "Neutral": {
        "satellite_budget": 0.15,
        "crypto_budget": 0.10,
    },
    "Bear": {
        "satellite_budget": 0.08,
        "crypto_budget": 0.05,
    },
}

# How many calendar days must pass before we allow another rebalance,
# even if regime changes. You can set this to 0 if you want to trade
# whenever regime flips.
MIN_DAYS_BETWEEN_REBALANCES = 5

# -------------------------------------------------------------------
# 2. Small helpers
# -------------------------------------------------------------------


def _load_state(state_file: Path = STATE_FILE) -> Dict[str, Any]:
    """
    Load previous allocator state from disk:
      {
        "last_regime": "Bull",
        "last_rebalance_date": "2025-12-07"
      }

    Returns an empty dict if file does not exist or is invalid.
    """
    if not state_file.exists():
        return {}

    try:
        with state_file.open("r", encoding="utf-8") as f:
            state = json.load(f)
            if not isinstance(state, dict):
                return {}
            return state
    except Exception:
        # If state is corrupted, we just ignore and start fresh.
        return {}


def _save_state(
    regime: str,
    date_str: str,
    state_file: Path = STATE_FILE,
) -> None:
    """
    Save allocator state to disk.
    """
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "last_regime": regime,
        "last_rebalance_date": date_str,
    }
    with state_file.open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def _map_regime_label_to_simple(regime_label: str) -> str:
    """
    Map a verbose HMM regime label like:
      'Bull Regime (High Ret, Low Vol)'

    to a simple key: 'Bull', 'Bear', or 'Neutral'.

    If we can't match anything, we default to 'Neutral'.
    """
    if not isinstance(regime_label, str):
        return "Neutral"

    label_lower = regime_label.lower()

    if "bull" in label_lower:
        return "Bull"
    if "bear" in label_lower:
        return "Bear"

    # You might also have 'Stable', 'Sideways', etc. which we treat as Neutral.
    return "Neutral"


def _get_regime_budgets(simple_regime: str) -> Tuple[float, float]:
    """
    Given a simple regime name ('Bull', 'Bear', 'Neutral'),
    return (satellite_budget, crypto_budget).

    If the regime is unknown, fall back to Neutral config.
    We also enforce that:
        satellite_budget >= 0
        crypto_budget >= 0
        satellite_budget + crypto_budget <= 1

    Raise ValueError if config is invalid.
    """
    config = REGIME_BUDGET_CONFIG.get(simple_regime)

    if config is None:
        # Fallback to Neutral if something weird happens.
        config = REGIME_BUDGET_CONFIG["Neutral"]

    sat_budget = float(config.get("satellite_budget", 0.15))
    crypto_budget = float(config.get("crypto_budget", 0.10))

    if sat_budget < 0 or crypto_budget < 0:
        raise ValueError(
            f"Negative budgets not allowed: satellite={sat_budget}, crypto={crypto_budget}"
        )

    if sat_budget + crypto_budget > 1.0:
        raise ValueError(
            f"Invalid budgets: satellite={sat_budget}, crypto={crypto_budget} "
            f"=> sum={sat_budget + crypto_budget} > 1"
        )

    return sat_budget, crypto_budget


# -------------------------------------------------------------------
# 3. Core function: build portfolio for a given HMM signal
# -------------------------------------------------------------------


def compute_regime_stats() -> Dict[str, Dict[str, Any]]:
    """
    Convenience wrapper that:
      1. Prepares aligned core returns & regime labels.
      2. Computes regime-specific μ and Σ.

    This can be called at startup or inside the allocator if you don't have
    regime_stats cached anywhere.
    """
    core_returns, regime_labels = prepare_core_returns_and_regimes()
    regime_stats = compute_regime_statistics_hard(core_returns, regime_labels)
    return regime_stats


def build_portfolio_for_signal(
    signal: Dict[str, Any],
    regime_stats: Dict[str, Dict[str, Any]],
    satellite_preference: Optional[Dict[str, float]] = None,
    crypto_preference: Optional[Dict[str, float]] = None,
) -> Tuple[pd.Series, Dict[str, Any]]:
    """
    Given:
      - an HMM signal dict from fetch_latest_regime_signal()
      - precomputed regime_stats from optimizer.py

    build a full portfolio:
      core + satellites + crypto.

    Returns:
      weights : pd.Series
          Final weights over all assets, summing to 1.
      meta : dict
          Metadata with regime info, budgets, and raw signal details.
    """
    if signal is None or not isinstance(signal, dict):
        raise ValueError("HMM signal is None or not a dict.")

    # Extract dominant regime label
    dominant_regime = signal.get("dominant_regime")
    if dominant_regime is None:
        raise ValueError("HMM signal missing 'dominant_regime' key.")

    date = signal.get("date")
    labeled_probabilities = signal.get("labeled_probabilities", {})

    simple_regime = _map_regime_label_to_simple(dominant_regime)
    sat_budget, crypto_budget = _get_regime_budgets(simple_regime)

    # Get core weights using your regime-specific optimizers.
    core_weights = get_core_weights_for_regime(simple_regime, regime_stats)

    # Use default preferences if not overridden.
    if satellite_preference is None:
        satellite_preference = DEFAULT_SATELLITE_PREFERENCE

    if crypto_preference is None:
        crypto_preference = DEFAULT_CRYPTO_PREFERENCE

    # Build final weights (core + satellites + crypto).
    full_weights = build_full_portfolio_weights(
        core_weights=core_weights,
        satellite_universe=SATELLITE_UNIVERSE,
        crypto_universe=CRYPTO_ACTIVE,
        satellite_budget=sat_budget,
        crypto_budget=crypto_budget,
        satellite_preference=satellite_preference,
        crypto_preference=crypto_preference,
    )

    # Sanity: ensure the vector is non-empty and sums to 1 (within tolerance).
    if full_weights.empty:
        raise ValueError("Final weights are empty. Something went wrong in construction.")

    total_weight = float(full_weights.sum())
    if not (0.999 <= total_weight <= 1.001):
        raise ValueError(f"Final weights do not sum to ~1. Got sum={total_weight}")

    meta = {
        "simple_regime": simple_regime,
        "dominant_regime_label": dominant_regime,
        "date": str(date),
        "labeled_probabilities": labeled_probabilities,
        "satellite_budget": sat_budget,
        "crypto_budget": crypto_budget,
        "core_budget": 1.0 - sat_budget - crypto_budget,
    }

    return full_weights.sort_values(ascending=False), meta


# -------------------------------------------------------------------
# 4. Optional: regime-change-aware allocator
# -------------------------------------------------------------------


def should_rebalance_today(
    simple_regime_today: str,
    date_str: str,
    min_days_between_rebalances: int = MIN_DAYS_BETWEEN_REBALANCES,
    state_file: Path = STATE_FILE,
) -> bool:
    """
    Decide whether to rebalance today, based on:
      - whether the regime changed since last rebalance, and
      - how many days have elapsed since last rebalance.

    Arguments:
      simple_regime_today : 'Bull', 'Bear', 'Neutral'
      date_str            : string version of today's date (e.g. '2025-12-08')
      min_days_between_rebalances : minimum gap (in days) between rebalances
      state_file          : json state file path

    Returns:
      True if we should rebalance, False otherwise.

    NOTE:
      This function assumes date_str is in 'YYYY-MM-DD' format and uses
      simple calendar-day differences. For real trading, you'd want
      business-day logic, but this is fine for research / backtest.
    """
    state = _load_state(state_file)

    last_regime = state.get("last_regime")
    last_rebalance_date = state.get("last_rebalance_date")

    # If we have no history, we must rebalance to initialize the portfolio.
    if not last_regime or not last_rebalance_date:
        return True

    # If the regime is unchanged, we only rebalance if min_days_between_rebalances
    # has passed (i.e., scheduled periodic rebalance).
    from datetime import datetime

    try:
        last_dt = datetime.strptime(last_rebalance_date, "%Y-%m-%d")
        today_dt = datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        # If dates in state are corrupted, force rebalance and overwrite.
        return True

    delta_days = (today_dt - last_dt).days

    # If regime changed, we can choose to rebalance immediately (subject
    # to your preference). Here, we rebalance if EITHER:
    #   - regime changed, OR
    #   - min_days_between_rebalances has passed anyway.
    #
    # You can tighten this rule if you want.
    if simple_regime_today != last_regime:
        return True

    if delta_days >= min_days_between_rebalances:
        return True

    return False


def maybe_build_portfolio_for_today(
    regime_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    force_rebalance: bool = False,  # <--- NEW PARAMETER
) -> Optional[Tuple[pd.Series, Dict[str, Any]]]:
    """
    High-level entry point to build weights for today.
    If force_rebalance is True, it ignores the 'should_rebalance' check.
    """
    signal = fetch_latest_regime_signal()
    if signal is None:
        raise RuntimeError("fetch_latest_regime_signal() returned None.")

    dominant_regime = signal.get("dominant_regime")
    if dominant_regime is None:
        raise RuntimeError("HMM signal missing 'dominant_regime' key.")

    simple_regime = _map_regime_label_to_simple(dominant_regime)

    date_raw = signal.get("date")
    date_str = str(date_raw)[:10] if date_raw else "1970-01-01"

    # --- LOGIC CHANGE HERE ---
    # Only check 'should_rebalance' if we are NOT forcing it.
    if not force_rebalance:
        if not should_rebalance_today(simple_regime, date_str):
            return None
    # -------------------------

    if regime_stats is None:
        regime_stats = compute_regime_stats()

    weights, meta = build_portfolio_for_signal(signal, regime_stats)

    # Save state (unless we are just testing/forcing, but usually safe to save)
    _save_state(simple_regime, date_str)

    return weights, meta


# -------------------------------------------------------------------
# 5. Simple manual test / demo
# -------------------------------------------------------------------

if __name__ == "__main__":
    print("\n--- 🔍 Building portfolio for TODAY's HMM signal (forced) ---")

    try:
        # Compute stats once here.
        regime_stats = compute_regime_stats()

        signal = fetch_latest_regime_signal()
        if signal is None:
            raise RuntimeError("fetch_latest_regime_signal() returned None.")

        weights, meta = build_portfolio_for_signal(signal, regime_stats)

        print(f"\nDate          : {meta['date']}")
        print(f"Simple regime : {meta['simple_regime']}")
        print(f"Label         : {meta['dominant_regime_label']}")
        print(f"Probabilities : {meta['labeled_probabilities']}")
        print(f"\nCore budget   : {meta['core_budget']:.2%}")
        print(f"Satellite     : {meta['satellite_budget']:.2%}")
        print(f"Crypto        : {meta['crypto_budget']:.2%}")

        print("\nFinal portfolio weights (sorted):")
        print(weights.to_string(float_format=lambda x: f"{x:0.4f}"))
        print(f"\nSum of weights: {float(weights.sum()):.6f}")

    except Exception as e:
        print("❌ Error while building portfolio for today's signal:", e)
