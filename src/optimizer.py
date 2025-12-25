import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from src.production_hmm import get_historical_regimes_dataframe
from src.selected_stock import CORE_UNIVERSE
import os 
from numpy.linalg import LinAlgError



DATA_FILE_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "eigen_fund_equity_prices.csv"
)


def prepare_core_returns_and_regimes() -> Tuple[pd.DataFrame, pd.Series]:
    """
    Loads equity prices and HMM regime history, then:
      - computes daily returns for CORE_UNIVERSE
      - aligns them by date with the regime labels

    Returns:
        core_returns : pd.DataFrame
            - index: dates
            - columns: CORE_UNIVERSE tickers
        regime_labels : pd.Series
            - index: same dates as core_returns
            - values: strings like 'Bull Regime (High Ret, Low Vol)', etc.
    """
    # 1. Load regime history (HMM output)
    history_df = get_historical_regimes_dataframe()
    if history_df.empty:
        raise ValueError("Historical regime dataframe is empty.")

    regime_labels = history_df["Regime_Label"]

    # 2. Load price data (Adj Close for all assets)
    prices_df = pd.read_csv(
        DATA_FILE_PATH,
        index_col="Date",
        parse_dates=["Date"]
    )

    # 3. Restrict to CORE_UNIVERSE
    # (You can decide what to do if some core assets are missing)
    missing = [t for t in CORE_UNIVERSE if t not in prices_df.columns]
    if missing:
        print(f"⚠️ Warning: Missing core tickers in price data: {missing}")
    core_tickers = [t for t in CORE_UNIVERSE if t in prices_df.columns]
    core_prices = prices_df[core_tickers]

    # 4. Compute daily log returns
    core_returns = np.log(core_prices / core_prices.shift(1)).dropna(how="any")

    # 5. Align with regime labels by date (inner join)
    aligned = core_returns.join(regime_labels, how="inner")

    if aligned.empty:
        raise ValueError("No overlapping dates between returns and regime labels.")

    # Split back into X (returns) and y (regimes)
    core_returns_aligned = aligned[core_tickers]
    regime_labels_aligned = aligned["Regime_Label"]

    return core_returns_aligned, regime_labels_aligned



def compute_regime_statistics_hard(
    core_returns: pd.DataFrame,
    regime_labels: pd.Series,
    min_samples: int = 60,
    jitter: float = 1e-6,
) -> Dict[str, Dict[str, Any]]:
    """
    Compute regime-specific mean vectors and covariance matrices using
    HARD assignment of days to regimes (based on Viterbi-decoded labels).

    Args:
        core_returns : pd.DataFrame
            Daily returns for the CORE_UNIVERSE.
            - index: dates
            - columns: tickers (core assets only)
        regime_labels : pd.Series
            Regime label for each date.
            - index: dates (should align with core_returns.index)
            - values: strings like 'Bull Regime (High Ret, Low Vol)', etc.
        min_samples : int, optional
            Minimum number of observations required to compute stats
            for a given regime. Defaults to 60.
        jitter : float, optional
            Small diagonal value added to covariance for numerical
            stability (Σ + jitter * I). Defaults to 1e-6.

    Returns:
        Dict[str, Dict[str, Any]]:
            A nested dictionary of the form:
            {
                "Bull Regime (High Ret, Low Vol)": {
                    "mu":  np.ndarray of shape (N,),      # mean returns
                    "cov": np.ndarray of shape (N, N),    # covariance matrix
                    "n_obs": int                          # sample size in this regime
                },
                "Bear Regime (Low Ret, High Vol)": {...},
                "Neutral Regime (Stable)": {...},
            }

    Notes:
        - This function assumes *no missing values* in the aligned data.
          If there are NaNs, they will be automatically dropped per regime.
        - The jitter term ensures the covariance matrix is positive definite
          enough to invert for MVO, even in small-sample regimes.
    """
    # 1. Sanity check: align indices between returns and labels
    # We take an inner join on dates to ensure perfect alignment.
    regime_labels = regime_labels.rename("Regime_Label")
    aligned_df = core_returns.join(regime_labels, how="inner")

    if aligned_df.empty:
        raise ValueError("Aligned returns and regime labels are empty. Check indices.")

    # Split back into X (returns) and y (regimes)
    X = aligned_df.drop(columns=["Regime_Label"])
    y = aligned_df["Regime_Label"]

    # 2. Prepare output container
    regime_stats: Dict[str, Dict[str, Any]] = {}

    # 3. Loop over each unique regime label
    for regime_name in sorted(y.unique()):
        # Select rows belonging to this regime
        mask = (y == regime_name)
        regime_returns = X.loc[mask]

        n_obs = len(regime_returns)
        if n_obs < min_samples:
            # Not enough data points to trust covariance.
            # We skip or you could optionally still compute it.
            print(
                f"⚠️ Skipping regime '{regime_name}' "
                f"due to insufficient samples (n={n_obs} < {min_samples})."
            )
            continue

        # 4. Compute mean vector (μ) and covariance matrix (Σ)
        # Drop any rows with NaNs just in case.
        regime_returns = regime_returns.dropna(how="any")

        mu = regime_returns.mean(axis=0).to_numpy()          # shape (N,)
        cov = regime_returns.cov().to_numpy()                # shape (N, N)

        # 5. Add small jitter on the diagonal for numerical stability
        n_assets = cov.shape[0]
        cov = cov + jitter * np.eye(n_assets)

        # 6. Store results
        regime_stats[regime_name] = {
            "mu": mu,
            "cov": cov,
            "n_obs": n_obs,
            "asset_names": list(regime_returns.columns),
        }

        print(
            f"✅ Computed stats for regime '{regime_name}': "
            f"n_obs={n_obs}, n_assets={n_assets}"
        )

    if not regime_stats:
        raise ValueError("No regime statistics were computed. All regimes were skipped.")

    return regime_stats

def _safe_inverse(cov: np.ndarray) -> np.ndarray:
    """
    Safely compute the inverse (or pseudo-inverse) of a covariance matrix.

    Args:
        cov : np.ndarray of shape (N, N)
            Covariance matrix.

    Returns:
        np.ndarray of shape (N, N): inverse or pseudo-inverse of cov.
    """
    try:
        inv_cov = np.linalg.inv(cov)
    except LinAlgError:
        # If cov is singular or near-singular, fall back to pseudo-inverse
        inv_cov = np.linalg.pinv(cov)
    return inv_cov

def _shrink_cov(
    cov: np.ndarray,
    alpha: float = 0.2
) -> np.ndarray:
    """
    Apply simple shrinkage to the covariance matrix:
        Σ_shrunk = (1 - α) * Σ + α * σ² * I

    where σ² is the average variance (trace(Σ) / N).

    This:
      - stabilizes inversion,
      - reduces extreme correlations,
      - leads to smoother, less spiky weights.

    Args:
        cov : np.ndarray of shape (N, N)
            Raw covariance matrix.
        alpha : float
            Shrinkage intensity in [0, 1]. Higher = more shrinkage.

    Returns:
        np.ndarray of shape (N, N): shrunk covariance matrix.
    """
    n = cov.shape[0]
    avg_var = float(np.trace(cov)) / n
    identity = np.eye(n)
    return (1.0 - alpha) * cov + alpha * avg_var * identity



def _project_long_only(
    w_raw: np.ndarray,
    max_weight: float = 0.15,
    eps: float = 1e-12
) -> np.ndarray:
    """
    Project a raw weight vector onto the feasible set:
      - w_i >= 0
      - w_i <= max_weight
      - sum_i w_i = 1

    This is a simple, heuristic projection suitable for research/backtesting.
    It is NOT a full QP solver, but works well for small portfolios.

    Args:
        w_raw : np.ndarray of shape (N,)
            Unconstrained weights (can be negative, unnormalized).
        max_weight : float
            Maximum weight allowed for any single asset.
        eps : float
            Small number to avoid division by zero.

    Returns:
        np.ndarray of shape (N,): feasible long-only weights that sum to 1.
    """
    w = np.array(w_raw, dtype=float)

    # 1. Remove NaNs / infs by replacing them with 0
    w[~np.isfinite(w)] = 0.0

    # 2. Clip negatives to 0 (no shorting)
    w = np.maximum(w, 0.0)

    # 3. If everything became zero, fall back to equal weights
    total = w.sum()
    n = len(w)
    if total < eps:
        return np.full(n, 1.0 / n)

    # 4. Normalize to sum to 1
    w /= total

    # 5. Enforce max_weight cap
    #    If no weight exceeds max_weight, we're done.
    if (w <= max_weight + eps).all():
        return w

    # Otherwise iteratively cap and renormalize remaining free weights.
    capped = np.minimum(w, max_weight)
    while True:
        over_cap = capped > max_weight + eps
        if not over_cap.any():
            break

        # Fix any slight numerical overshoot
        capped = np.minimum(capped, max_weight)

        # Renormalize only among those that are still below cap
        free_mask = capped < max_weight - eps
        fixed_mask = ~free_mask

        free_sum = capped[free_mask].sum()
        fixed_sum = capped[fixed_mask].sum()

        if free_sum < eps:
            # Almost everything at cap; just renormalize all and stop
            capped /= capped.sum()
            return capped

        # Scale up free weights so that total sum is 1 again
        scale = (1.0 - fixed_sum) / free_sum
        capped[free_mask] *= max(scale, 0.0)

    # Final normalization for safety
    capped_sum = capped.sum()
    if capped_sum < eps:
        return np.full(len(capped), 1.0 / len(capped))
    return capped / capped_sum

def optimize_bull(
    mu: np.ndarray,
    cov: np.ndarray,
    asset_names: list[str],
    max_weight: float = 0.15,
    shrink_alpha: float = 0.2,
    signal_weight: float = 0.7,
) -> pd.Series:
    """
    Bull regime optimizer:
    - More return-seeking.
    - Uses Σ_shrunk^{-1} μ as the main direction.
    - Blends with an equal-weight direction to avoid over-concentration.
    """
    # 1. Shrink covariance for stability & smoother weights
    cov_used = _shrink_cov(cov, alpha=shrink_alpha)

    # 2. Compute inverse of shrunk covariance
    inv_cov = _safe_inverse(cov_used)

    n = len(mu)
    ones = np.ones(n)

    # 3. Return-seeking direction (Sharpe-like)
    signal_dir = inv_cov @ mu

    # 4. Equal-weight direction
    ew_dir = ones

    # 5. Blend them
    #    signal_weight ~ how aggressive we are on μ vs diversification.
    signal_weight = float(signal_weight)
    ew_weight = 1.0 - signal_weight
    w_raw = signal_weight * signal_dir + ew_weight * ew_dir

    # 6. Project to feasible region (long-only, capped, sum=1)
    w = _project_long_only(w_raw, max_weight=max_weight)
    return pd.Series(w, index=asset_names, name="Bull_Weights")


def optimize_bear(
    mu: np.ndarray,
    cov: np.ndarray,
    asset_names: list[str],
    max_weight: float = 0.09,
    shrink_alpha: float = 0.25,
    risk_focus: float = 0.8,
) -> pd.Series:
    """
    Bear regime optimizer:
    - Focuses on risk reduction.
    - Base direction: min-variance (Σ_shrunk^{-1} 1).
    - Blends with equal-weights to avoid extreme concentration
      in just a few defensive names.
    """
    cov_used = _shrink_cov(cov, alpha=shrink_alpha)
    inv_cov = _safe_inverse(cov_used)

    n = len(mu)
    ones = np.ones(n)

    # 1. Min-variance direction (risk-focused)
    minvar_dir = inv_cov @ ones

    # 2. Equal-weight direction
    ew_dir = ones

    # 3. Blend
    risk_focus = float(risk_focus)   # weight on min-variance vs EW
    ew_weight = 1.0 - risk_focus
    w_raw = risk_focus * minvar_dir + ew_weight * ew_dir

    # 4. Project to feasible region
    w = _project_long_only(w_raw, max_weight=max_weight)
    return pd.Series(w, index=asset_names, name="Bear_Weights")


def optimize_neutral(
    mu: np.ndarray,
    cov: np.ndarray,
    asset_names: list[str],
    bull_mix: float = 0.5,
    bear_mix: float = 0.3,
    ew_mix: float = 0.2,
) -> pd.Series:
    """
    Neutral regime optimizer (portfolio-level blend):

    Instead of building a new direction from scratch, we:
      1. Compute Bull-regime core weights.
      2. Compute Bear-regime core weights.
      3. Build an equal-weight portfolio.
      4. Take a convex combination:
            w_neutral = α * w_bull + β * w_bear + γ * w_equal

    This guarantees:
      - all assets that appear in Bull or EW get non-zero weight,
      - Neutral is genuinely 'between' Bull and Bear instead of
        being overly defensive due to min-variance dominance.
    """
    # 1. Get bull-style portfolio (slightly more growthy by design)
    w_bull = optimize_bull(
        mu=mu,
        cov=cov,
        asset_names=asset_names,
        max_weight=0.15,
        shrink_alpha=0.2,
        signal_weight=0.8,   # more weight on μ in bull
    )

    # 2. Get bear-style portfolio (defensive)
    w_bear = optimize_bear(
        mu=mu,
        cov=cov,
        asset_names=asset_names,
        max_weight=0.09,
        shrink_alpha=0.25,
        risk_focus=0.8,
    )

    # 3. Equal-weight portfolio
    n = len(asset_names)
    w_ew = pd.Series(
        np.full(n, 1.0 / n),
        index=asset_names,
        name="Equal_Weight"
    )

    # 4. Normalize mix weights
    total = bull_mix + bear_mix + ew_mix
    if total <= 0:
        a_bull, a_bear, a_ew = 0.5, 0.3, 0.2
    else:
        a_bull = bull_mix / total
        a_bear = bear_mix / total
        a_ew = ew_mix / total

    # 5. Convex combination of finished portfolios
    w_neutral = a_bull * w_bull + a_bear * w_bear + a_ew * w_ew

    # 6. Just in case of small numerical drift, renormalize to sum to 1
    w_neutral = w_neutral / float(w_neutral.sum())

    return w_neutral.rename("Neutral_Weights")





def get_core_weights_for_regime(
    regime_name: str,
    regime_stats: Dict[str, Dict[str, Any]],
) -> pd.Series:
    """
    Given a regime name ('Bull', 'Bear', 'Neutral' style label substring)
    and precomputed regime_stats, return a weight vector over the core assets.

    Args:
        regime_name : str
            A simple regime key, e.g. 'Bull', 'Bear', 'Neutral'.
            This will be matched against the keys in regime_stats
            using substring matching (so it works with
            'Bull Regime (High Ret, Low Vol)' etc.).
        regime_stats : dict
            Output of compute_regime_statistics_hard().

    Returns:
        pd.Series of weights indexed by asset name.
    """
    # 1. Find the full regime key used in regime_stats
    matching_keys = [
        k for k in regime_stats.keys()
        if regime_name.lower() in k.lower()
    ]
    if not matching_keys:
        raise KeyError(f"No regime in regime_stats matches '{regime_name}'.")
    if len(matching_keys) > 1:
        print(f"⚠️ Multiple matches for '{regime_name}', using '{matching_keys[0]}'.")

    full_key = matching_keys[0]
    stats = regime_stats[full_key]

    mu = stats["mu"]
    cov = stats["cov"]
    asset_names = stats["asset_names"]

    # 2. Route to the appropriate optimizer
    if "bull" in regime_name.lower():
        return optimize_bull(mu, cov, asset_names)
    elif "bear" in regime_name.lower():
        return optimize_bear(mu, cov, asset_names)
    else:
        # default to Neutral if not bull/bear
        return optimize_neutral(mu, cov, asset_names)
    

from typing import List, Optional

def build_full_portfolio_weights(
    core_weights: pd.Series,
    satellite_universe: List[str],
    crypto_universe: List[str],
    satellite_budget: float = 0.15,
    crypto_budget: float = 0.10,
    satellite_preference: Optional[dict] = None,
    crypto_preference: Optional[dict] = None,
) -> pd.Series:
    """
    Combine:
      - core equity weights (from HMM/MVO),
      - satellite equity weights (manual structure),
      - crypto weights (manual structure, e.g. BTC/ETH),

    into one final portfolio that sums to 1.0.

    Args:
        core_weights : pd.Series
            Weights for CORE_UNIVERSE. Must sum to ~1 before scaling.
        satellite_universe : list[str]
            List of satellite tickers, e.g. ['PLTR', 'TSLA', 'ANET', 'SCHD'].
        crypto_universe : list[str]
            List of crypto tickers to actually use, e.g. ['BTC-USD', 'ETH-USD'].
        satellite_budget : float
            Fraction of total portfolio allocated to satellites.
        crypto_budget : float
            Fraction of total portfolio allocated to crypto.
        satellite_preference : dict, optional
            Mapping {ticker: raw_weight} for satellites. If None, uses equal weights.
        crypto_preference : dict, optional
            Mapping {ticker: raw_weight} for crypto. If None, uses equal weights.

    Returns:
        pd.Series:
            Final weights over full universe (core + satellites + crypto),
            summing to 1.0.
    """
    # 0. Basic sanity
    total_budget = 1.0
    core_budget = total_budget - satellite_budget - crypto_budget
    if core_budget < 0:
        raise ValueError(
            f"Invalid budgets: satellite_budget={satellite_budget}, "
            f"crypto_budget={crypto_budget} => core_budget={core_budget} < 0"
        )

    # 1. Scale core weights
    core_scaled = core_budget * (core_weights / float(core_weights.sum()))

    # 2. Satellite weights
    satellite_universe = list(satellite_universe)  # copy
    sat_weights_raw = []

    if satellite_universe:
        if satellite_preference is None:
            # Equal preference if nothing specified
            sat_pref = {tic: 1.0 for tic in satellite_universe}
        else:
            # Use only tickers that are in the universe and have positive pref
            sat_pref = {
                tic: w for tic, w in satellite_preference.items()
                if tic in satellite_universe and w > 0
            }
            # If everything got filtered out, fall back to equal weights
            if not sat_pref:
                sat_pref = {tic: 1.0 for tic in satellite_universe}

        # Normalize raw prefs to sum to 1
        total_pref = sum(sat_pref.values())
        sat_weights = {
            tic: (satellite_budget * w / total_pref)
            for tic, w in sat_pref.items()
        }

        # Ensure satellites in universe but not in pref get 0
        for tic in satellite_universe:
            if tic not in sat_weights:
                sat_weights[tic] = 0.0

        sat_series = pd.Series(sat_weights, name="Satellite_Weights")
    else:
        sat_series = pd.Series(dtype=float)

    # 3. Crypto weights
    crypto_universe = list(crypto_universe)
    if crypto_universe:
        if crypto_preference is None:
            crypto_pref = {tic: 1.0 for tic in crypto_universe}
        else:
            crypto_pref = {
                tic: w for tic, w in crypto_preference.items()
                if tic in crypto_universe and w > 0
            }
            if not crypto_pref:
                crypto_pref = {tic: 1.0 for tic in crypto_universe}

        total_cpref = sum(crypto_pref.values())
        crypto_weights = {
            tic: (crypto_budget * w / total_cpref)
            for tic, w in crypto_pref.items()
        }

        crypto_series = pd.Series(crypto_weights, name="Crypto_Weights")
    else:
        crypto_series = pd.Series(dtype=float)

    # 4. Build final weights over full universe
    full_index = list(core_scaled.index)

    for tic in sat_series.index:
        if tic not in full_index:
            full_index.append(tic)

    for tic in crypto_series.index:
        if tic not in full_index:
            full_index.append(tic)

    final = pd.Series(0.0, index=full_index)

    # Fill in blocks
    final[core_scaled.index] = core_scaled.values
    for tic, w in sat_series.items():
        final[tic] = final.get(tic, 0.0) + w
    for tic, w in crypto_series.items():
        final[tic] = final.get(tic, 0.0) + w

    # 5. Final renormalization for safety
    final /= float(final.sum())

    return final.rename("Full_Portfolio_Weights")



if __name__ == "__main__":
    print("\n--- 🔍 TESTING DATA PREP + REGIME STATS ---")

    # Step 1: prepare aligned returns + regimes
    try:
        core_returns, regime_labels = prepare_core_returns_and_regimes()
        print("✅ core_returns shape:", core_returns.shape)
        print("✅ regime_labels length:", len(regime_labels))
    except Exception as e:
        print("❌ Error in prepare_core_returns_and_regimes():", e)
        raise

    # Step 2: compute regime-wise μ and Σ
    try:
        regime_stats = compute_regime_statistics_hard(core_returns, regime_labels)
        print("\n--- Regime Stats Computed Successfully ---")
        for regime_name, stats in regime_stats.items():
            print(f"\nRegime: {regime_name}")
            print("μ shape:", stats["mu"].shape)
            print("Σ shape:", stats["cov"].shape)
            print("n_obs:", stats["n_obs"])
    except Exception as e:
        print("❌ Error in compute_regime_statistics_hard():", e)
        raise

    print("\n--- 🧪 TESTING PER-REGIME OPTIMIZERS ---")

    for simple_name in ["Bull", "Bear", "Neutral"]:
        try:
            w = get_core_weights_for_regime(simple_name, regime_stats)

            print(f"\n==================== {simple_name.upper()} REGIME ====================")
            print(f"Sum of weights: {float(w.sum()):.6f}")
            print(f"Min weight:     {float(w.min()):.6f}")
            print(f"Max weight:     {float(w.max()):.6f}")

            # Sort by weight descending for readability
            w_sorted = w.sort_values(ascending=False)

            print("\nWeights by asset (sorted):")
            # Pretty print as a column
            print(w_sorted.to_string(float_format=lambda x: f"{x:0.4f}"))

        except Exception as e:
            print(f"❌ Error getting weights for regime '{simple_name}':", e)

        # Example: build full portfolio for Neutral regime
    print("\n--- 🛰 Building FULL portfolio (core + satellites + crypto) for NEUTRAL ---")

    try:
        neutral_core = get_core_weights_for_regime("Neutral", regime_stats)

        SATELLITE_UNIVERSE = ['PLTR', 'TSLA', 'ANET', 'SCHD']
        CRYPTO_ACTIVE = ['BTC-USD', 'ETH-USD']

        sat_pref = {
            "PLTR": 5.0,
            "TSLA": 2.0,
            "ANET": 1.5,
            "SCHD": 1.0,
        }

        crypto_pref = {
            "BTC-USD": 0.6,
            "ETH-USD": 0.4,
        }

        full_weights = build_full_portfolio_weights(
            core_weights=neutral_core,
            satellite_universe=SATELLITE_UNIVERSE,
            crypto_universe=CRYPTO_ACTIVE,
            satellite_budget=0.15,
            crypto_budget=0.10,
            satellite_preference=sat_pref,
            crypto_preference=crypto_pref,
        )

        print("Full portfolio sum:", float(full_weights.sum()))
        print("Number of assets:", len(full_weights))
        print("\nFull portfolio weights (sorted):")
        print(full_weights.sort_values(ascending=False).to_string(float_format=lambda x: f"{x:0.4f}"))

    except Exception as e:
        print("❌ Error building full portfolio:", e)

    
        print("\n--- 🚀 Building FULL portfolio (core + satellites + crypto) for BULL ---")

    try:
        bull_core = get_core_weights_for_regime("Bull", regime_stats)

        SATELLITE_UNIVERSE = ['PLTR', 'TSLA', 'ANET', 'SCHD']
        CRYPTO_ACTIVE = ['BTC-USD', 'ETH-USD']

        sat_pref = {
            "PLTR": 5.0,
            "TSLA": 2.0,
            "ANET": 1.5,
            "SCHD": 1.0,
        }

        crypto_pref = {
            "BTC-USD": 0.6,
            "ETH-USD": 0.4,
        }

        bull_full = build_full_portfolio_weights(
            core_weights=bull_core,
            satellite_universe=SATELLITE_UNIVERSE,
            crypto_universe=CRYPTO_ACTIVE,
            satellite_budget=0.15,   # same as Neutral for now
            crypto_budget=0.10,      # same as Neutral for now
            satellite_preference=sat_pref,
            crypto_preference=crypto_pref,
        )

        print("Bull full portfolio sum:", float(bull_full.sum()))
        print("Number of assets:", len(bull_full))
        print("\nBull full portfolio weights (sorted):")
        print(
            bull_full.sort_values(ascending=False)
            .to_string(float_format=lambda x: f"{x:0.4f}")
        )

    except Exception as e:
        print("❌ Error building BULL full portfolio:", e)




