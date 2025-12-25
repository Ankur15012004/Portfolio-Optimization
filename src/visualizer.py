import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from typing import List, Tuple
from datetime import datetime

# Set professional styling defaults
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 12

# Standard regime color map (using low opacity for background)
REGIME_COLORS = {
    "Bull": "green",
    "Bear": "red",
    "Neutral": "gray"
}

def _get_regime_intervals(df: pd.DataFrame) -> List[Tuple[datetime, datetime, str]]:
    """
    Helper function to find the start and end dates of contiguous regime blocks.
    Instead of painting day-by-day, we paint blocks of time for efficiency.
    
    Returns a list of tuples: (start_date, end_date, regime_label)
    """
    regimes = df['regime']
    dates = df.index
    
    intervals = []
    if len(regimes) == 0:
        return intervals

    current_regime = regimes.iloc[0]
    start_date = dates[0]
    
    # Iterate starting from the second day to detect changes
    for i in range(1, len(regimes)):
        if regimes.iloc[i] != current_regime:
            # Regime changed yesterday -> today. End the previous block yesterday.
            end_date = dates[i-1]
            intervals.append((start_date, end_date, current_regime))
            
            # Start new block today
            current_regime = regimes.iloc[i]
            start_date = dates[i]
            
    # Add the final block ending on the last day
    intervals.append((start_date, dates[-1], current_regime))
    
    return intervals

def calculate_drawdown(nav_series: pd.Series) -> pd.Series:
    """
    Calculates the percentage drawdown from the running high water mark.
    """
    running_max = nav_series.cummax()
    drawdown = (nav_series - running_max) / running_max
    return drawdown

def plot_backtest_results(df: pd.DataFrame, title: str = "HMM Regime-Switching Strategy Strategy"):
    """
    Creates a professional 2-panel chart:
    Top: Log-scale Equity Curve overlaid on Regime Background colors.
    Bottom: Underwater Drawdown chart.
    """
    # Calculate Drawdown data first
    drawdown = calculate_drawdown(df['NAV'])

    # Create figure and subplots (2 rows, 1 column, share x-axis)
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    fig.suptitle(title, fontsize=18, fontweight='bold', y=0.95)

    # --- TOP PANEL: EQUITY CURVE & REGIMES ---
    
    # 1. Plot Equity Curve (Log Scale for long-term compounding view)
    ax1.plot(df.index, df['NAV'], color='navy', linewidth=2, label='Portfolio NAV')
    ax1.set_yscale('log')
    ax1.set_ylabel('NAV (USD - Log Scale)', fontweight='bold')
    ax1.legend(loc='upper left')

    # 2. Paint Regime Backgrounds
    intervals = _get_regime_intervals(df)
    added_legend_labels = set()
    
    for start, end, regime_label in intervals:
        # Map complex labels (if any) to simple keys, fallback to Neutral
        simple_key = "Neutral"
        for key in REGIME_COLORS:
            if key in regime_label:
                simple_key = key
                break
                
        color = REGIME_COLORS.get(simple_key, "gray")
        
        # Only add to legend once per color to avoid duplicates
        label = simple_key if simple_key not in added_legend_labels else None
        added_legend_labels.add(simple_key)
        
        # Draw vertical span for the regime duration
        ax1.axvspan(start, end, color=color, alpha=0.15, label=label)

    # Add a secondary legend for regimes
    handles, labels = ax1.get_legend_handles_labels()
    # Filter out the NAV line from the regime legend display
    regime_handles = [h for h, l in zip(handles, labels) if l in REGIME_COLORS]
    regime_labels = [l for h, l in zip(handles, labels) if l in REGIME_COLORS]
    if regime_handles:
        ax1.legend(regime_handles, regime_labels, loc='lower right', title="Market Regime")


    # --- BOTTOM PANEL: DRAWDOWN ---
    
    # Plot Drawdown as an area chart
    ax2.fill_between(drawdown.index, drawdown, 0, color='red', alpha=0.3)
    ax2.set_ylabel('Drawdown (%)', fontweight='bold')
    ax2.set_ylim(bottom=drawdown.min()*1.1, top=0.01) # Set sensible limits
    
    # Format y-axis as percentage
    ax2.yaxis.set_major_formatter(mdates.DateFormatter('%Y')) # Placeholder to fix import issue
    vals = ax2.get_yticks()
    ax2.set_yticklabels(['{:,.0%}'.format(x) for x in vals])

    # --- FINAL FORMATTING ---
    
    # Format X-axis dates nicely (just years)
    date_fmt = mdates.DateFormatter('%Y')
    ax2.xaxis.set_major_formatter(date_fmt)
    fig.autofmt_xdate() # Rotate dates slightly to prevent overlap

    plt.tight_layout()
    # Adjust layout to make room for title
    plt.subplots_adjust(top=0.90)
    
    print("📊 Displaying plot...")
    plt.show()

# --- Small test block if run directly ---
if __name__ == "__main__":
    # Generate dummy data for testing plot mechanics
    dates = pd.date_range(start="2020-01-01", periods=500, freq="B")
    nav = [100000 * (1.0005**i) for i in range(500)] # Slow drift up
    # Add a fake crash
    for i in range(200, 250): nav[i] = nav[i-1] * 0.98
    
    regimes = ['Bull'] * 200 + ['Bear'] * 50 + ['Neutral'] * 250
    
    dummy_df = pd.DataFrame({
        'NAV': nav,
        'regime': regimes
    }, index=dates)
    
    print("Testing visualization with dummy data...")
    plot_backtest_results(dummy_df, title="TEST PLOT - DUMMY DATA")