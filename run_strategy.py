from src.backtest_engine import run_backtest
from src.visualizer import plot_backtest_results
import pandas as pd

def main():
    # 1. Run the simulation
    initial_capital = 100_000
    df = run_backtest(initial_nav=initial_capital, cash_buffer=0.02)

    # -------------------------------------------------
    # 2. The "Rocket Scientist" Audit (Transaction Costs)
    # -------------------------------------------------
    print("\n" + "="*40)
    print("🕵️‍♂️ REGIME & COST AUDIT")
    print("="*40)
    
    # A. Count Regime Changes
    # Shift regime column by 1 to compare today vs yesterday
    regime_changes = df[df['regime'] != df['regime'].shift(1)]
    # Subtract 1 because the first day is always a "change" from nothing
    num_switches = len(regime_changes) - 1 
    print(f"Regime Switches detected: {num_switches}")
    
    # B. Total Costs
    total_fees = df['trade_cost'].sum()
    print(f"Total Transaction Costs Paid: ${total_fees:,.2f} ({(total_fees/initial_capital):.2%} of initial)")

    # C. Verify Turnover happens on switch days
    # Let's look at the data on days where regimes switched
    if num_switches > 0:
        print("\nChecking activity on regime switch days (Sample of first 3):")
        # Skip the very first day t0
        switch_days_data = regime_changes.iloc[1:].head(3)
        print(switch_days_data[['regime', 'turnover', 'trade_cost']])
        
        avg_turnover_on_switch = regime_changes.iloc[1:]['turnover'].mean()
        print(f"\nAverage portfolio turnover during a regime switch: {avg_turnover_on_switch:.2%}")
    else:
        print("\n⚠️ No regime switches detected in period. Costs should be zero.")

    print("="*40 + "\n")

    # 3. Visualize Results
    plot_backtest_results(df, title="Eigen-Fund HMM Strategy (15-Year Backtest)")

if __name__ == "__main__":
    main()