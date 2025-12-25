import time
from src.daily_runner import main as run_analyst_mode  # <--- UNCOMMENT THIS
from src.execute_trades import execute_simulated_trades as run_trader_mode

def main():
    print("\n" + "="*50)
    print("🚀 EIGEN-FUND: DAILY AUTOMATION SEQUENCE")
    print("="*50)

    # STEP 1: THE ANALYST (Update Data, Calc NAV, Log History)
    print("\n🔹 STEP 1: RUNNING ANALYST MODE (Daily Runner)...")
    try:
        run_analyst_mode()
        print("✅ Analyst Phase Complete.")
    except Exception as e:
        print(f"❌ CRITICAL ERROR in Analyst Phase: {e}")
        return 

    print("\n" + "-"*50)
    
    # STEP 2: THE TRADER (Execute Orders, Update Holdings)
    print("\n🔹 STEP 2: RUNNING TRADER MODE (Execution)...")
    
    try:
        run_trader_mode()
        print("✅ Trader Phase Complete.")
    except Exception as e:
        print(f"❌ CRITICAL ERROR in Trader Phase: {e}")
        return

    print("\n" + "="*50)
    print("✨ SYSTEM CYCLE COMPLETE. SEE YOU TOMORROW!")
    print("="*50)

if __name__ == "__main__":
    main()