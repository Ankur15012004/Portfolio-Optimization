import pandas as pd
import os

# Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CRYPTO_FILE = os.path.join(BASE_DIR, 'data', 'eigen_fund_crypto_prices.csv')

print(f"🔍 INSPECTING: {CRYPTO_FILE}")

if not os.path.exists(CRYPTO_FILE):
    print("❌ ERROR: Crypto file does not exist!")
else:
    df = pd.read_csv(CRYPTO_FILE, index_col=0, parse_dates=True)
    
    if df.empty:
        print("❌ ERROR: File exists but is EMPTY.")
    else:
        print(f"✅ File loaded. Shape: {df.shape}")
        print(f"📅 Latest Date: {df.index[-1]}")
        print("\n🧐 COLUMNS FOUND IN CSV:")
        print(df.columns.tolist())
        
        print("\n🔎 CHECKING FOR TARGET TICKERS:")
        for ticker in ['BTC-USD', 'ETH-USD']:
            if ticker in df.columns:
                price = df.iloc[-1][ticker]
                print(f"   ✅ {ticker} found! Price: ${price:,.2f}")
            else:
                print(f"   ❌ {ticker} NOT FOUND. (Is it named 'BTC' or 'Adj Close' instead?)")