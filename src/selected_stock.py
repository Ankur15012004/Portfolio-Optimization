# --- CONFIGURATION FILE FOR ASSET SELECTION ---
# (Your existing picks...)
MANUAL_CORE_PICKS = ['NVDA', 'AAPL', 'PLTR', 'MSFT', 'TSLA', 'JPM', 'GOOGL', 'AMZN']
ALGO_DIVERSIFIERS = [
    'XLV', 'WMT', 'SCHD', 'NEE', 'JNJ', 'DUK', 'PG', 
    'V', 'ANET', 'VGT', 'SPY', 'VTI', 'ISRG',
    'NVO', 'XOM', 'FNV', 'AEM'
]
CURRENT_PORTFOLIO_UNIVERSE = MANUAL_CORE_PICKS + ALGO_DIVERSIFIERS

# ---
# 🚀 NEW CORE-SATELLITE DEFINITIONS (Based on 2010+ Data)
# ---

# 🛰️ SATELLITES: Assets with 'ragged' data (IPO'd after Jan 2010)
# We will set these weights MANUALLY.
SATELLITE_UNIVERSE = ['PLTR', 'TSLA', 'ANET', 'SCHD']

# 🏛️ CORE: Assets with a full, clean history since Jan 2010
# The MVO will optimize this 21-asset block.
# We get this by taking all 25 assets and removing the 4 satellites.
CORE_UNIVERSE = [
    asset for asset in CURRENT_PORTFOLIO_UNIVERSE 
    if asset not in SATELLITE_UNIVERSE
]

# (Your crypto universe remains separate)
CURRENT_CRYPTO_UNIVERSE = ['BTC-USD', 'ETH-USD', 'SOL-USD', 'BNB-USD', 
                           'XRP-USD', 'ADA-USD', 'DOT-USD', 'AVAX-USD']