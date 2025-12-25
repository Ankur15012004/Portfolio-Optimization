from src.production_hmm import fetch_latest_regime_signal,get_historical_regimes_dataframe

signal=fetch_latest_regime_signal()
print(f"Today market state is {signal["dominant_regime"]}")
print(f"Probabilities of market state are {signal["labeled_probabilities"]}")
print(f"TODAY DATE - {signal["date"]}")


history_df = get_historical_regimes_dataframe()
print(history_df.tail())
if not history_df.empty:
         bull_history_count = (history_df['Regime_Label'] == 'Bull').sum()
         print(f"Total days in Bull Regime: {bull_history_count}")
         bull_history_count = (history_df['Regime_Label'] == 'Bear').sum()
         print(f"Total days in Bear Regime: {bull_history_count}")
         bull_history_count = (history_df['Regime_Label'] == 'Neutral').sum()
         print(f"Total days in Neutral Regime: {bull_history_count}")



         