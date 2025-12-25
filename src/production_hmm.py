import joblib 
import pandas as pd 
from src.regime_model import HMMRegimeDetector
from data.data_importer import load_hmm_features_for_regime_model
import os 
import numpy as np

# Define a constant for model storage
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'reports', 'hmm_model_production.joblib')

DATA_FILE_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'eigen_fund_equity_prices.csv')

# --------------------------------------------------------------------------------
def train_and_save_hmm():
    """
    Performs the full HMM training and saves the best model instance.
    The data file is now correctly located based on the directory structure.
    """
    print("\n--- 🧠 STARTING HMM TRAINING PIPELINE ---")
    
    # 1. Load Full Historical Data
    # Use the correctly constructed absolute path
    full_data_df = load_hmm_features_for_regime_model(DATA_FILE_PATH)
    
    if full_data_df.empty:
        print("❌ Error: HMM features loading failed. Check data file path and contents.")
        return

    # 2. Chronological Split (Train vs. Test)
    # The training data must be strictly historical
    try:
        train_data = full_data_df.values
    except KeyError:
        print(f"❌ Error: Cant get access to full data try again or check the path for data again")
        return
    
    if len(train_data) == 0:
        print("❌ Error: Training data set is empty after split.")
        return

    # 3. Initialize and Train the Model (Baum-Welch)
    best_log_likelihood = -np.inf
    best_detector = None
    
    # Run the training 10 times with different seeds
    for seed in range(10):
        detector = HMMRegimeDetector(n_states=3, random_state=seed)
        detector.train(train_data)
        
        # Use the score method (Forward Algorithm) to get the Log-Likelihood
        score = detector.model.score(train_data)
        
        if score > best_log_likelihood:
            best_log_likelihood = score
            best_detector = detector
            print(f"🥇 New best model found (Seed {seed}): Log-Likelihood = {score:.2f}")

    # 4. Save the Best Model
    if best_detector:
        joblib.dump(best_detector, MODEL_PATH)
        print(f"\n✅ Best trained HMM model saved to: {MODEL_PATH}")
        # --- NEW CODE BLOCK: ENHANCED REPORTING ---
        print("\n--- 🧠 HMM PARAMETER SUMMARY (Best Model) ---")
        parameters = best_detector.get_parameters()
        
        # 1. INFERENCE: Determine the economic label for each state
        # Find the state with the highest mean VIX (Bear) and the state with the highest mean SPY return (Bull)
        means_df = pd.DataFrame(
            parameters["emission_means_mu"], 
            columns=['Mean SPY Log Ret', 'Mean VIX Level']
        )
        
        # Get the index of the highest VIX (Bear) and highest SPY return (Bull)
        bear_index = means_df['Mean VIX Level'].idxmax()
        bull_index = means_df['Mean SPY Log Ret'].idxmax()
        
        # The remaining index is Neutral (N=3 states)
        all_indices = {0, 1, 2}
        neutral_index = list(all_indices - {bear_index, bull_index})[0]

        # Create the final, ordered labels map
        regime_labels = {
            bull_index: "Bull Regime (High Ret, Low Vol)",
            bear_index: "Bear Regime (Low Ret, High Vol)",
            neutral_index: "Neutral Regime (Stable)"
        }
        
        # 2. Transition Matrix (A) Report
        print("\n## 1. Regime Transition Dynamics (A)")
        A_df = pd.DataFrame(parameters["transition_matrix_A"].round(4), 
                            index=[regime_labels[i] for i in range(3)], 
                            columns=[regime_labels[i] for i in range(3)])
        print("\nProbability of switching FROM row to column:")
        print(A_df)
        
        # 3. Emission Means (Mu) Report
        print("\n## 2. Emission Means (Economic Behavior)")
        means_df['Inferred Regime'] = [regime_labels[i] for i in range(3)]
        print(means_df.round(6).sort_values(by='Mean VIX Level')) # Sort by VIX for clarity
        
        # 4. Persistence (Interpretation of A)
        print("\n## 3. Regime Persistence (Likelihood of Staying in State)")
        persistence_df = pd.DataFrame({
            'Regime': [regime_labels[i] for i in range(3)],
            'Persistence %': [f"{parameters['transition_matrix_A'][i, i] * 100:.2f}%" for i in range(3)]
        }).sort_values(by='Persistence %', ascending=False)
        print(persistence_df)

        print("\n--- REPORT COMPLETE ---")

def fetch_latest_regime_signal() -> dict:
    """
    Service function to load the trained HMM, run Online Filtering, and return 
    the dominant economic label and the full set of labeled probabilities.
    """
    # 1. Load Model (Model Persistence)
    try:
        detector: HMMRegimeDetector = joblib.load(MODEL_PATH)
    except FileNotFoundError:
        return {"error": "Model not found. Run training."}

    # 2. Load Data (Data I/O)
    latest_weekly_data_df = load_hmm_features_for_regime_model(
        DATA_FILE_PATH, 
        lookback_days=7
    )
    if latest_weekly_data_df.empty:
        return {"error": "Could not load latest weekly data."}
    
    # 3. Get Labeled Signal (HMM Logic)
    
    # Run filtering to get raw probability vector (shape 3)
    regime_probs_over_week = detector.get_regime_probabilities(latest_weekly_data_df.values)
    raw_final_probs = regime_probs_over_week[-1]
    
    # Determine the dominant index
    dominant_index = np.argmax(raw_final_probs)
    
    # Get the stable economic label for the dominant state
    dominant_label = detector.regime_map.get(dominant_index, "Unknown")
    
    # 4. Create Labeled Probabilities Dictionary
    # Use the self-aware mapping to pair probabilities with their stable economic labels
    labeled_probabilities = {}
    for index, label in detector.regime_map.items():
        labeled_probabilities[label] = round(raw_final_probs[index], 4)
        
    print(f"✅ HMM Signal Fetched: Dominant Regime is {dominant_label}")
    
    # 5. Return Full Result
    return {
        "dominant_regime": dominant_label,
        "labeled_probabilities": labeled_probabilities,
        "date": latest_weekly_data_df.index[-1].strftime('%Y-%m-%d')
    }       

def get_historical_regimes_dataframe()->pd.DataFrame:
    """
    Loads the trained HMM and the full historical data, then uses the Viterbi 
    algorithm to find the most likely regime for every single historical day.
    
    Returns:
        pd.DataFrame: A DataFrame indexed by Date, with columns for Price, 
                      SPY_Log_Returns, VIX_Level, and the final 'Regime_Label'.
    """
    print("\n--- 📜 DECODING FULL REGIME HISTORY ---")

    try:
        detector: HMMRegimeDetector=joblib.load(MODEL_PATH)
        if not detector.is_trained:
             # This suggests a critical failure, but we'll try to recover labels if possible
             detector.is_trained = True # Assume it's trained if it was saved
             
        if not detector.regime_map:
             print("⚠️ Warning: Regime map empty after loading. Re-inferring labels...")
             # Re-run the label inference, which only relies on the internal means_
             # that hmmlearn correctly saves.
             detector._infer_and_set_labels() 
             
        if not detector.regime_map:
             raise Exception("Model is loaded but failed to establish labels.")
        
    except Exception as e :
        print(f"❌ Error loading model: {e}")
        return pd.DataFrame()
    
    # 2. Load Full Historical Features (SPY Log Ret, VIX Level)
    # The data must be the same data used for training!
    full_features_df = load_hmm_features_for_regime_model(DATA_FILE_PATH)
    
    if full_features_df.empty:
        print("❌ Error: Historical features could not be loaded.")
        return pd.DataFrame()
    
    # 3. Decode History (Viterbi Algorithm)
    # This calls the .decode_history() method in your HMMRegimeDetector
    # It returns a 1D NumPy array of indices (e.g., [1, 1, 0, 2, 0, ...])
    regime_indices = detector.decode_history(full_features_df.values)
    
    # 4. Map Indices to Stable Economic Labels
    # Use the detector's internal map (e.g., {0: 'Bear', 1: 'Bull', 2: 'Neutral'})
    regime_labels = pd.Series(regime_indices).map(detector.regime_map)

    # 5. Assemble the Final Labeled DataFrame
    # Create the final result DataFrame
    history_df = full_features_df.copy() # Features (Date, SPY Log Ret, VIX Level)
    history_df['Regime_Index'] = regime_indices
    history_df['Regime_Label'] = regime_labels.values
    
    print(f"✅ Successfully decoded {len(history_df)} days of regime history.")

    # The detector is smart! Find the Bull Regime index directly.
    bull_index = next(k for k, v in detector.regime_map.items() if v == 'Bull')
    print(f"Bull Regime corresponds to HMM Index: {bull_index}")
    
    return history_df



if __name__ == '__main__':
    train_and_save_hmm()
    