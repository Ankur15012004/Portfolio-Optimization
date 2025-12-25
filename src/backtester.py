import joblib 
import pandas as pd 
from src.regime_model import HMMRegimeDetector
from data.data_importer import load_hmm_features_for_regime_model
import os 
import numpy as np

# Define a constant for model storage
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'reports', 'hmm_model.joblib')
TRAIN_END_DATE = '2020-12-31'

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
        train_data = full_data_df[:full_data_df.index.get_loc(TRAIN_END_DATE)].values
    except KeyError:
        print(f"❌ Error: Training end date {TRAIN_END_DATE} not found in index.")
        return
    
    if len(train_data) == 0:
        print("❌ Error: Training data set is empty after split.")
        return

    # 3. Initialize and Train the Model (Baum-Welch)
    best_log_likelihood = -np.inf
    best_detector = None
    
    # Run the training 5 times with different seeds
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

        # 5. TESTING PHASE: Log-Likelihood on Out-of-Sample (OOS) Data
        print("\n--- 🧪 HMM STATISTICAL TEST ---")
    
        # Load the full data again
        full_data_df = load_hmm_features_for_regime_model(DATA_FILE_PATH)
        
        # Isolate the Out-of-Sample (OOS) data: data AFTER the training end date
        try:
            oos_data_df = full_data_df[full_data_df.index > TRAIN_END_DATE]
            oos_data = oos_data_df.values
            
            if len(oos_data) > 0:
                # Calculate the Log-Likelihood of the OOS data given the best trained model
                # This runs the Forward Algorithm on unseen data.
                oos_log_likelihood = best_detector.model.score(oos_data)
                
                # 6. Null Model Comparison (The Benchmark)
                # Compare against a Null Model: a single-state Bivariate Gaussian model
                # that assumes NO regime switching structure.
                null_model = HMMRegimeDetector(n_states=1, random_state=42)
                null_model.train(oos_data) # Train null model only on OOS data for fairness
                null_log_likelihood = null_model.model.score(oos_data)
                
                print(f"Total OOS Days: {len(oos_data)}")
                print(f"HMM (3-State) OOS Log-Likelihood: {oos_log_likelihood:.4f}")
                print(f"Null (1-State) OOS Log-Likelihood: {null_log_likelihood:.4f}")
                
                # Print a clear comparison statement
                if oos_log_likelihood > null_log_likelihood:
                    print("✨ **HMM passes statistical test:** Log-Likelihood is higher than the Null Model.")
                else:
                    print("⚠️ HMM fails statistical test. Log-Likelihood is lower than the Null Model.")
                    
            else:
                print("⚠️ OOS data set is empty. Cannot perform statistical test.")
        except KeyError:
            print("❌ Error: Could not slice OOS data. Check date formats.")

    else:
        print("❌ HMM training failed to produce a valid model.")


# File: src/backtester.py (New/Revised Function)

# --- Path definitions remain the same ---





# Example of how you would run this:
if __name__ == '__main__':
    train_and_save_hmm()