import numpy as np 
import hmmlearn as hmm 
from hmmlearn.hmm import GaussianHMM

class HMMRegimeDetector:
    """
    A class to encapsulate the Hidden Markov Model logic for market regime detection
    using continuous, multivariate (SPY Returns, VIX Level) observations.
    """
    def __init__(self,n_states=3,covariance_type='full',n_iter=100,random_state=42):
        # ------------------ HMM PARAMETERS ------------------
        # N_STATES: The number of hidden regimes (Bull, Bear, Neutral).
        self.n_states=n_states
        self.regime_map={}

        # COVARIANCE_TYPE: Defines the structure of the Emission Probability Matrix (B).
        # 'full' is essential for you, as it allows the two variables (SPY, VIX) to be correlated 
        # within each regime, capturing the key relationship (e.g., negative correlation in Bull).
        self.covariance_type=covariance_type

        ## N_ITER: The maximum number of Expectation-Maximization (EM) iterations for Baum-Welch.
        # Training stops if the log-likelihood gain falls below a tolerance (tol) or n_iter is reached.

        self.n_iter=n_iter

        # RANDOM_STATE: A seed for reproducibility. Crucial since EM can get stuck in local optima.
        self.random_state = random_state

        ## Initiaize the hidden markov model (HMM) object

        self.model=GaussianHMM(
            n_components=self.n_states,
            covariance_type=self.covariance_type,
            n_iter=self.n_iter,
            random_state=self.random_state
        )
        self.is_trained=False
        

    def _infer_and_set_labels(self):
        """
        Infers the economic meaning (Bull, Bear, Neutral) of the arbitrary HMM state indices (0, 1, 2)
        based on the estimated emission means (means_).
        """
        if not self.is_trained:
            raise Exception("Cannot infer labels: Model not trained.")
        
        means = self.model.means_  # shape (3, 2) -> [SPY Log Ret, VIX Level]
        
        # 1. Identify Bear Regime: Highest VIX Level
        # VIX is the second column (index 1)
        bear_index = np.argmax(means[:, 1])
        
        # 2. Identify Bull Regime: Highest SPY Log Return (among remaining states)
        # Create a temporary array excluding the Bear index
        temp_means = np.copy(means)
        temp_means[bear_index, :] = -np.inf # Exclude bear state from bull search
        bull_index = np.argmax(temp_means[:, 0]) # Find max return in the rest

        # 3. Identify Neutral Regime: The remaining state
        all_indices = {0, 1, 2}
        neutral_index = list(all_indices - {bear_index, bull_index})[0]

        # 4. Set the final, permanent mapping (Index -> Label)
        self.regime_map = {
            bull_index: "Bull",
            bear_index: "Bear",
            neutral_index: "Neutral"
        }
        print(f"🧠 Labels inferred: {self.regime_map}")

    def train(self,data:np.ndarray):
        """
        Estimates the HMM parameters (pi, A, B) using the Baum-Welch algorithm.
        Input 'data' should be a 2D array: (n_samples, n_features), e.g., (15 years, 2 features).
        """

        print(f"Starting HMM training on {len(data)} observations...")
        # .fit() runs the Baum-Welch algorithm (an EM method) to find the Maximum Likelihood 
        # estimates for the HMM parameters: startprob_, transmat_, means_, and covars_.
        self.model.fit(data)
        self.is_trained=True
        print("HMM parameter estimated")
        # CRITICAL STEP: Infer labels immediately after training
        self._infer_and_set_labels()
        print("HMM parameter estimated and labels set.")

    def decode_history(self,data: np.ndarray)->np.ndarray:
        """
        Uses the Viterbi Algorithm to find the single most likely sequence of hidden states 
        (S*_{1:T}) given all observations (X_{1:T}). Used for historical labeling.
        """

        if not self.is_trained:
            raise Exception("Model must be trained before decoding.")
        
        # .predict() uses Viterbi by default to return the most probable single path.
        return self.model.predict(data)
    
    

    
    # ------------------ 3. REAL-TIME FILTERING (FORWARD ALGORITHM) ------------------

    def get_regime_probabilities(self,new_data:np.ndarray)->np.ndarray:
        """
        Performs Online Filtering: Computes the posterior probability for each state
        (P(S_t | X_{1:t})) for a sequence of new observations.
        
        For weekly update (7 days), new_data has shape (7, 2).
        It returns an array of shape (7, 3), where the last row is P(S_{T+7} | X_{1:T+7}).
        """
        if not self.is_trained:
            raise Exception("Model must be trained before inference.")
            
        # .predict_proba() computes the Forward probabilities (the alpha vector)
        # for every observation in 'new_data'. This is the core of your weekly update.
        return self.model.predict_proba(new_data)
    
    def get_current_regime_label(self, new_data: np.ndarray) -> int:
        """
        Returns the index of the most probable state for the LATEST data point in the sequence.
        """
        # Get the full array of probabilities for all new days
        probabilities = self.get_regime_probabilities(new_data)
        # We only care about the last row (the latest day T+7) and the state with the max prob.
        # The index (0, 1, or 2) corresponds to the most likely regime.
        return np.argmax(probabilities[-1])
    
    def get_current_regime_label(self, new_data: np.ndarray) -> str:
        """
        Returns the economic label (e.g., 'Bull') for the latest data point.
        """
        probabilities = self.get_regime_probabilities(new_data)
        dominant_index = np.argmax(probabilities[-1])
        
        # Use the stored map for the final output!
        return self.regime_map.get(dominant_index, "Unknown")
    

    def get_parameters(self) -> dict:
        """Returns the estimated HMM parameters for reporting."""
        if not self.is_trained:
            return {"status": "Model not trained."}
            
        return {
            "start_probabilities_pi": self.model.startprob_,
            "transition_matrix_A": self.model.transmat_,
            "emission_means_mu": self.model.means_,
            "emission_covariances_Sigma": self.model.covars_
        }





