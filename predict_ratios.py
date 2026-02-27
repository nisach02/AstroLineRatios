# predict_ratios.py
"""
Inference script for AstroLineRatiosPrediction.
Predicts the log-ratio of an emission line relative to Hbeta given physical parameters.
"""

"""
AstroLineRatios: Inference Utility
---------------------------------
Provides a streamlined interface for predicting astronomical line ratios
using the trained ML model and associated scaling metadata.
"""

import os
import joblib
import numpy as np
import pandas as pd

# Directories
PROCESSED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "processed_data")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl")
SCALER_PATH = os.path.join(PROCESSED_DIR, "scaler.pkl")
FEATURES_PATH = os.path.join(PROCESSED_DIR, "features.txt")

class RatioPredictor:
    def __init__(self):
        print("Loading model and metadata...")
        self.model = joblib.load(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        with open(FEATURES_PATH, "r") as f:
            self.feature_cols = [line.strip() for line in f.readlines()]
        print(f"Loaded {len(self.feature_cols)} features.")

    def predict(self, model_family, line_name, logU, lognH, Z):
        """
        Predict the log10(Line/Hbeta) ratio.
        """
        # Create a dictionary for the input features
        input_dict = {col: 0 for col in self.feature_cols}
        
        # Set continuous features
        input_dict["logU"] = logU
        input_dict["lognH"] = lognH
        input_dict["Z"] = Z
        
        # Set categorical features (One-hot encoding)
        model_col = f"model_{model_family}"
        line_col = f"line_{line_name}"
        
        if model_col in input_dict:
            input_dict[model_col] = 1
        else:
            print(f"Warning: Model family '{model_family}' not found in training data.")
            
        if line_col in input_dict:
            input_dict[line_col] = 1
        else:
            print(f"Warning: Line name '{line_name}' not found in training data.")

        # Convert to DataFrame to ensure correct column order
        df_input = pd.DataFrame([input_dict])[self.feature_cols]
        
        # Scale continuous features
        continuous_features = ["logU", "lognH", "Z"]
        df_input[continuous_features] = self.scaler.transform(df_input[continuous_features])
        
        # Predict
        log_ratio = self.model.predict(df_input.values)[0]
        return log_ratio

def main():
    predictor = RatioPredictor()
    
    # Example prediction cases using line names present in features.txt
    test_cases = [
        # Jin12_mid, [O III] 5007, logU=-1.0, lognH=1.0, Z=0.02
        ("Jin12_mid", "o3_5007", -1.0, 1.0, 0.02),
        # Jin12_mid, [N II] 6583, logU=-2.5, lognH=3.0, Z=0.02
        ("Jin12_mid", "n2_6583", -2.5, 3.0, 0.02),
        # lopez24, [O III] 5007, logU=-2.0, lognH=4.0, Z=0.02
        ("lopez24", "o3_5007", -2.0, 4.0, 0.02),
    ]
    
    print("\nSample Predictions (log10 ratios relative to Hbeta):")
    print("-" * 80)
    for model, line, logU, lognH, Z in test_cases:
        try:
            val = predictor.predict(model, line, logU, lognH, Z)
            print(f"Model: {model:10} | Line: {line:10} | logU: {logU:5} | lognH: {lognH:5} | Z: {Z:5} => log(Ratio): {val:.4f} (Ratio: {10**val:.4f})")
        except Exception as e:
            print(f"Error predicting for {line}: {e}")

if __name__ == "__main__":
    main()
