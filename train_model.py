# train_model.py
"""
Training script for AstroLineRatiosPrediction ML model.

- Loads preprocessed training/validation data from `processed_data/`.
- Trains a GradientBoostingRegressor (default) or a simple MLP if desired.
- Evaluates on validation set and writes metrics to `model_report.txt`.
- Serialises the trained model to `model.pkl`.
"""

"""
AstroLineRatios: Model Training
-------------------------------
Trains a Gradient Boosting Regressor on preprocessed simulation data.
Generates performance reports and saves the serialized model for inference.

Usage: python train_model.py
"""

import os
import numpy as np
import joblib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "processed_data")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
REPORT_PATH = os.path.join(os.path.dirname(__file__), "model_report.txt")

def load_data(split: str):
    """Load training or validation data.

    The saved .npy files contain columns: features..., target.
    """
    path = os.path.join(PROCESSED_DIR, f"{split}.npy")
    data = np.load(path)
    X = data[:, :-1]
    y = data[:, -1]
    return X, y

def train_gb(X_train, y_train, X_val, y_val):
    model = GradientBoostingRegressor(
        n_estimators=500,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        verbose=1
    )
    model.fit(X_train, y_train)
    # Validation metrics
    preds = model.predict(X_val)
    rmse = mean_squared_error(y_val, preds, squared=False)
    mae = mean_absolute_error(y_val, preds)
    r2 = r2_score(y_val, preds)
    return model, rmse, mae, r2

def main():
    X_train, y_train = load_data("train")
    X_val, y_val = load_data("val")
    model, rmse, mae, r2 = train_gb(X_train, y_train, X_val, y_val)
    # Save model
    joblib.dump(model, MODEL_PATH)
    # Write report
    with open(REPORT_PATH, "w") as f:
        f.write(f"GradientBoostingRegressor trained\n")
        f.write(f"Validation RMSE: {rmse:.4f}\n")
        f.write(f"Validation MAE: {mae:.4f}\n")
        f.write(f"Validation R2: {r2:.4f}\n")
    print(f"Model saved to {MODEL_PATH}")
    print(f"Report written to {REPORT_PATH}")

if __name__ == "__main__":
    main()
