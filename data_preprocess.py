# data_preprocess.py
"""
Data preprocessing pipeline for AstroLineRatiosPrediction project.

- Crawls `CloudyOutput` for `.output` files.
- Parses physical parameters (logU, Z) from filenames.
- Extracts line ratios relative to Hbeta across a range of densities (lognH).
- Performs encoding and splits into training/validation sets.
- Saves processed arrays as `train.npy` and `val.npy` in `processed_data/`.
"""

"""
AstroLineRatios: Data Preprocessing
-----------------------------------
Parses Cloudy simulation output files (.output) and transforms them into 
scaled, one-hot encoded datasets suitable for Machine Learning.

Usage: python data_preprocess.py
"""

import os
import glob
import re
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Directories (relative to project root)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CLOUDY_DATA_DIR = os.path.join(PROJECT_ROOT, "CloudyOutput")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "processed_data")

os.makedirs(PROCESSED_DIR, exist_ok=True)

def parse_filename(filepath):
    """
    Extracts model_family, logU, and Z from the filename.
    Format: [ModelFamily]_[logU]_z[Z].output
    """
    basename = os.path.basename(filepath).replace(".output", "")
    try:
        if "_z" in basename:
            rest, z_str = basename.split("_z")
            z_val = float(z_str)
            parts = rest.split("_")
            logu_val = float(parts[-1])
            model_family = "_".join(parts[:-1])
            return model_family, logu_val, z_val
    except Exception as e:
        print(f"Error parsing filename {filepath}: {e}")
    return None, None, None

def parse_output_file(filepath):
    """
    Parses a .output file which is a pipe-separated table.
    Returns a list of dictionaries with line ratios and their associated density.
    """
    rows = []
    model_family, logU, Z = parse_filename(filepath)
    if model_family is None:
        return []

    try:
        # Read the file to find the header and data
        with open(filepath, "r") as f:
            lines = f.readlines()
        
        header_line = ""
        data_lines = []
        for line in lines:
            if "|" in line:
                if "Line" in line and "n1.0" in line:
                    header_line = line
                elif "---" in line:
                    continue
                else:
                    data_lines.append(line)
        
        if not header_line:
            return []

        # Process header to get density columns
        cols = [c.strip() for c in header_line.split("|") if c.strip()]
        density_cols = [c for c in cols if c.startswith("n")]
        
        for line in data_lines:
            cells = [c.strip() for c in line.split("|") if c.strip()]
            if len(cells) < len(cols):
                continue
            
            # Map cells to columns
            row_data = dict(zip(cols, cells))
            line_name = row_data.get("Line") or row_data.get("CLine")
            
            for d_col in density_cols:
                try:
                    log_ratio = float(row_data[d_col])
                    if log_ratio == -99.9:
                        continue
                    
                    # Extract numeric density from column name (e.g., 'n1.0' -> 1.0)
                    lognH = float(d_col[1:])
                    
                    rows.append({
                        "model": model_family,
                        "logU": logU,
                        "lognH": lognH,
                        "Z": Z,
                        "line": line_name,
                        "log_ratio": log_ratio
                    })
                except (ValueError, KeyError):
                    continue
                    
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        
    return rows

def build_dataset():
    """Recurse through CloudyOutput and combine all data."""
    all_rows = []
    output_files = glob.glob(os.path.join(CLOUDY_DATA_DIR, "**", "*.output"), recursive=True)
    
    print(f"Found {len(output_files)} .output files.")
    
    for f in output_files:
        file_rows = parse_output_file(f)
        all_rows.extend(file_rows)
    
    df = pd.DataFrame(all_rows)
    print(f"Extracted {len(df)} data points.")
    return df

def main():
    df = build_dataset()
    if df.empty:
        print("No data extracted. Check file paths and formats.")
        return

    # Simple cleaning
    df = df.dropna().reset_index(drop=True)
    
    # Feature engineering: One-hot encoding for categorical variables
    # For a real project, we might want to save the encoder to reuse it during inference.
    df_encoded = pd.get_dummies(df, columns=["model", "line"], drop_first=False)
    
    # Separate features and target
    X_raw = df_encoded.drop(columns=["log_ratio"])
    y = df_encoded["log_ratio"].values
    
    # Feature scaling for continuous variables
    continuous_features = ["logU", "lognH", "Z"]
    scaler = StandardScaler()
    X_scaled = X_raw.copy()
    X_scaled[continuous_features] = scaler.fit_transform(X_raw[continuous_features])
    
    X = X_scaled.values
    
    print(f"Dataset shape after encoding and scaling: {X.shape}")
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Save arrays
    np.save(os.path.join(PROCESSED_DIR, "train.npy"), np.column_stack([X_train, y_train]))
    np.save(os.path.join(PROCESSED_DIR, "val.npy"), np.column_stack([X_val, y_val]))
    
    # Save the scaler and column names for reference (important for inference)
    joblib.dump(scaler, os.path.join(PROCESSED_DIR, "scaler.pkl"))
    feature_cols = X_raw.columns.tolist()
    with open(os.path.join(PROCESSED_DIR, "features.txt"), "w") as f:
        f.write("\n".join(feature_cols))
    
    print(f"Saved training data to {os.path.join(PROCESSED_DIR, 'train.npy')}")
    print(f"Saved validation data to {os.path.join(PROCESSED_DIR, 'val.npy')}")
    print(f"Saved scaler to {os.path.join(PROCESSED_DIR, 'scaler.pkl')}")
    print(f"Saved feature list to {os.path.join(PROCESSED_DIR, 'features.txt')}")

if __name__ == "__main__":
    main()
