# plot_comparison.py
"""
Visual comparison of Real (Cloudy Simulation) vs Predicted (ML Model) grids.
Generates a 2x2 diagnostic plot.
"""

"""
AstroLineRatios: Visual Validation
----------------------------------
Generates sophisticated 2x2 diagnostic plots comparing original Cloudy 
simulations with ML predictions, connecting lines of constant U and nH.

Usage: python plot_comparison.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import glob

# Configuration
PROCESSED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "processed_data")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl")
SCALER_PATH = os.path.join(PROCESSED_DIR, "scaler.pkl")
FEATURES_PATH = os.path.join(PROCESSED_DIR, "features.txt")
CLOUDY_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "CloudyOutput")

class ComparisonPlotter:
    def __init__(self):
        print("Loading model and metadata...")
        self.model = joblib.load(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        with open(FEATURES_PATH, "r") as f:
            self.feature_cols = [line.strip() for line in f.readlines()]
            
    def predict(self, model_family, line_name, logU, lognH, Z):
        input_dict = {col: 0 for col in self.feature_cols}
        input_dict["logU"] = logU
        input_dict["lognH"] = lognH
        input_dict["Z"] = Z
        model_col = f"model_{model_family}"
        line_col = f"line_{line_name}"
        if model_col in input_dict: input_dict[model_col] = 1
        if line_col in input_dict: input_dict[line_col] = 1
        df_input = pd.DataFrame([input_dict])[self.feature_cols]
        continuous_features = ["logU", "lognH", "Z"]
        df_input[continuous_features] = self.scaler.transform(df_input[continuous_features])
        return self.model.predict(df_input.values)[0]

    def get_all_real_data(self, model_family, Z):
        """
        Gather all available data for a model family and metallicity.
        Returns a DataFrame with [logU, lognH, line_name, log_ratio_hb]
        """
        files = glob.glob(os.path.join(CLOUDY_DATA_DIR, f"{model_family}V4", f"{model_family}_*_z{Z}.output"))
        print(f"Found {len(files)} simulation files for {model_family}...")
        
        all_rows = []
        for filepath in files:
            # Extract logU from filename
            fname = os.path.basename(filepath)
            # pattern: {model_family}_{logU}_z{Z}.output
            try:
                parts = fname.replace(f"{model_family}_", "").replace(f"_z{Z}.output", "").split("_")
                logU = float(parts[0])
            except:
                continue
                
            with open(filepath, "r") as f:
                lines = f.readlines()
            
            header = ""
            for line in lines:
                if "|" in line and "Line" in line:
                    header = line
                    break
            if not header: continue
            
            cols = [c.strip() for c in header.split("|") if c.strip()]
            density_cols = [c for c in cols if c.startswith("n")]
            lognH_values = [float(c[1:]) for c in density_cols]
            
            for line in lines:
                if "|" in line and not "---" in line and not "Line" in line:
                    cells = [c.strip() for c in line.split("|") if c.strip()]
                    if len(cells) < len(cols): continue
                    row_data = dict(zip(cols, cells))
                    line_name = row_data["Line"]
                    
                    for i, lognH in enumerate(lognH_values):
                        val = float(row_data[density_cols[i]])
                        if val != -99.9:
                            all_rows.append({
                                "logU": logU,
                                "lognH": lognH,
                                "line": line_name,
                                "log_ratio": val
                            })
        return pd.DataFrame(all_rows)

    def plot(self):
        model_family = "lopez24"
        Z = 0.02
        df_real = self.get_all_real_data(model_family, Z)
        
        if df_real.empty:
            print("No data found for plotting.")
            return

        # Discrete values for Real data (truth)
        logU_real = sorted(df_real["logU"].unique())
        lognH_real = sorted(df_real["lognH"].unique())
        
        # Select a representative subset for labeling
        logU_plot = [u for u in logU_real if u in [-1.0, -1.5, -2.0, -2.5, -3.0, -3.5, -4.0]]
        lognH_plot = [n for n in lognH_real if n in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]]

        # Fine mesh for Predicted data (ML) to make it smooth
        logU_fine = np.linspace(min(logU_real), max(logU_real), 20)
        lognH_fine = np.linspace(min(lognH_real), max(lognH_real), 15)

        fig, axes = plt.subplots(2, 2, figsize=(15, 14))
        axes = axes.flatten()
        
        diagnostics = [
            ("ar3_9.0", "ar2_7.0", "ne5_14.3", "ne2_12.8", "ArIII/ArII", "NeV/NeII"),
            ("ar3_9.0", "ar2_7.0", "ne6_7.7", "ne5_14.3", "ArIII/ArII", "NeVI/NeV"),
            ("ar3_9.0", "ar2_7.0", "ne6_7.7", "ne3_15.6", "ArIII/ArII", "NeVI/NeIII"),
            ("ne3_15.6", "ne2_12.8", "o4_25.9", "ne2_12.8", "NeIII/NeII", "OIV/NeII")
        ]
        
        print("Generating smooth grids...")
        for idx, (x_n, x_d, y_n, y_d, x_lab, y_lab) in enumerate(diagnostics):
            ax = axes[idx]
            
            # --- REAL DATA GRID (Solid Mesh) ---
            # Lines of constant U
            for u in logU_real:
                subset = df_real[df_real["logU"] == u]
                x_vals, y_vals = [], []
                for n in lognH_real:
                    try:
                        xn_val = subset[(subset["lognH"] == n) & (subset["line"] == x_n)]["log_ratio"].values[0]
                        xd_val = subset[(subset["lognH"] == n) & (subset["line"] == x_d)]["log_ratio"].values[0]
                        yn_val = subset[(subset["lognH"] == n) & (subset["line"] == y_n)]["log_ratio"].values[0]
                        yd_val = subset[(subset["lognH"] == n) & (subset["line"] == y_d)]["log_ratio"].values[0]
                        x_vals.append(10**(xn_val - xd_val))
                        y_vals.append(10**(yn_val - yd_val))
                    except (IndexError, KeyError): continue
                if x_vals:
                    ax.plot(x_vals, y_vals, '-', color='DodgerBlue', alpha=0.3, lw=1)
                    if idx == 0 and u == logU_real[0]:
                        ax.plot([], [], '-', color='DodgerBlue', alpha=0.5, label="Cloudy Simulation")
                    # Label specific U lines
                    if u in [-1.0, -2.5, -4.0] and len(x_vals) > 0:
                        ax.text(x_vals[-1], y_vals[-1], f"U={u}", color='DodgerBlue', fontsize=8, alpha=0.7)

            # Lines of constant n
            for n in lognH_real:
                x_vals, y_vals = [], []
                for u in logU_real:
                    subset = df_real[df_real["logU"] == u]
                    try:
                        xn_val = subset[(subset["lognH"] == n) & (subset["line"] == x_n)]["log_ratio"].values[0]
                        xd_val = subset[(subset["lognH"] == n) & (subset["line"] == x_d)]["log_ratio"].values[0]
                        yn_val = subset[(subset["lognH"] == n) & (subset["line"] == y_n)]["log_ratio"].values[0]
                        yd_val = subset[(subset["lognH"] == n) & (subset["line"] == y_d)]["log_ratio"].values[0]
                        x_vals.append(10**(xn_val - xd_val))
                        y_vals.append(10**(yn_val - yd_val))
                    except (IndexError, KeyError): continue
                if x_vals:
                    ax.plot(x_vals, y_vals, ':', color='DodgerBlue', alpha=0.3, lw=0.8)
                    # Label specific n lines
                    if n in [2.0, 4.0, 6.0] and len(x_vals) > 0:
                         ax.text(x_vals[0], y_vals[0], f"n={n}", color='DodgerBlue', fontsize=8, alpha=0.7)

            # --- PREDICTED DATA GRID (Dashed Smooth Mesh) ---
            # Lines of constant U (ML) - uses fine mesh for smoothness
            for u in logU_fine:
                x_vals, y_vals = [], []
                for n in lognH_fine:
                    try:
                        px_n = self.predict(model_family, x_n, u, n, Z)
                        px_d = self.predict(model_family, x_d, u, n, Z)
                        py_n = self.predict(model_family, y_n, u, n, Z)
                        py_d = self.predict(model_family, y_d, u, n, Z)
                        x_vals.append(10**(px_n - px_d))
                        y_vals.append(10**(py_n - py_d))
                    except: continue
                if x_vals:
                    # Only plot a subset of fine lines to avoid clutter
                    alpha_main = 0.5 if u in logU_plot else 0.1
                    ax.plot(x_vals, y_vals, '--', color='Crimson', alpha=alpha_main, lw=1.2)
                    if idx == 0 and u == logU_fine[0]:
                        ax.plot([], [], '--', color='Crimson', alpha=0.7, label="ML Prediction")

            # Lines of constant n (ML)
            for n in lognH_fine:
                x_vals, y_vals = [], []
                for u in logU_fine:
                    try:
                        px_n = self.predict(model_family, x_n, u, n, Z)
                        px_d = self.predict(model_family, x_d, u, n, Z)
                        py_n = self.predict(model_family, y_n, u, n, Z)
                        py_d = self.predict(model_family, y_d, u, n, Z)
                        x_vals.append(10**(px_n - px_d))
                        y_vals.append(10**(py_n - py_d))
                    except: continue
                if x_vals:
                    alpha_dots = 0.3 if n in lognH_plot else 0.05
                    ax.plot(x_vals, y_vals, ':', color='Crimson', alpha=alpha_dots, lw=0.8)

            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel(x_lab, fontsize=12)
            ax.set_ylabel(y_lab, fontsize=12)
            ax.grid(True, which="both", ls="-", alpha=0.05)
            if idx == 0: ax.legend(fontsize=11)

        plt.suptitle(f"Real vs Predicted line ratio grids ({model_family}, Z={Z})\nSolid/Dots: Cloudy Simulation | Dashed/Dots: ML Model", fontsize=18, y=0.98)
        plt.tight_layout(rect=[0, 0.03, 1, 0.94])
        plt.savefig("comparison_grid.png", dpi=200)
        print("Updated comparison plot saved as comparison_grid.png")

if __name__ == "__main__":
    plotter = ComparisonPlotter()
    plotter.plot()
