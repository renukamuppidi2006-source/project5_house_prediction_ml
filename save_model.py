import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
import joblib
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from features import add_features
from pipeline import preprocessor
from tune_optuna import tune_optuna

def save_final_model(data_path="data/houses_clean.parquet", model_path="models/house_price_xgb.joblib"):
    # Tune and get best params
    # Using small n_trials for faster build in demo
    best_params = tune_optuna(data_path, n_trials=5)
    
    print("Training final model on full dataset...")
    df = add_features(pd.read_parquet(data_path))
    X = df.drop(columns=["SalePrice", "log_price", "Id"], errors='ignore')
    y = df["SalePrice"]
    
    final_pipeline = Pipeline([
        ("pre", preprocessor),
        ("xgb", XGBRegressor(**best_params))
    ])
    
    final_pipeline.fit(X, y)
    
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(final_pipeline, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    save_final_model()
