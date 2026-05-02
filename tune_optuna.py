import optuna
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, root_mean_squared_error
from xgboost import XGBRegressor
import sys
import os

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from features import add_features
from pipeline import preprocessor

def tune_optuna(data_path="data/houses_clean.parquet", n_trials=30):
    print("Starting Optuna tuning for XGBoost...")
    df = add_features(pd.read_parquet(data_path))
    X = df.drop(columns=["SalePrice", "log_price", "Id"], errors='ignore')
    y = df["SalePrice"]
    
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 2.0),
            "random_state": 42,
            "n_jobs": -1
        }
        
        pipe = Pipeline([
            ("pre", preprocessor), 
            ("xgb", XGBRegressor(**params))
        ])
        
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_valid)
        
        return root_mean_squared_error(y_valid, preds)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    
    print("Best hyperparameters:")
    print(study.best_params)
    print(f"Best validation RMSE: {study.best_value:.2f}")
    
    return study.best_params

if __name__ == "__main__":
    best_params = tune_optuna(n_trials=10) # 10 for speed in demo
