import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import make_scorer, mean_squared_error, root_mean_squared_error
import sys
import os

# Add the src directory to path to import local modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from features import add_features
from pipeline import preprocessor

def rmse(y_true, y_pred):
    return root_mean_squared_error(y_true, y_pred)

def train_baselines(data_path="data/houses_clean.parquet"):
    print(f"Loading cleaned data from {data_path}...")
    df = pd.read_parquet(data_path)
    
    # Target is SalePrice, not log_price for these baselines 
    # (though often predicting log_price is better for linear models)
    # But since user requested predicting exact price, we will keep SalePrice as target 
    # and let tree models handle non-linearities, and power transforms handle skewness of features.
    
    # Feature engineering
    df = add_features(df)
    
    X = df.drop(columns=["SalePrice", "log_price", "Id"], errors='ignore')
    y = df["SalePrice"]
    
    rmse_scorer = make_scorer(rmse, greater_is_better=False)
    
    models = {
        "Linear": Pipeline([("pre", preprocessor), ("m", LinearRegression())]),
        "Ridge": Pipeline([("pre", preprocessor), ("m", Ridge(alpha=5.0))]),
        "Lasso": Pipeline([("pre", preprocessor), ("m", Lasso(alpha=0.0005, max_iter=5000))]),
        "RandomForest": Pipeline([("pre", preprocessor), ("m", RandomForestRegressor(n_estimators=100, random_state=42))])
    }
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    print("Training Baselines (5-Fold CV)...")
    results = {}
    for name, pipe in models.items():
        print(f"Evaluating {name}...")
        scores = -cross_val_score(pipe, X, y, cv=kf, scoring=rmse_scorer, n_jobs=-1)
        mean_score = scores.mean()
        std_score = scores.std()
        results[name] = {"RMSE_mean": mean_score, "RMSE_std": std_score}
        print(f"{name} RMSE: {mean_score:.2f} ± {std_score:.2f}")
        
    return results

if __name__ == "__main__":
    train_baselines()
