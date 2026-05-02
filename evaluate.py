import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import os
import sys
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, root_mean_squared_error

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from features import add_features

def evaluate_model(data_path="data/houses_clean.parquet", model_path="models/house_price_xgb.joblib"):
    print(f"Evaluating model {model_path}...")
    df = add_features(pd.read_parquet(data_path))
    X = df.drop(columns=["SalePrice", "log_price", "Id"], errors='ignore')
    y = df["SalePrice"]
    
    # We will evaluate on a held-out test set
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = joblib.load(model_path)
    preds = model.predict(X_test)
    
    rmse = root_mean_squared_error(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    
    print(f"Evaluation Metrics:")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAE:  {mae:.2f}")
    print(f"R²:   {r2:.4f}")
    
    os.makedirs('outputs', exist_ok=True)
    os.makedirs('images', exist_ok=True)
    
    with open('outputs/metrics.txt', 'w') as f:
        f.write(f"RMSE: {rmse:.2f}\nMAE: {mae:.2f}\nR²: {r2:.4f}\n")
        
    # Residual analysis
    residuals = y_test - preds
    print(f"Residual mean ~ 0: {residuals.mean():.4f}")
    
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.scatter(preds, y_test, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel('Predicted Price')
    plt.ylabel('Actual Price')
    plt.title('Actual vs Predicted')
    
    plt.subplot(1, 2, 2)
    plt.scatter(preds, residuals, alpha=0.5)
    plt.axhline(0, color='r', linestyle='--')
    plt.xlabel('Predicted Price')
    plt.ylabel('Residuals')
    plt.title('Residual Plot')
    plt.tight_layout()
    plt.savefig('images/evaluation_plots.png')
    plt.close()

if __name__ == "__main__":
    evaluate_model()
