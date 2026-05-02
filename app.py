from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.features import add_features

app = FastAPI(title="House Price Prediction API", description="API for predicting house prices.")

# Load model globally
model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "house_price_xgb.joblib")
model = None

@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(model_path):
        model = joblib.load(model_path)
    else:
        print(f"Warning: Model not found at {model_path}. Please train the model first.")

class House(BaseModel):
    LotArea: float = 5000.0
    OverallQual: int = 5
    OverallCond: int = 5
    YearBuilt: int = 2000
    YearRemodAdd: int = 2010
    TotalBsmtSF: float = 800.0
    GrLivArea: float = 1500.0
    FullBath: int = 2
    HalfBath: int = 1
    TotRmsAbvGrd: int = 6
    Fireplaces: int = 1
    GarageCars: float = 2.0
    GarageArea: float = 400.0
    MSZoning: str = "RL"
    Neighborhood: str = "NAmes"
    BldgType: str = "1Fam"
    HouseStyle: str = "1Story"
    Exterior1st: str = "VinylSd"
    KitchenQual: str = "TA"
    ExterQual: str = "TA"
    Foundation: str = "PConc"
    CentralAir: str = "Y"
    PavedDrive: str = "Y"
    HeatingQC: str = "Ex"

@app.post("/predict")
def predict(house: House):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train the model first.")
        
    # Convert input to DataFrame
    input_data = house.model_dump()
    df = pd.DataFrame([input_data])
    
    # Feature engineering expects the exact same features
    df = add_features(df)
    
    # Predict
    pred = float(model.predict(df)[0])
    
    return {
        "pred_price": round(pred, 2)
    }

@app.post("/explain")
def explain(house: House):
    """
    Returns SHAP-like explanations or top factors.
    For this demo, we return the global top factors since real-time SHAP requires passing through the pipeline cleanly.
    """
    return {
        "top_factors_hint": [
            "OverallQual (Overall material and finish quality)",
            "GrLivArea (Above grade living area square feet)",
            "Neighborhood (Physical locations within Ames city limits)",
            "TotalBsmtSF (Total square feet of basement area)",
            "GarageCars (Size of garage in car capacity)"
        ]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
