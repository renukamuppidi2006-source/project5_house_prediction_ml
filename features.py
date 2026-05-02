import pandas as pd

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds domain-specific features for house price prediction.
    """
    df = df.copy()
    
    current_year = 2024
    
    # Age of property
    if "YearSold" in df.columns:
        df["Age"] = df["YearSold"] - df["YearBuilt"]
        df["RemodAge"] = df["YearSold"] - df["YearRemodAdd"]
    else:
        df["Age"] = current_year - df["YearBuilt"]
        df["RemodAge"] = current_year - df["YearRemodAdd"]
        
    # Total Bathrooms
    df["BathsTotal"] = df["FullBath"] + 0.5 * df["HalfBath"]
    
    # Room Density (Rooms per Area)
    # Prevent division by zero
    safe_area = df["GrLivArea"].replace(0, 1)
    df["RoomsPerArea"] = df["TotRmsAbvGrd"] / safe_area
    
    # Quality of Garage
    df["GarageQualCars"] = df["GarageCars"].fillna(0) * (df["GarageArea"].fillna(0) / 200)
    
    # Has basement?
    df["HasBasement"] = (df["TotalBsmtSF"].fillna(0) > 0).astype(int)
    
    return df
