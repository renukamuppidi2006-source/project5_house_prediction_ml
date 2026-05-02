from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PowerTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Define features lists
NUM = [
    "LotArea", "OverallQual", "OverallCond", "YearBuilt", "YearRemodAdd", 
    "TotalBsmtSF", "GrLivArea", "FullBath", "HalfBath", "TotRmsAbvGrd",
    "Fireplaces", "GarageCars", "GarageArea", "Age", "RemodAge", 
    "BathsTotal", "RoomsPerArea", "GarageQualCars", "HasBasement"
]

CAT = [
    "MSZoning", "Neighborhood", "BldgType", "HouseStyle", "Exterior1st",
    "KitchenQual", "ExterQual", "Foundation", "CentralAir", "PavedDrive", "HeatingQC"
]

# Numeric pipeline
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("pt", PowerTransformer(method="yeo-johnson")), # stabilize skewness
    ("scaler", StandardScaler())
])

# Categorical pipeline
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

# Column Transformer
preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_pipeline, NUM),
        ("cat", cat_pipeline, CAT)
    ]
)
