import pandas as pd
import numpy as np
import os

def generate_synthetic_housing_data(num_samples=2000, random_state=42):
    np.random.seed(random_state)
    
    # Generate numerical features
    id_col = np.arange(1, num_samples + 1)
    
    # Lot Area (sq ft) - heavily right skewed
    lot_area = np.random.lognormal(mean=9.1, sigma=0.4, size=num_samples)
    lot_area = np.clip(lot_area, 1300, 100000).astype(int)
    
    # Year Built
    year_built = np.random.randint(1880, 2024, size=num_samples)
    
    # Year Remodelled (must be >= YearBuilt)
    year_remod_add = np.random.randint(year_built, 2024, size=num_samples)
    
    # Above grade living area
    gr_liv_area = np.random.lognormal(mean=7.3, sigma=0.3, size=num_samples)
    gr_liv_area = np.clip(gr_liv_area, 330, 5600).astype(int)
    
    # Basement Area
    total_bsmt_sf = gr_liv_area * np.random.uniform(0.3, 0.8, size=num_samples)
    total_bsmt_sf = np.where(np.random.rand(num_samples) < 0.05, 0, total_bsmt_sf) # 5% no basement
    total_bsmt_sf = total_bsmt_sf.astype(int)
    
    # Quality and Condition (1-10)
    overall_qual = np.random.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], size=num_samples, p=[0.01, 0.01, 0.03, 0.05, 0.25, 0.25, 0.2, 0.1, 0.07, 0.03])
    overall_cond = np.random.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], size=num_samples, p=[0.01, 0.01, 0.03, 0.05, 0.5, 0.2, 0.1, 0.05, 0.03, 0.02])
    
    # Bathrooms
    full_bath = np.random.choice([0, 1, 2, 3, 4], size=num_samples, p=[0.01, 0.45, 0.45, 0.08, 0.01])
    half_bath = np.random.choice([0, 1, 2], size=num_samples, p=[0.6, 0.38, 0.02])
    
    # Rooms
    tot_rms_abv_grd = np.random.poisson(lam=6.5, size=num_samples)
    tot_rms_abv_grd = np.clip(tot_rms_abv_grd, 2, 14).astype(int)
    
    # Fireplaces
    fireplaces = np.random.choice([0, 1, 2, 3], size=num_samples, p=[0.45, 0.45, 0.09, 0.01])
    
    # Garage
    garage_cars = np.random.choice([0, 1, 2, 3, 4], size=num_samples, p=[0.05, 0.25, 0.5, 0.15, 0.05])
    garage_area = garage_cars * np.random.uniform(200, 300, size=num_samples)
    garage_area = np.where(garage_cars == 0, 0, garage_area).astype(int)
    
    # Generate categorical features
    ms_zoning = np.random.choice(['RL', 'RM', 'C (all)', 'FV', 'RH'], size=num_samples, p=[0.75, 0.15, 0.02, 0.05, 0.03])
    neighborhood = np.random.choice(
        ['NAmes', 'CollgCr', 'OldTown', 'Edwards', 'Somerst', 'Gilbert', 'NridgHt', 'Sawyer', 'NWAmes', 'SawyerW', 'Mitchel', 'BrkSide', 'Crawfor', 'IDOTRR', 'Timber', 'NoRidge', 'StoneBr', 'SWISU', 'ClearCr', 'MeadowV', 'BrDale', 'Blmngtn', 'Veenker', 'NPkVill', 'Blueste'],
        size=num_samples
    )
    bldg_type = np.random.choice(['1Fam', 'TwnhsE', 'Duplex', 'Twnhs', '2fmCon'], size=num_samples, p=[0.8, 0.08, 0.05, 0.04, 0.03])
    house_style = np.random.choice(['1Story', '2Story', '1.5Fin', 'SLvl', 'SFoyer', '1.5Unf', '2.5Unf', '2.5Fin'], size=num_samples, p=[0.5, 0.3, 0.1, 0.04, 0.03, 0.01, 0.01, 0.01])
    exterior_1st = np.random.choice(['VinylSd', 'MetalSd', 'HdBoard', 'Wd Sdng', 'Plywood', 'CemntBd', 'BrkFace', 'WdShing', 'Stucco', 'AsbShng'], size=num_samples)
    kitchen_qual = np.random.choice(['Ex', 'Gd', 'TA', 'Fa'], size=num_samples, p=[0.1, 0.4, 0.45, 0.05])
    exter_qual = np.random.choice(['Ex', 'Gd', 'TA', 'Fa'], size=num_samples, p=[0.05, 0.35, 0.55, 0.05])
    foundation = np.random.choice(['PConc', 'CBlock', 'BrkTil', 'Slab', 'Stone', 'Wood'], size=num_samples, p=[0.45, 0.4, 0.1, 0.02, 0.02, 0.01])
    central_air = np.random.choice(['Y', 'N'], size=num_samples, p=[0.93, 0.07])
    paved_drive = np.random.choice(['Y', 'P', 'N'], size=num_samples, p=[0.9, 0.03, 0.07])
    heating_qc = np.random.choice(['Ex', 'Gd', 'TA', 'Fa', 'Po'], size=num_samples, p=[0.5, 0.2, 0.25, 0.04, 0.01])
    
    # Calculate price based on features (hidden true function)
    # Base price
    base_price = 50000
    
    # Coefficients
    price = base_price
    price += gr_liv_area * 60
    price += lot_area * 2
    price += total_bsmt_sf * 40
    price += overall_qual * 15000
    price += overall_cond * 5000
    price += garage_cars * 10000
    price += full_bath * 12000
    price += (year_built - 1900) * 200
    
    # Categorical multipliers
    zoning_mult = {'RL': 1.0, 'RM': 0.8, 'C (all)': 0.5, 'FV': 1.2, 'RH': 0.8}
    qual_mult = {'Ex': 1.3, 'Gd': 1.1, 'TA': 1.0, 'Fa': 0.8, 'Po': 0.6}
    air_mult = {'Y': 1.05, 'N': 0.9}
    
    for i in range(num_samples):
        price[i] *= zoning_mult[ms_zoning[i]]
        price[i] *= qual_mult[kitchen_qual[i]]
        price[i] *= air_mult[central_air[i]]
        
        # Add random noise (representing unobserved factors)
        noise_factor = np.random.normal(1.0, 0.1)
        price[i] *= noise_factor
        
    sale_price = np.clip(price, 30000, 1000000).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Id': id_col,
        'LotArea': lot_area,
        'YearBuilt': year_built,
        'YearRemodAdd': year_remod_add,
        'GrLivArea': gr_liv_area,
        'TotalBsmtSF': total_bsmt_sf,
        'OverallQual': overall_qual,
        'OverallCond': overall_cond,
        'FullBath': full_bath,
        'HalfBath': half_bath,
        'TotRmsAbvGrd': tot_rms_abv_grd,
        'Fireplaces': fireplaces,
        'GarageCars': garage_cars,
        'GarageArea': garage_area,
        'MSZoning': ms_zoning,
        'Neighborhood': neighborhood,
        'BldgType': bldg_type,
        'HouseStyle': house_style,
        'Exterior1st': exterior_1st,
        'KitchenQual': kitchen_qual,
        'ExterQual': exter_qual,
        'Foundation': foundation,
        'CentralAir': central_air,
        'PavedDrive': paved_drive,
        'HeatingQC': heating_qc,
        'SalePrice': sale_price
    })
    
    # Introduce some missing values randomly for imputation
    for col in ['LotArea', 'GarageCars', 'GarageArea']:
        mask = np.random.rand(num_samples) < 0.02 # 2% missing
        df.loc[mask, col] = np.nan
        
    return df

if __name__ == "__main__":
    print("Generating synthetic housing data...")
    df = generate_synthetic_housing_data(3000)
    
    os.makedirs('data', exist_ok=True)
    filepath = 'data/houses.csv'
    df.to_csv(filepath, index=False)
    
    print(f"Dataset generated with {df.shape[0]} rows and {df.shape[1]} columns.")
    print(f"Saved to {filepath}")
    print(df.head())
