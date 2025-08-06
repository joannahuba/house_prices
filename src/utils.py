# utils

def add_new_cols(df):
    df['GarageAreaPerCar'] = df['GarageArea']/df['GarageCars']
    df['TotalGroundArea'] = df['TotalBsmtSF'] + df['1stFlrSF']
    df['HouseAge'] = df['YrSold'] - df['YearBuilt'] ##
    df['SinceRemodel'] = df['YrSold'] - df['YearRemodAdd']
    df['GarageBuiltWithHouse'] = (df['GarageYrBlt'] == df['YearBuilt']) ##
    df['TotalBathrooms'] = df['FullBath'] + 0.5*df['HalfBath'] + df['BsmtFullBath'] + 0.5*df['BsmtHalfBath']
    df['TotalLivingSF'] = df['1stFlrSF'] + df['2ndFlrSF'] + df['GrLivArea']
    df['HasPool'] = df['PoolArea'].notna().astype(int)

    return df
