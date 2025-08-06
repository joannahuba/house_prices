# src/eda.py

import pandas as pd
import numpy as np

def count_corr(X, target):
    '''Count correlation between X and target'''
    X_copy = X.copy()
    X_copy['SalePrice'] = target
    corr_with_target = X_copy.corr()['SalePrice'].sort_values(ascending=False)
    corr_with_target = corr_with_target.reindex(corr_with_target.abs().sort_values(ascending=False).index)
    return corr_with_target

def numeric_categorical(df, X):
    numeric_features = X.select_dtypes(include=['int', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

    df_numeric = df[numeric_features]
    df_categorical = df[categorical_features]

    return df_numeric, df_categorical
