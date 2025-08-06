# functions for model training

def grid_search_of_2(feature1, feature2, params1, params2, X_train, y_train, n_estimators=True):
    '''function which creates GridSearch for two features'''

    # imports
    from xgboost import XGBRegressor
    from sklearn.model_selection import GridSearchCV

    param_grid={}

    if n_estimators:
        param_grid = {feature1 : params1,
                feature2 : params2,
                "n_estimators" : [1000],
                "learning_rate" : [0.01]}
    else:
        param_grid = {feature1 : params1,
                feature2 : params2}

    grid_search = GridSearchCV(XGBRegressor(random_state=42, enable_categorical=True), param_grid=param_grid, cv=5)
    grid_search.fit(X_train, y_train)
    return grid_search

def comparison_2_features_heatmap(summary_df, x_feature, y_feature, title):
    '''function which creates heatmap of mean test score
        for two features from grid search'''
    
    # imports
    import matplotlib.pyplot as plt
    import seaborn as sns

    pivot = summary_df.pivot(index=f'param_{y_feature}', columns=f'param_{x_feature}', values='mean_test_score')

    # chart
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(pivot, annot=True, fmt=".4f", cmap="viridis", ax=ax)
    ax.set_title(title)
    ax.set_ylabel(y_feature)
    ax.set_xlabel(x_feature)
    plt.show()

def errors(y_true, y_pred):
    '''Function which print basic metrics about prediction'''

    import pandas as pd
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = mse**0.5
    r2 = r2_score(y_true, y_pred)

    metrics = {
        "MAE": [mae],
        "MSE": [mse],
        "RMSE": [rmse],
        "R²": [r2]
    }

    df_metrics = pd.DataFrame(metrics)
    return df_metrics

def make_predictions(model, X_train, X_test):

    import numpy as np

    xgb = model

    y_train_pred = xgb.predict(X_train)
    y_train_pred = np.expm1(y_train_pred)
    y_test_pred = xgb.predict(X_test)
    y_test_pred = np.expm1(y_test_pred)

    return y_train_pred, y_test_pred
