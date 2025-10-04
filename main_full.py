"""
main_full.py
Runs the advanced pipeline:
- Loads dataset
- Cleans with imputers and IQR (two branches)
- Runs k-fold CV grid search for Ridge/Lasso
- Runs forward/backward selection and VIF analysis
- Runs polynomial validation + learning curves
- Builds stacking ensemble
- Computes metrics and bootstrap CIs and saves CSVs/plots
"""
import os
import numpy as np
import pandas as pd
from utils.preprocessing import SimpleImputer, remove_outliers_iqr, StandardScaler
from utils.cv import cross_val_score, grid_search_cv
from utils.curves import validation_curve, learning_curve
from utils.evaluation import r2_score, rmse, mae, mape, adjusted_r2, aic, bic, bootstrap_metric_ci
from utils.feature_selection import add_interaction_terms, forward_selection, backward_elimination, vif_dataframe
from models.multiple_linear import MultipleLinearRegression
from models.polynomial import PolynomialRegression
from models.simple_linear import SimpleLinearRegression
from models.ensemble import StackingRegressor
import matplotlib.pyplot as plt

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

DATA_PATH = "data/dataset.csv"
SEED = 42


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df


def prepare_branches(df):
    # two imputation methods: mean and median
    imp_mean = SimpleImputer(strategy="mean")
    df_mean = imp_mean.fit_transform(df)

    imp_med = SimpleImputer(strategy="median")
    df_med = imp_med.fit_transform(df)

    # branch with IQR outliers removed
    df_iqr = remove_outliers_iqr(df_mean, "price")
    return df_mean, df_med, df_iqr


def ridge_gridsearch(X, y):
    # scale
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    param_grid = {'alpha': [0.0, 1.0, 10.0, 100.0, 1000.0]}
    # Use method='normal' since closed form with ridge available
    def builder(alpha=0.0):
        return MultipleLinearRegression(fit_intercept=True, method="normal", alpha=alpha)
    results = grid_search_cv(builder, param_grid, Xs, y, metric=rmse, k=5)
    df = pd.DataFrame([{'alpha': r['params']['alpha'], 'mean_rmse': r['mean_score'], 'std': r['std']} for r in results])
    df.to_csv(os.path.join(RESULTS_DIR, "ridge_gridsearch.csv"), index=False)
    print("Saved ridge gridsearch results to", os.path.join(RESULTS_DIR, "ridge_gridsearch.csv"))
    return df, scaler


def feature_selection_and_vif(df, feature_names):
    X = df[feature_names].dropna().values
    y = df.loc[df[feature_names].dropna().index, "price"].values
    sel_idx, sel_names = forward_selection(X, y, feature_names)
    print("Forward selection chosen:", sel_names)
    sel_idx_b, sel_names_b = backward_elimination(X, y, feature_names)
    print("Backward elimination chosen:", sel_names_b)

    # compute VIF on full set
    from utils.feature_selection import vif_dataframe
    scaler = StandardScaler()
    Xs = scaler.fit_transform(df[feature_names].dropna().values)
    vifs = vif_dataframe(Xs, feature_names)
    vifs.to_csv(os.path.join(RESULTS_DIR, "vif.csv"), index=False)
    print("Saved VIFs to", os.path.join(RESULTS_DIR, "vif.csv"))
    return sel_names, sel_names_b, vifs


def polynomial_analysis(df):
    dfp = df[["area", "price"]].dropna().reset_index(drop=True)
    X = dfp[["area"]].values
    y = dfp["price"].values
    # Validation curve for degree with regularization (alpha fixed)
    def builder(degree=2):
        return PolynomialRegression(degree=degree, alpha=100.0)
    degrees = [1, 2, 3, 4, 5]
    results = validation_curve(lambda degree: PolynomialRegression(degree=degree, alpha=100.0), X, y,
                               param_name='degree', param_range=degrees, metric=rmse, k=4)
    # Learning curve for best degree (pick degree with lowest mean rmse from results)
    # results returned by validation_curve are grid search rows; find best
    # we can re-run grid_search to capture numeric
    from utils.cv import grid_search_cv
    grid = {'degree': degrees}
    gs = grid_search_cv(lambda degree: PolynomialRegression(degree=degree, alpha=100.0), grid, X, y, rmse, k=4)
    mean_scores = np.array([r['mean_score'] for r in gs])
    best_idx = np.argmin(mean_scores)
    best_degree = gs[best_idx]['params']['degree']
    print("Best polynomial degree (validation):", best_degree)
    train_sizes = [0.1, 0.25, 0.5, 0.75, 1.0]
    learning_curve(lambda degree=best_degree: PolynomialRegression(degree=degree, alpha=100.0),
                   X, y, rmse, train_sizes=train_sizes, k=4, degree=best_degree)
    return best_degree


def stacking_example(df, feature_names):
    dfc = df[feature_names + ["price"]].dropna().reset_index(drop=True)
    X = dfc[feature_names].values
    y = dfc["price"].values

    # base builders (closures)
    def base1(): return MultipleLinearRegression(fit_intercept=True, method="normal", alpha=0.0)
    def base2(): return MultipleLinearRegression(fit_intercept=True, method="normal", alpha=1000.0)
    def base3(): return PolynomialRegression(degree=2, alpha=100.0)

    def meta(): return MultipleLinearRegression(fit_intercept=True, method="normal", alpha=0.0)

    stack = StackingRegressor([base1, base2, base3], meta, k_folds=5, random_state=SEED)
    stack.fit(X, y)
    preds = stack.predict(X)
    # compute metrics and bootstrap CI for RMSE
    rm = rmse(y, preds)
    r2 = r2_score(y, preds)
    print("Stacking RMSE:", rm, "R2:", r2)
    # bootstrap CI for RMSE using model_predict closure
    def model_predict(Xq):
        return stack.predict(Xq)
    mean_rmse, lower, upper = bootstrap_metric_ci(model_predict, X, y, rmse, n_boot=300)
    print(f"Stacking RMSE bootstrap: mean={mean_rmse:.2f}, 95%CI=({lower:.2f}, {upper:.2f})")
    return stack, (rm, r2, mean_rmse, lower, upper)


def compare_and_save_models(df, feature_names):
    dfc = df[feature_names + ["price"]].dropna().reset_index(drop=True)
    X = dfc[feature_names].values
    y = dfc["price"].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # Train normal MLR and ridge (alpha chosen)
    mlr = MultipleLinearRegression(fit_intercept=True, method="normal", alpha=0.0)
    mlr.fit(Xs, y)
    preds_mlr = mlr.predict(Xs)
    mlr_stats = {
        'r2': r2_score(y, preds_mlr),
        'rmse': rmse(y, preds_mlr),
        'mae': mae(y, preds_mlr),
        'mape': mape(y, preds_mlr),
        'aic': aic(y, preds_mlr, p=Xs.shape[1]+1),
        'bic': bic(y, preds_mlr, p=Xs.shape[1]+1)
    }

    ridge = MultipleLinearRegression(fit_intercept=True, method="normal", alpha=1000.0)
    ridge.fit(Xs, y)
    preds_ridge = ridge.predict(Xs)
    ridge_stats = {
        'r2': r2_score(y, preds_ridge),
        'rmse': rmse(y, preds_ridge),
        'mae': mae(y, preds_ridge),
        'mape': mape(y, preds_ridge),
        'aic': aic(y, preds_ridge, p=Xs.shape[1]+1),
        'bic': bic(y, preds_ridge, p=Xs.shape[1]+1)
    }

    metrics_df = pd.DataFrame([{'model': 'mlr', **mlr_stats}, {'model': 'ridge', **ridge_stats}])
    metrics_df.to_csv(os.path.join(RESULTS_DIR, "model_metrics.csv"), index=False)
    print("Saved model metrics to", os.path.join(RESULTS_DIR, "model_metrics.csv"))
    return metrics_df


def main():
    df = load_data()
    df_mean, df_med, df_iqr = prepare_branches(df)
    features = ["area", "bedrooms", "bathrooms", "age", "distance_city",
                "crime_rate", "school_rating", "garage", "basement"]

    # Ridge gridsearch (example)
    print("\nRunning ridge grid search...")
    ridge_gridsearch(df_mean[features].dropna().values, df_mean.loc[df_mean[features].dropna().index, "price"].values)

    # Feature selection & VIF
    print("\nFeature selection & VIF...")
    sel_for, sel_back, vifs = feature_selection_and_vif(df_mean, features)

    # Polynomial analysis (validation + learning curve)
    print("\nPolynomial validation & learning curves (area)...")
    best_deg = polynomial_analysis(df_mean)

    # Stacking example
    print("\nStacking ensemble...")
    stack, stack_stats = stacking_example(df_mean, features)

    # Compare & save basic models
    print("\nComparing models and saving metrics...")
    compare_and_save_models(df_mean, features)

    print("\nAll done. Results are in the 'results/' folder.")

if __name__ == "__main__":
    main()
