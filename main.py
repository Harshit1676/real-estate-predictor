from SRC.preprocessing import load_data, mean_impute, remove_outliers_iqr, standardize
from SRC.simple_linear import SimpleLinearRegression
from SRC.utils import plot_regression

# Load and preprocess
df = load_data('data/real_estate_data.csv')
df = mean_impute(df, 'area')
df = remove_outliers_iqr(df, 'price')

X = df['area'].values
y = df['price'].values

# Fit Simple Linear Regression
slr = SimpleLinearRegression(learning_rate=0.00000001, n_iters=5000)
slr.fit(X, y)
y_pred = slr.predict(X)

# Plot
plot_regression(X, y, y_pred, title="Price vs Area (Simple Linear Regression)")
