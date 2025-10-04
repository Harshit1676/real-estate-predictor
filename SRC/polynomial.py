import numpy as np
from SRC.multiple_linear import MultipleLinearRegression

class PolynomialRegression:
    def __init__(self, degree=2, learning_rate=0.01, n_iters=1000, l2_lambda=0):
        self.degree = degree
        self.model = MultipleLinearRegression(learning_rate, n_iters, l2_lambda)

    def fit(self, X, y):
        X_poly = self._polynomial_features(X)
        self.model.fit(X_poly, y)

    def predict(self, X):
        X_poly = self._polynomial_features(X)
        return self.model.predict(X_poly)

    def _polynomial_features(self, X):
        X_poly = X.copy()
        for d in range(2, self.degree+1):
            X_poly = np.column_stack((X_poly, X**d))
        return X_poly
