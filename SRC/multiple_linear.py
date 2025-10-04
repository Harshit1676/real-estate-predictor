import numpy as np

class MultipleLinearRegression:
    def __init__(self, learning_rate=0.01, n_iters=1000, l2_lambda=0):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.l2_lambda = l2_lambda
        self.weights = None
        self.bias = 0
        self.cost_history = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for i in range(self.n_iters):
            y_pred = np.dot(X, self.weights) + self.bias
            dw = -(2/n_samples) * (np.dot(X.T, (y - y_pred))) + 2 * self.l2_lambda * self.weights
            db = -(2/n_samples) * np.sum(y - y_pred)
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
            cost = (1/n_samples) * np.sum((y - y_pred)**2) + self.l2_lambda * np.sum(self.weights**2)
            self.cost_history.append(cost)

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias
