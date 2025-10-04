import numpy as np
import matplotlib.pyplot as plt

class SimpleLinearRegression:
    def __init__(self, learning_rate=0.01, n_iters=1000):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weight = 0
        self.bias = 0
        self.cost_history = []

    def fit(self, X, y):
        n = len(X)
        self.weight = 0
        self.bias = 0

        for i in range(self.n_iters):
            y_pred = self.weight * X + self.bias
            dw = -(2/n) * np.sum(X * (y - y_pred))
            db = -(2/n) * np.sum(y - y_pred)
            self.weight -= self.lr * dw
            self.bias -= self.lr * db

            cost = (1/n) * np.sum((y - y_pred)**2)
            self.cost_history.append(cost)

        # Plot cost
        plt.plot(range(self.n_iters), self.cost_history)
        plt.xlabel("Iterations")
        plt.ylabel("MSE Cost")
        plt.show()

    def predict(self, X):
        return self.weight * X + self.bias
