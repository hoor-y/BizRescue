import numpy as np


class KNNScratch:

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):

        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y, dtype=int)

        if self.k < 1 or self.k > len(self.X_train):
            raise ValueError("Invalid value of K")

        return self

    def get_neighbors(self, x):

        # Calculate squared Euclidean distances
        distances = np.sum(
            (self.X_train - x) ** 2,
            axis=1
        )

        # Select the K nearest neighbors
        indices = np.argsort(
            distances,
            kind="stable"
        )[:self.k]

        return self.y_train[indices]

    def predict_proba(self, X):

        X = np.asarray(X, dtype=float)
        probabilities = []

        for x in X:

            neighbors = self.get_neighbors(x)

            # Proportion of bankrupt neighbors
            p1 = np.mean(neighbors == 1)
            p0 = 1 - p1

            probabilities.append([p0, p1])

        return np.array(probabilities)

    def predict(self, X):

        probabilities = self.predict_proba(X)

        return np.argmax(probabilities, axis=1)