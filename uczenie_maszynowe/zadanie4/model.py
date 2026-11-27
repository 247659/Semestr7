import numpy as np


class CollaborativeFiltering:
    def __init__(self, n_features=25, reg=12.0, lr=0.002, n_iters=800, seed=42):
        self.n_features = n_features
        self.reg = reg
        self.lr = lr
        self.n_iters = n_iters
        self.seed = seed

        self.X = None            # Cechy filmów: (M, n)
        self.P = None            # Parametry użytkowników: (R, n)
        self.p0 = None           # Wyraz wolny użytkowników: (1, R)
        self.movie_means = None  # Średnie oceny filmów (normalizacja)
        self.global_mean = 0.0

    def fit(self, Y, E):
        rng = np.random.default_rng(self.seed)
        M, R = Y.shape

        # 1. Normalizacja średnią po filmach (odjęcie średniej oceny każdego filmu)
        counts = E.sum(axis=1)
        self.global_mean = Y[E == 1].mean()
        self.movie_means = np.where(
            counts > 0,
            np.divide((Y * E).sum(axis=1), counts, out=np.zeros(M), where=counts > 0),
            self.global_mean,
        )
        Y_norm = (Y - self.movie_means[:, None]) * E

        # 2. Inicjalizacja losowa X, P oraz zerowa p0
        self.X = rng.normal(0, 0.1, size=(M, self.n_features))
        self.P = rng.normal(0, 0.1, size=(R, self.n_features))
        self.p0 = np.zeros((1, R))

        # 3. Optymalizacja metodą najszybszego spadku (jednoczesna aktualizacja X, P, p0)
        for _ in range(self.n_iters):
            pred = self.X @ self.P.T + self.p0
            error = (pred - Y_norm) * E

            grad_X = error @ self.P + self.reg * self.X
            grad_P = error.T @ self.X + self.reg * self.P
            grad_p0 = error.sum(axis=0, keepdims=True)

            self.X -= self.lr * grad_X
            self.P -= self.lr * grad_P
            self.p0 -= self.lr * grad_p0

        return self

    def predict_matrix(self):
        return (self.X @ self.P.T + self.p0) + self.movie_means[:, None]