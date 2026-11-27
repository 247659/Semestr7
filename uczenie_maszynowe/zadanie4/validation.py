import numpy as np
from data_loader import build_matrices
from model import CollaborativeFiltering


def cross_validate(
    train_df, movie_to_idx, user_to_idx, n_features, reg, n_folds=5, lr=0.002, n_iters=800, seed=42
):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(train_df))
    folds = np.array_split(indices, n_folds)

    rmses = []
    for k in range(n_folds):
        val_idx = folds[k]
        tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != k])

        Y_tr, E_tr = build_matrices(train_df.iloc[tr_idx], movie_to_idx, user_to_idx)
        val_df = train_df.iloc[val_idx]
        val_m = val_df["movie_id"].map(movie_to_idx).values
        val_u = val_df["user_id"].map(user_to_idx).values
        val_y = val_df["rating"].values

        model = CollaborativeFiltering(
            n_features=n_features, reg=reg, lr=lr, n_iters=n_iters, seed=seed
        )
        model.fit(Y_tr, E_tr)
        preds = np.clip(model.predict_matrix()[val_m, val_u], 0, 5)
        rmses.append(np.sqrt(np.mean((val_y - preds) ** 2)))

    return float(np.mean(rmses))


def select_best_hyperparameters(
    train_df,
    movie_to_idx,
    user_to_idx,
    n_features_grid=(8, 10, 13, 18, 25),
    reg_grid=(6.0, 8.0, 10.0, 12.0, 14.0),
    n_folds=5,
    lr=0.002,
    n_iters=800,
    seed=42,
):
    best_rmse = float("inf")
    best_params = None

    for n_features in n_features_grid:
        for reg in reg_grid:
            score = cross_validate(
                train_df,
                movie_to_idx,
                user_to_idx,
                n_features=n_features,
                reg=reg,
                n_folds=n_folds,
                lr=lr,
                n_iters=n_iters,
                seed=seed,
            )
            print(f"n={n_features:2d}, reg={reg:4.1f} -> {n_folds}-fold CV RMSE: {score:.4f}")
            if score < best_rmse:
                best_rmse = score
                best_params = (n_features, reg)

    return best_params, best_rmse