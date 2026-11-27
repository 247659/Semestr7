import numpy as np
from data_loader import build_matrices, create_mappings, load_data, save_submission
from model import CollaborativeFiltering
from validation import select_best_hyperparameters

TRAIN_PATH = "train.csv"
TASK_PATH = "task.csv"
SUBMISSION_PATH = "submission.csv"
SEED = 42


def main():
    # 1. Wczytanie danych i przygotowanie mapowań
    train_df, task_df = load_data(TRAIN_PATH, TASK_PATH)
    movie_to_idx, user_to_idx = create_mappings(train_df, task_df)

    # 2. Dobór hiperparametrów przez walidację krzyżową
    (best_n, best_reg), best_rmse = select_best_hyperparameters(
        train_df, movie_to_idx, user_to_idx, seed=SEED
    )
    print(f"\nWybrane parametry: n={best_n}, reg={best_reg} (CV RMSE={best_rmse:.4f})")

    # 3. Trening finalnego modelu na całym zbiorze train.csv
    Y_full, E_full = build_matrices(train_df, movie_to_idx, user_to_idx)
    final_model = CollaborativeFiltering(
        n_features=best_n, reg=best_reg, lr=0.002, n_iters=800, seed=SEED
    )
    final_model.fit(Y_full, E_full)
    full_preds = final_model.predict_matrix()

    # 4. Predykcja dla task.csv i zapis submission.csv
    task_m = task_df["movie_id"].map(movie_to_idx).values
    task_u = task_df["user_id"].map(user_to_idx).values

    raw_preds = full_preds[task_m, task_u]
    discrete_preds = np.clip(np.rint(raw_preds), 0, 5).astype(int)

    save_submission(task_df, discrete_preds, SUBMISSION_PATH)
    print(f"Zapisano {len(discrete_preds)} predykcji do {SUBMISSION_PATH}")


if __name__ == "__main__":
    main()