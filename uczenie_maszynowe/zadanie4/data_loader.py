import numpy as np
import pandas as pd


def load_data(train_path="train.csv", task_path="task.csv"):
    train_df = pd.read_csv(
        train_path, sep=";", header=None, names=["id", "user_id", "movie_id", "rating"]
    )
    task_df = pd.read_csv(
        task_path,
        sep=";",
        header=None,
        names=["id", "user_id", "movie_id", "rating"],
        keep_default_na=False,
    )
    return train_df, task_df


def create_mappings(train_df, task_df):
    all_movies = sorted(set(train_df["movie_id"]).union(task_df["movie_id"]))
    all_users = sorted(set(train_df["user_id"]).union(task_df["user_id"]))
    movie_to_idx = {m: i for i, m in enumerate(all_movies)}
    user_to_idx = {u: i for i, u in enumerate(all_users)}
    return movie_to_idx, user_to_idx


def build_matrices(df, movie_to_idx, user_to_idx):
    M, R = len(movie_to_idx), len(user_to_idx)
    Y = np.zeros((M, R), dtype=np.float64)
    E = np.zeros((M, R), dtype=np.float64)

    m_idx = df["movie_id"].map(movie_to_idx).values
    u_idx = df["user_id"].map(user_to_idx).values
    Y[m_idx, u_idx] = df["rating"].astype(float).values
    E[m_idx, u_idx] = 1.0
    return Y, E


def save_submission(task_df, predictions, output_path="submission.csv"):
    submission_df = task_df.copy()
    submission_df["rating"] = predictions
    submission_df.to_csv(output_path, sep=";", header=False, index=False)