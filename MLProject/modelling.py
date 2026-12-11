import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

DATA_DIR = Path(__file__).resolve().parent / "diabetes_prediction_dataset_preprocessing"
TARGET = "diabetes"


def load_data():
    train = pd.read_csv(DATA_DIR / "diabetes_prediction_dataset_preprocessing_train.csv")
    test = pd.read_csv(DATA_DIR / "diabetes_prediction_dataset_preprocessing_test.csv")
    return train.drop(columns=TARGET), train[TARGET], test.drop(columns=TARGET), test[TARGET]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_estimators", type=int, default=50)
    parser.add_argument("--min_samples_leaf", type=int, default=20)
    args = parser.parse_args()

    mlflow.sklearn.autolog()
    X_train, y_train, X_test, y_test = load_data()

    with mlflow.start_run():
        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            min_samples_leaf=args.min_samples_leaf,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        print(f"Test accuracy: {model.score(X_test, y_test):.4f}")
