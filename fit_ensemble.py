"""Fit the three ranking models used by recommend.py."""
import argparse
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier


MODELS = {
    "model_base.json": {
        "iterations": 200,
        "depth": 4,
        "learning_rate": 0.06,
        "l2_leaf_reg": 4,
    },
    "model_deep.json": {
        "iterations": 150,
        "depth": 5,
        "learning_rate": 0.08,
        "l2_leaf_reg": 6,
    },
    "model_positive.json": {
        "iterations": 200,
        "depth": 4,
        "learning_rate": 0.06,
        "l2_leaf_reg": 4,
        "class_weights": [1, 20],
    },
}


def fit(examples_path: Path, destination: Path) -> None:
    train = pd.read_parquet(examples_path)
    feature_names = [
        column
        for column in train.columns
        if column not in {"request_id", "item_id", "target"}
    ]
    destination.mkdir(parents=True, exist_ok=True)
    for filename, settings in MODELS.items():
        model = CatBoostClassifier(
            random_seed=42,
            thread_count=3,
            allow_writing_files=False,
            verbose=False,
            **settings,
        )
        model.fit(train[feature_names], train["target"])
        model.save_model(str(destination / filename), format="json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("examples", type=Path)
    parser.add_argument("destination", type=Path)
    arguments = parser.parse_args()
    fit(arguments.examples, arguments.destination)
