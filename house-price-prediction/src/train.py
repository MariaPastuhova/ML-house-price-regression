"""Обучение ансамбля для прогноза стоимости недвижимости.

Скрипт воспроизводит улучшенную модель из Project_Transcaucasia.ipynb и
сохраняет единый Pipeline: feature engineering и модель не расходятся
между обучением, проверкой и REST API.
"""

import argparse
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from src.features import HousingFeatureTransformer, RAW_FEATURE_COLUMNS
from src.utils import load_config, load_dataset, setup_logging


logger = logging.getLogger(__name__)


def build_xgboost_model(random_state: int) -> XGBRegressor:
    """Создаёт XGBoost с параметрами из основного ноутбука."""
    return XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.025,
        min_child_weight=10,
        subsample=0.70,
        colsample_bytree=0.75,
        reg_lambda=3.0,
        reg_alpha=0.05,
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        n_jobs=-1,
        random_state=random_state,
        verbosity=0,
    )


def build_model(random_state: int, weights: list[float]) -> VotingRegressor:
    """Создаёт ансамбль, используемый в Project_Transcaucasia.ipynb."""
    boosting_params = dict(
        max_iter=400,
        learning_rate=0.06,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        random_state=random_state,
    )

    return VotingRegressor(
        estimators=[
            (
                "poisson_loss",
                HistGradientBoostingRegressor(
                    loss="poisson", **boosting_params
                ),
            ),
            (
                "squared_loss",
                HistGradientBoostingRegressor(
                    loss="squared_error", **boosting_params
                ),
            ),
            (
                "log_target",
                TransformedTargetRegressor(
                    regressor=HistGradientBoostingRegressor(
                        loss="squared_error", **boosting_params
                    ),
                    func=np.log1p,
                    inverse_func=np.expm1,
                ),
            ),
            ("xgboost", build_xgboost_model(random_state)),
        ],
        weights=weights,
    )


def train(config: dict) -> None:
    """Обучает ансамбль на локальном датасете и сохраняет Pipeline."""
    random_state = config["data"]["random_state"]
    test_size = config["data"]["test_size"]
    weights = config["model"]["params"]["weights"]
    model_path = Path(config["paths"]["model"])
    features_path = Path(config["paths"]["features"])

    if len(weights) != 4:
        raise ValueError("Для ансамбля необходимо указать четыре веса")

    logger.info("Загрузка данных...")
    df = load_dataset(config)
    required_columns = set(RAW_FEATURE_COLUMNS) | {"price"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"В датасете отсутствуют обязательные столбцы: {sorted(missing_columns)}"
        )

    X = df.loc[:, RAW_FEATURE_COLUMNS]
    y = df["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )
    logger.info("Train: %s, Test: %s", X_train.shape, X_test.shape)

    model = Pipeline(
        [
            ("features", HousingFeatureTransformer()),
            ("model", build_model(random_state, weights)),
        ]
    )
    logger.info("Обучение ансамбля...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred)
    logger.info("MAE: %s", f"{mae:,.2f}")
    logger.info("RMSE: %s", f"{rmse:,.2f}")
    logger.info("R2: %.4f", r2)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(list(RAW_FEATURE_COLUMNS), features_path)
    logger.info("Модель сохранена: %s", model_path)
    logger.info("Признаки сохранены: %s", features_path)


def main() -> None:
    """Точка входа для CLI."""
    parser = argparse.ArgumentParser(description="Обучение регрессионной модели")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Путь к файлу конфигурации",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config.get("logging", {}))
    train(config)


if __name__ == "__main__":
    main()
