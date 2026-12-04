"""
Загрузка модели и выполнение предсказания.

Модель: сохранённый pipeline с feature engineering и ансамблем
Файлы: model.pkl, model_features.pkl
"""

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import RAW_FEATURE_COLUMNS, HousingFeatureTransformer
from src.utils import load_config

logger = logging.getLogger(__name__)


class Predictor:
    """
    Загрузчик и обёртка для модели регрессии.

    Пример использования:
        predictor = Predictor()
        predictor.load()
        price = predictor.predict({"sqft_living": 2000, ...})
    """

    def __init__(self, config_path: str = "config.yaml"):
        config = load_config(config_path)
        self.model_path = Path(config["paths"]["model"])
        self.features_path = Path(config["paths"]["features"])
        self._model = None
        self._features: list[str] = []

    def load(self) -> None:
        """Загружает модель и список признаков из joblib-файлов."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Модель не найдена: {self.model_path}")
        self._model = joblib.load(self.model_path)
        if self.features_path.exists():
            saved_features = joblib.load(self.features_path)
            if set(saved_features) != set(RAW_FEATURE_COLUMNS):
                logger.warning(
                    "Список признаков в %s устарел; используется актуальный контракт API.",
                    self.features_path.name,
                )
        self._features = list(RAW_FEATURE_COLUMNS)

        logger.info(
            "Модель загружена: %s (%d признаков)",
            self.model_path.name,
            len(self._features),
        )

    @property
    def is_loaded(self) -> bool:
        """Проверяет, загружена ли модель."""
        return self._model is not None

    @property
    def features(self) -> list[str]:
        """Возвращает список признаков модели."""
        return list(self._features)

    def predict(self, data: dict[str, float]) -> float:
        """
        Выполняет предсказание для одного объекта.

        Параметры
        ----------
        data : dict
            Словарь вида {'feature_name': value, ...}.
            Должен содержать все признаки, на которых обучалась модель.

        Возвращает
        ----------
        float
            Предсказанная цена.
        """
        if self._model is None:
            raise RuntimeError(
                "Модель не загружена. Вызовите load() перед predict()."
            )

        missing = set(self._features) - set(data.keys())
        if missing:
            raise ValueError(f"Отсутствуют признаки: {missing}")

        X = pd.DataFrame([data], columns=self._features)
        if "features" not in getattr(self._model, "named_steps", {}):
            X = HousingFeatureTransformer().transform(X)
        pred = self._model.predict(X)
        return float(pred[0])

    def predict_batch(self, records: list[dict[str, float]]) -> list[float]:
        """
        Выполняет предсказание для нескольких объектов.

        Параметры
        ----------
        records : list[dict]
            Список словарей с признаками.

        Возвращает
        ----------
        list[float]
            Список предсказанных цен.
        """
        if self._model is None:
            raise RuntimeError(
                "Модель не загружена. Вызовите load() перед predict()."
            )

        X = pd.DataFrame(records, columns=self._features)
        if "features" not in getattr(self._model, "named_steps", {}):
            X = HousingFeatureTransformer().transform(X)
        preds = self._model.predict(X)
        return [float(p) for p in preds]


# Глобальный экземпляр для использования в API
predictor = Predictor()
