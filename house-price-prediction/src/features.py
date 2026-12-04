"""Общее преобразование сырых признаков для обучения и инференса."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


RAW_FEATURE_COLUMNS = [
    "date",
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
    "waterfront", "view", "condition", "grade", "sqft_above",
    "sqft_basement", "yr_built", "yr_renovated", "zipcode", "lat",
    "long", "sqft_living15", "sqft_lot15",
]

ENGINEERED_FEATURE_COLUMNS = [
    column for column in RAW_FEATURE_COLUMNS if column != "date"
] + [
    "sale_year", "sale_month", "sale_quarter", "sale_dayofyear",
    "house_age", "was_renovated", "years_since_renovation",
    "sqft_per_bedroom", "bathrooms_per_bedroom", "grade_sqft_interaction",
    "condition_age_interaction", "living_lot_ratio", "basement_ratio",
    "distance_to_seattle_km",
]


class HousingFeatureTransformer(BaseEstimator, TransformerMixin):
    """Добавляет признаки из даты, площадей, возраста и географии."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        result = pd.DataFrame(X).copy()
        if "date" not in result.columns:
            raise ValueError("Отсутствует признак date")

        sale_date = pd.to_datetime(
            result["date"], format="%Y%m%dT%H%M%S", errors="coerce"
        )
        if sale_date.isna().any():
            raise ValueError(
                "Признак date должен иметь формат YYYYMMDDTHHMMSS"
            )

        result["sale_year"] = sale_date.dt.year
        result["sale_month"] = sale_date.dt.month
        result["sale_quarter"] = sale_date.dt.quarter
        result["sale_dayofyear"] = sale_date.dt.dayofyear
        result["house_age"] = (
            result["sale_year"] - result["yr_built"]
        ).clip(lower=0)
        result["was_renovated"] = (result["yr_renovated"] > 0).astype(int)
        result["years_since_renovation"] = np.where(
            result["was_renovated"].eq(1),
            (result["sale_year"] - result["yr_renovated"]).clip(lower=0),
            result["house_age"],
        )

        safe_bedrooms = result["bedrooms"].clip(lower=1)
        safe_living = result["sqft_living"].clip(lower=1)
        safe_lot = result["sqft_lot"].clip(lower=1)
        result["sqft_per_bedroom"] = result["sqft_living"] / safe_bedrooms
        result["bathrooms_per_bedroom"] = result["bathrooms"] / safe_bedrooms
        result["grade_sqft_interaction"] = (
            result["grade"] * result["sqft_living"]
        )
        result["condition_age_interaction"] = (
            result["condition"] * result["house_age"]
        )
        result["living_lot_ratio"] = result["sqft_living"] / safe_lot
        result["basement_ratio"] = result["sqft_basement"] / safe_living

        seattle_lat, seattle_long = 47.6062, -122.3321
        lat_km = (result["lat"] - seattle_lat) * 111.0
        long_km = (
            (result["long"] - seattle_long)
            * 111.0
            * np.cos(np.radians(seattle_lat))
        )
        result["distance_to_seattle_km"] = np.sqrt(lat_km**2 + long_km**2)

        return result.reindex(columns=ENGINEERED_FEATURE_COLUMNS)
