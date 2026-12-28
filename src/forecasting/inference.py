from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting.features import create_all_features, get_feature_columns
from src.forecasting.models import DemandForecaster
from src.forecasting.train import ModelRegistry
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class DemandPredictor:
    def __init__(self, registry_path: str | Path = "models/registry.json"):
        self.registry = ModelRegistry(registry_path)
        self.model: DemandForecaster | None = None
        self.model_info: dict | None = None
        self._load_current_model()

    def _load_current_model(self) -> None:
        model_info = self.registry.get_current_model()
        if model_info is None:
            raise ValueError("No trained model found in registry. Please train a model first.")

        model_path = Path(model_info["path"])
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        self.model = DemandForecaster.load(model_path)
        self.model_info = model_info
        logger.info("Loaded model", model_id=self.registry.registry["current_model"])

    def predict_future(self, historical_data: pd.DataFrame, horizon: int = 7) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model not loaded")

        predictions = []
        current_data = historical_data.copy()

        feature_columns = get_feature_columns()
        for _ in range(horizon):
            next_date = current_data["date"].max() + pd.Timedelta(days=1)
            next_row = pd.DataFrame({"date": [next_date], "demand": [np.nan]})
            current_data = pd.concat([current_data, next_row], ignore_index=True)
            features = create_all_features(current_data).iloc[[-1]][feature_columns]

            if features.isna().any(axis=None):
                raise ValueError("Not enough historical data to create features")

            prediction = self.model.predict(features)[0]
            predictions.append(prediction)
            current_data.loc[current_data.index[-1], "demand"] = prediction

        return np.array(predictions)

    def get_model_info(self) -> dict:
        if self.model_info is None:
            raise ValueError("Model not loaded")
        return self.model_info

    def get_model_metrics(self) -> dict:
        if self.model_info is None:
            raise ValueError("Model not loaded")
        return self.model_info.get("metrics", {})


def predict_demand(
    historical_data_path: str | Path,
    horizon: int = 7,
    registry_path: str | Path = "models/registry.json",
) -> dict:
    from src.forecasting.data import load_data

    historical_data = load_data(historical_data_path)

    predictor = DemandPredictor(registry_path)

    predictions = predictor.predict_future(historical_data, horizon=horizon)

    model_info = predictor.get_model_info()

    return {
        "predictions": predictions.tolist(),
        "horizon": horizon,
        "model_id": predictor.registry.registry["current_model"],
        "model_type": model_info.get("model_type"),
        "metrics": model_info.get("metrics", {}),
    }


if __name__ == "__main__":
    print("Testing inference system...\n")

    result = predict_demand(historical_data_path="data/raw/demand_data.csv", horizon=14)

    print(f"Forecast horizon: {result['horizon']} days")
    print(f"Model type: {result['model_type']}")
    print("\nModel metrics:")
    for metric, value in result["metrics"].items():
        print(f"  {metric}: {value:.2f}")

    print(f"\nPredictions for next {result['horizon']} days:")
    for i, pred in enumerate(result["predictions"], 1):
        print(f"  Day {i}: {pred:.2f}")

    print(f"\nMean prediction: {np.mean(result['predictions']):.2f}")
    print(f"Std prediction: {np.std(result['predictions']):.2f}")
