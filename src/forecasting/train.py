import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from src.forecasting.data import generate_synthetic_demand, load_data, save_data
from src.forecasting.evaluate import (
    calculate_metrics,
    plot_predictions,
    plot_residuals,
    print_metrics,
)
from src.forecasting.features import create_all_features, get_feature_columns
from src.forecasting.models import DemandForecaster
from src.utils.logging_config import configure_logger, get_logger

logger = get_logger(__name__)


class ModelRegistry:
    """Manages model versions and metadata in a JSON registry file."""

    def __init__(self, registry_path: str | Path = "models/registry.json"):
        """
        Initializes the ModelRegistry.

        Args:
            registry_path (str | Path): Path to the JSON registry file.
        """
        self.registry_path = Path(registry_path)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._load_registry()

    def _load_registry(self) -> None:
        """Loads the registry from the file, or creates a new one."""
        if self.registry_path.exists():
            with open(self.registry_path, "r") as f:
                self.registry = json.load(f)
        else:
            self.registry = {"current_model": None, "models": {}}
            self._save_registry()

    def _save_registry(self) -> None:
        """Saves the current state of the registry to the JSON file."""
        with open(self.registry_path, "w") as f:
            json.dump(self.registry, f, indent=2)

    def register_model(
        self,
        model_id: str,
        model_path: str,
        metrics: Dict[str, float],
        model_type: str = "RandomForest",
    ) -> None:
        """
        Adds a new model and its metadata to the registry.

        Args:
            model_id (str): A unique identifier for the model.
            model_path (str): The file path where the model is saved.
            metrics (Dict[str, float]): The evaluation metrics of the model.
            model_type (str): The type of the model (e.g., 'RandomForest').
        """
        self.registry["models"][model_id] = {
            "created_at": datetime.now().isoformat(),
            "metrics": metrics,
            "model_type": model_type,
            "path": model_path,
        }
        self.registry["current_model"] = model_id
        self._save_registry()
        logger.info("Model registered successfully", model_id=model_id)

    def get_current_model(self) -> Optional[Dict[str, Any]]:
        """
        Retrieves metadata for the currently active model.

        Returns:
            Optional[Dict[str, Any]]: A dictionary with the model's metadata, or None.
        """
        current_model_id = self.registry.get("current_model")
        if current_model_id is None:
            return None
        return self.registry["models"].get(current_model_id)

    def get_all_models(self) -> Dict[str, Any]:
        """
        Retrieves all models from the registry.

        Returns:
            Dict[str, Any]: A dictionary containing all registered models.
        """
        return self.registry["models"]


def train_demand_forecasting_model(
    data_path: Optional[str] = None,
    test_size: float = 0.2,
    n_estimators: int = 100,
    max_depth: int = 20,
    random_state: int = 42,
) -> Tuple[DemandForecaster, Dict[str, float], str]:
    """
    Executes the full model training pipeline.

    This includes data loading/generation, feature engineering, model training,
    evaluation, and registration.

    Args:
        data_path (Optional[str]): Path to the data file. If None, synthetic data is generated.
        test_size (float): The proportion of the dataset to include in the test split.
        n_estimators (int): The number of trees for the RandomForest model.
        max_depth (int): The maximum depth for the RandomForest model.
        random_state (int): Seed for reproducibility.

    Returns:
        Tuple[DemandForecaster, Dict[str, float], str]: A tuple containing the trained model
                                                        instance, its evaluation metrics, and its ID.
    """
    print("=" * 60)
    configure_logger()
    logger.info("Starting Demand Forecasting Model Training")

    # 1. Load or Generate Data
    if data_path is None:
        logger.info("Generating synthetic data...")
        df = generate_synthetic_demand(periods=730, random_seed=random_state)
        save_data(df, "data/raw/demand_data.csv")
    else:
        logger.info(f"Loading data from {data_path}...")
        df = load_data(data_path)
    logger.info("Data loaded", records=len(df))

    # 2. Feature Engineering
    logger.info("Creating features...")
    df = create_all_features(df)
    df = df.dropna()
    logger.info("Feature engineering completed", records=len(df))

    # 3. Data Splitting
    split_idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    logger.info("Data split completed", train_records=len(train_df), test_records=len(test_df))

    feature_cols = get_feature_columns()
    X_train, y_train = train_df[feature_cols], train_df["demand"]
    X_test, y_test = test_df[feature_cols], test_df["demand"]

    # 4. Model Training
    logger.info("Training Random Forest model...")
    model = DemandForecaster(
        n_estimators=n_estimators, max_depth=max_depth, random_state=random_state
    )
    model.fit(X_train, y_train)
    logger.info("Training completed")

    # 5. Model Evaluation
    logger.info("Evaluating on test set...")
    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test.to_numpy(), y_pred)
    # print_metrics(metrics) # We still might want to print metrics to stdout for human readability, but let's log them too.
    logger.info("Model metrics calculated", **metrics)

    logger.info("Top 5 important features")
    # print(model.get_feature_importance().head().to_string(index=False)) # Keeping this as is, or maybe logging as structured data?
    # Let's simple remove the print for now or log it. Structured logging for complex objects like DF string is tricky.
    # logging the top feature names and importance as a dictionary is better.
    top_features = model.get_feature_importance().head().to_dict(orient='records')
    logger.info("Feature importance", top_features=top_features)


    # 6. Model Saving and Registration
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_id = f"model-{timestamp}"
    model_path = f"models/production/{model_id}.joblib"

    logger.info(f"Saving model to {model_path}...")
    model.save(model_path)

    logger.info("Registering model...")
    registry = ModelRegistry()
    registry.register_model(model_id=model_id, model_path=model_path, metrics=metrics)

    # 7. Generate Evaluation Plots
    logger.info("Generating evaluation plots...")
    y_test_numpy = y_test.to_numpy()  # Use .to_numpy() for mypy compatibility
    plot_predictions(
        y_test_numpy,
        y_pred,
        dates=test_df.index,  # Pass the DataFrame index for dates
        save_path="reports/figures/predictions.png",
    )
    plot_residuals(y_test_numpy, y_pred, save_path="reports/figures/residuals.png")

    print("\n" + "=" * 60)
    logger.info("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60 + "\n")

    return model, metrics, model_id


if __name__ == "__main__":
    train_demand_forecasting_model()
