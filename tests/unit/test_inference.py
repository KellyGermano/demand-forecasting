from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.forecasting.inference import DemandPredictor


def test_forecast_uses_next_dates_and_feeds_predictions_back(tmp_path, sample_data):
    model = Mock()
    model.predict.side_effect = [np.array([201.0]), np.array([202.0])]
    registry = tmp_path / "registry.json"
    registry.write_text('{"current_model": "demo", "models": {"demo": {"path": "unused"}}}')
    with patch.object(DemandPredictor, "_load_current_model"):
        predictor = DemandPredictor(registry)
    predictor.model = model

    np.testing.assert_array_equal(predictor.predict_future(sample_data, 2), [201.0, 202.0])
    first, second = [call.args[0].iloc[0] for call in model.predict.call_args_list]
    tomorrow = sample_data["date"].iloc[-1] + pd.Timedelta(days=1)
    assert first["day_of_week"] == tomorrow.day_of_week
    assert first["lag_1"] == sample_data["demand"].iloc[-1]
    assert second["day_of_week"] == (tomorrow + pd.Timedelta(days=1)).day_of_week
    assert second["lag_1"] == 201.0
