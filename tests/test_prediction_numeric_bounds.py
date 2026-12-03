"""Bound numeric inference inputs before conversion to float32 tensors."""
import pytest
from pydantic import ValidationError
from ai_hub.api import PredictRequest


@pytest.mark.parametrize("value", [1e40, -1e40, 1000001.0, float("inf"), float("nan")])
def test_unsafe_prediction_values_rejected(value):
    with pytest.raises(ValidationError):
        PredictRequest(data=[[value]])


def test_prediction_accepts_documented_boundary():
    assert PredictRequest(data=[[-1e6, 1e6, 0.0]]).data == [[-1e6, 1e6, 0.0]]
