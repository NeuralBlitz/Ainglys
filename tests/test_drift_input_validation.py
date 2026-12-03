import numpy as np
import pandas as pd
import pytest
from ai_hub.monitoring import DataDriftDetector


@pytest.mark.parametrize("bad", [[], [float("nan")], [float("inf")], [[1,2]]])
def test_invalid_numeric_samples_are_not_reported_as_no_drift(bad):
    with pytest.raises(ValueError):
        DataDriftDetector().detect_numeric_drift(np.asarray(bad), np.array([1.,2.]))


def test_dataframe_schema_mismatch_is_not_reported_as_no_drift():
    detector = DataDriftDetector()
    with pytest.raises(ValueError):
        detector.detect_dataframe_drift(pd.DataFrame({"a":[1,2]}), pd.DataFrame({"b":[1,2]}))


def test_valid_identical_numeric_sample():
    values = np.arange(10.)
    result = DataDriftDetector().detect_numeric_drift(values, values)
    assert result["has_drift"] == False
    assert result["p_value"] == 1.0
