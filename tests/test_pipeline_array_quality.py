import numpy as np
import pandas as pd
from ai_hub.data_pipeline import DataPipeline,DataValidator

def test_array_quality_avoids_ambiguous_truth_value():
    report=DataPipeline().validate(np.array([[1.,2.],[3.,4.]]))
    assert report.total_records==report.valid_records==2

def test_aggregated_schema_violations_are_retained():
    pipeline=DataPipeline()
    pipeline.validator=DataValidator({"required":"int64"})
    pipeline.validate(pd.DataFrame({"a":[1]}))
    assert pipeline.get_quality_report().schema_violations==["Missing column: required"]
