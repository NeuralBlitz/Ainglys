import pandas as pd
import pytest
from ai_hub.data_pipeline import DataValidator

def test_invalid_rows_counted_once_not_per_missing_cell():
    df=pd.DataFrame({"a":[1,None,None,1],"b":[2,None,3,2]})
    report=DataValidator().validate_dataframe(df)
    assert report.total_records==4
    assert report.valid_records==1
    assert report.duplicates==1
    assert report.missing_values=={"a":2,"b":1}

def test_schema_violation_does_not_report_valid_records():
    assert DataValidator({"missing":"int64"}).validate_dataframe(pd.DataFrame({"a":[1]})).valid_records==0

def test_duplicate_labels_rejected():
    with pytest.raises(ValueError):
        DataValidator().validate_dataframe(pd.DataFrame([[1,2]],columns=["a","a"]))
