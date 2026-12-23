import pytest
from ai_hub.data_pipeline import TransformStage

def test_scalar_result_does_not_retain_previous_record_count():
    stage=TransformStage(lambda value:value)
    stage.run([1,2,3])
    assert stage.records_processed==3
    assert stage.run(4)==4
    assert stage.records_processed==0
    assert stage.execution_time_ms>=0

def test_failure_resets_old_record_count():
    def transform(value):
        if value is None:
            raise ValueError("failed")
        return value
    stage=TransformStage(transform)
    stage.run([1,2])
    with pytest.raises(ValueError):
        stage.run(None)
    assert stage.records_processed==0
    assert stage.execution_time_ms>=0
