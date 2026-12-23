import pytest
from ai_hub.data_pipeline import DataPipeline,TransformStage

def increment(batch):
    return [x+1 for x in batch]

@pytest.mark.parametrize("processes",[False,True])
def test_parallel_batches_use_independent_stage_state(processes):
    pipeline=DataPipeline()
    stage=TransformStage(increment)
    pipeline.add_stage(stage)
    assert pipeline.execute_parallel([[1,2],[3,4]],num_workers=2,use_processes=processes)==[[2,3],[4,5]]
    assert stage.records_processed==0

def test_invalid_parallel_worker_count_rejected():
    with pytest.raises(ValueError):
        DataPipeline().execute_parallel([[1]],num_workers=0)
