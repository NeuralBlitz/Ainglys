import asyncio
import pytest
from ai_hub.async_api import TrainingJobManager

def test_completed_task_cannot_be_cancelled():
    async def run():
        manager=TrainingJobManager()
        job=manager.create_job({},1)
        task=asyncio.create_task(asyncio.sleep(0))
        await task
        manager.active_jobs[job]=task
        manager.jobs[job].status="completed"
        assert not manager.cancel_job(job)
        assert manager.get_job(job).status=="completed"
    asyncio.run(run())

def test_invalid_epoch_count_rejected():
    with pytest.raises(ValueError):
        TrainingJobManager().create_job({},0)
