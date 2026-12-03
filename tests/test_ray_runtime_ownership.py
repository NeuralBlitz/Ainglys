from ai_hub import distributed as module

class FakeRay:
    def __init__(self,initialized):
        self.initialized=initialized
        self.starts=0
        self.stops=0
    def is_initialized(self):
        return self.initialized
    def init(self,**kwargs):
        self.starts+=1
        self.initialized=True
    def shutdown(self):
        self.stops+=1
        self.initialized=False

def test_borrowed_runtime_is_not_shutdown(monkeypatch):
    ray=FakeRay(True)
    monkeypatch.setattr(module,"ray",ray,raising=False)
    monkeypatch.setattr(module,"RAY_AVAILABLE",True)
    trainer=module.DistributedTrainer()
    trainer.shutdown()
    assert ray.initialized and ray.stops==0

def test_owned_runtime_is_shutdown_once(monkeypatch):
    ray=FakeRay(False)
    monkeypatch.setattr(module,"ray",ray,raising=False)
    monkeypatch.setattr(module,"RAY_AVAILABLE",True)
    trainer=module.DistributedTrainer()
    trainer.shutdown()
    trainer.shutdown()
    assert ray.starts==ray.stops==1
