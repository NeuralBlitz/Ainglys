import logging
from logging.handlers import RotatingFileHandler
from ai_hub import logger as module

def test_file_logging_is_rotated_and_idempotent(tmp_path,monkeypatch):
    name="ainglys-test-rotation"
    target=tmp_path/"run.log"
    values={"logging.file":str(target),"logging.level":"DEBUG","logging.format":"%(message)s"}
    monkeypatch.setattr(module.config,"get",lambda k,d=None:values.get(k,d))
    log=logging.getLogger(name)
    previous=log.propagate
    log.propagate=False
    try:
        assert module.setup_logger(name) is log
        assert module.setup_logger(name) is log
        files=[h for h in log.handlers if isinstance(h,RotatingFileHandler)]
        assert len(files)==1 and files[0].maxBytes==5*1024*1024 and files[0].backupCount==3
    finally:
        for h in log.handlers[:]:
            log.removeHandler(h)
            h.close()
        log.propagate=previous
