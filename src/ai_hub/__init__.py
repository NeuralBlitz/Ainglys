"""Ainglys public API with lazy imports for lightweight infrastructure modules."""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ml_engine import MLEngine
    from .api import create_app

__version__ = "0.1.0"
__all__ = ["MLEngine", "create_app"]


def __getattr__(name):
    if name == "MLEngine":
        from .ml_engine import MLEngine
        globals()[name] = MLEngine
        return MLEngine
    if name == "create_app":
        from .api import create_app
        globals()[name] = create_app
        return create_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
