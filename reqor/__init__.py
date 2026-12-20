"""Training-free ReQOR adapters."""

__all__ = ["ReQOR"]


def __getattr__(name):
    if name == "ReQOR":
        from .api import ReQOR

        return ReQOR
    raise AttributeError(name)
