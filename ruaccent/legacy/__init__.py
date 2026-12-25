"""Legacy RUAccent 1.6 engine, preserved unchanged for backward-compatible 1.x model output."""


def __getattr__(name):
    if name == "LegacyRUAccent":
        from .ruaccent import RUAccent
        return RUAccent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
