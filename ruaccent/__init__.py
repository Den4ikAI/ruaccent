"""Russian accentizer: ё restoration and stress marks.

v2 ships two engines in one package — the new one (ruaccent.v2) and 1.6 unchanged (ruaccent.legacy) so that models
released earlier keep producing exactly their old output. RUAccent picks between them by model name.
"""

__version__ = "2.0.0"

from .api import RUAccent  # noqa: F401
