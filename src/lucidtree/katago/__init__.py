"""
KataGo as an external analysis engine.

LucidTree does not bundle KataGo: it runs a locally installed `katago` binary
in its JSON analysis mode (`katago analysis`) as a long-lived subprocess, and
translates LucidTree analysis requests to KataGo queries and back. A request
selects it with `params.model == "katago"` (:data:`KATAGO_MODEL_NAME`).
"""

from lucidtree.katago.engine import (
    KATAGO_MODEL_NAME,
    KataGoError,
    KataGoUnavailableError,
    katago_status,
)

__all__ = [
    "KATAGO_MODEL_NAME",
    "KataGoError",
    "KataGoUnavailableError",
    "katago_status",
]
