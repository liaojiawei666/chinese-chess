from collections.abc import Mapping, Sequence
from typing import Any

def replay_positions(
    cases: Sequence[Mapping[str, Any]],
    supervised: bool = False,
) -> bytes: ...
