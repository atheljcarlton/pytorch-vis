"""Bounded trace cache and streaming JSON without building a second complete string."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Iterator
from typing import Any
from uuid import uuid4


def json_chunks(obj: Any, size: int = 65536) -> Iterator[bytes]:
    """Yield at most size bytes per chunk. Concatenate chunks to obtain one JSON value."""
    if size < 1:
        raise ValueError("Expected a positive chunk size")
    buf = bytearray()
    for piece in json.JSONEncoder(allow_nan=False, separators=(",", ":")).iterencode(obj):
        buf.extend(piece.encode())
        while len(buf) >= size:
            yield bytes(buf[:size])
            del buf[:size]
    if buf:
        yield bytes(buf)


class TraceCache:
    """Keep independent immutable observations, never re-execute the user's code for a slice."""

    def __init__(self, capacity: int = 2) -> None:
        self.capacity = capacity
        self.runs: OrderedDict[str, tuple[dict, dict]] = OrderedDict()

    def store(self, trace: dict, details: dict) -> None:
        key = uuid4().hex
        trace["run_id"] = key
        self.runs[key] = trace, details
        while len(self.runs) > self.capacity:
            self.runs.popitem(last=False)
