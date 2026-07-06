"""Pickle-free serialization for index metadata (issue #26).

Opening an untrusted ``.db`` file must never execute code, so nothing in the
read path deserializes ``pickle``. Metadata is stored as either:

* UTF-8 JSON (``dumps_json`` / ``loads_json``) for scalars, dicts and lists, or
* a small type-tagged envelope of raw numpy bytes
  (``dumps_ndarray`` / ``loads_ndarray``) for arrays -- a JSON header line
  (``{"dtype": ..., "shape": [...]}``) followed by ``\\n`` and the raw buffer.

Every call site knows which encoding it wrote, so it calls the matching loader.
Decode helpers refuse anything that is not one of these two shapes and raise a
clear error, so a legacy pickled blob (or arbitrary attacker bytes) is never
fed to ``pickle.loads``.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

# Versions of the on-disk metadata encoding. Bump on any breaking change; old
# files written by a different major version are rejected with a clear message
# rather than silently misread (issue #28).
META_FORMAT_VERSION = 1


def dumps_json(value: Any) -> bytes:
    """Encode a JSON-serializable value (scalar/dict/list) as UTF-8 bytes."""
    return json.dumps(value).encode("utf-8")


def loads_json(blob: bytes | None) -> Any:
    """Decode a JSON value written by :func:`dumps_json`.

    Refuses anything that does not parse as JSON, so a pickled or arbitrary blob
    raises a clear error instead of being executed.
    """
    if blob is None:
        raise ValueError("missing metadata value")
    try:
        text = blob.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(
            "metadata value is not valid JSON (legacy pickled index? re-fit "
            "the index with the current library version)"
        ) from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "metadata value is not valid JSON (legacy pickled index? re-fit "
            "the index with the current library version)"
        ) from exc


def dumps_ndarray(arr: np.ndarray) -> bytes:
    """Encode a numpy array as a JSON header + raw bytes (no pickle)."""
    arr = np.ascontiguousarray(arr)
    header = json.dumps({"dtype": str(arr.dtype), "shape": list(arr.shape)})
    return header.encode("utf-8") + b"\n" + arr.tobytes()


def loads_ndarray(blob: bytes | None) -> np.ndarray:
    """Decode an array written by :func:`dumps_ndarray`.

    The header is the bytes up to the first ``\\n`` and must be a JSON object
    carrying ``dtype`` and ``shape``; the remainder is the raw buffer. Anything
    else (a pickled blob, a truncated value) raises a clear error.
    """
    if blob is None:
        raise ValueError("missing metadata value")
    header, sep, body = blob.partition(b"\n")
    if not sep:
        raise ValueError(
            "array metadata is malformed (no header delimiter; legacy pickled "
            "index? re-fit the index with the current library version)"
        )
    try:
        meta = json.loads(header.decode("utf-8"))
        dtype = np.dtype(meta["dtype"])
        shape = tuple(meta["shape"])
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError(
            "array metadata header is not valid (legacy pickled index? re-fit "
            "the index with the current library version)"
        ) from exc
    return np.frombuffer(body, dtype=dtype).reshape(shape).copy()
