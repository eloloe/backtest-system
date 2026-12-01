"""Chunk manifest, atomic Parquet writes, and resume.

The job id is a hash of the logical config and the price fingerprint.
Chunk boundaries are written once. A later session with less free memory
reuses those boundaries and only shrinks the in-memory batch. A chunk
counts as done when its Parquet is in place and the ``.ok`` marker was
written afterwards. A crash between the two leaves the chunk to be redone.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from backtest_system.search.backend import Backend


class JobConflict(RuntimeError):
    """The output directory already holds a different search."""


@dataclass(frozen=True)
class Chunk:
    id: str
    family: str
    symbol: str
    fold_id: int
    param_start: int
    param_end: int
    train_start: str
    train_end: str
    warmup_bars: int

    @property
    def n_rows(self) -> int:
        return int(self.param_end) - int(self.param_start)

    def as_dict(self) -> dict:
        return asdict(self)


def logical_payload(config: dict, fingerprint: str) -> dict:
    """Identity of a search. Paths and chunk width are not part of it."""
    body = dict(config)
    body.pop("rows_per_chunk", None)
    body["fingerprint"] = fingerprint
    return body


def job_id(config: dict, fingerprint: str) -> str:
    encoded = json.dumps(logical_payload(config, fingerprint), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()[:20]


def choose_chunk_rows(backend: Backend, mode: str) -> int:
    """Parquet chunk width. CPU uses a fixed width; a GPU sizes it from free VRAM."""
    if mode == "quick":
        return 100_000
    free = backend.free_bytes()
    if free is None:
        return 8_192
    rows = int(free * 0.35 / 4_096)
    return int(min(524_288, max(8_192, rows)))


def internal_batch_size(n_params: int, backend: Backend) -> int:
    """How many parameter rows to have resident at once."""
    if n_params <= 1:
        return max(n_params, 1)
    free = backend.free_bytes()
    if free is None:
        return min(n_params, 8_192)
    rows = max(1, int(free * 0.40 / 4_096))
    return max(1, min(n_params, rows))


def ensure_job(directory: Path, config: dict, fingerprint: str, chunks: list[Chunk], device: dict) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "chunks").mkdir(exist_ok=True)
    path = directory / "manifest.json"
    identity = job_id(config, fingerprint)
    if path.exists():
        existing = json.loads(path.read_text())
        if existing.get("job_id") != identity:
            raise JobConflict(
                f"{directory} belongs to job {existing.get('job_id')}, not {identity}. "
                "Use a fresh output directory."
            )
        return existing
    payload = {
        "job_id": identity,
        "logical": logical_payload(config, fingerprint),
        "fingerprint": fingerprint,
        "device": device,
        "chunks": [chunk.as_dict() for chunk in chunks],
    }
    _atomic_json(path, payload)
    return payload


def load_chunks(manifest: dict) -> list[Chunk]:
    return [Chunk(**row) for row in manifest["chunks"]]


def is_complete(directory: Path, chunk: Chunk, identity: str) -> bool:
    parquet = chunk_path(directory, chunk)
    marker = ok_path(directory, chunk)
    if not parquet.exists() or not marker.exists():
        return False
    try:
        meta = json.loads(marker.read_text())
    except json.JSONDecodeError:
        return False
    return (
        meta.get("job_id") == identity
        and int(meta.get("rows", -1)) == chunk.n_rows
        and int(meta.get("param_start", -1)) == chunk.param_start
        and int(meta.get("param_end", -2)) == chunk.param_end
    )


def write_chunk(directory: Path, chunk: Chunk, identity: str, frame: pd.DataFrame) -> None:
    if len(frame) != chunk.n_rows:
        raise ValueError(f"{chunk.id} wrote {len(frame)} rows, expected {chunk.n_rows}")
    path = chunk_path(directory, chunk)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    _atomic_json(
        ok_path(directory, chunk),
        {
            "job_id": identity,
            "rows": int(len(frame)),
            "param_start": chunk.param_start,
            "param_end": chunk.param_end,
        },
    )


def read_results(directory: Path, chunks: list[Chunk], identity: str) -> pd.DataFrame:
    frames = []
    for chunk in chunks:
        if not is_complete(directory, chunk, identity):
            raise FileNotFoundError(f"chunk {chunk.id} is not complete")
        frames.append(pd.read_parquet(chunk_path(directory, chunk)))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def chunk_path(directory: Path, chunk: Chunk) -> Path:
    safe = chunk.id.replace("/", "_")
    return directory / "chunks" / f"{safe}.parquet"


def ok_path(directory: Path, chunk: Chunk) -> Path:
    return chunk_path(directory, chunk).with_suffix(".ok")


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    os.replace(tmp, path)
