"""Standardized real-world LLM trace loader (Azure LLM Trace / BurstGPT)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from sloserve.router.models import RequestClass


@dataclass(frozen=True, slots=True)
class TraceEntry:
    """One normalized request entry loaded from a prepared trace JSONL file."""

    timestamp_s: float
    input_tokens: int
    output_tokens: int
    request_class: RequestClass | None = None
    prefix_id: str | None = None

    def __post_init__(self) -> None:
        if self.timestamp_s < 0.0:
            raise ValueError("trace timestamp_s must be non-negative")
        if self.input_tokens < 1:
            raise ValueError("trace input_tokens must be positive")
        if self.output_tokens < 1:
            raise ValueError("trace output_tokens must be positive")


def load_trace_entries(path: str | Path) -> tuple[TraceEntry, ...]:
    """Load and validate prepared trace entries from a JSONL file."""
    trace_path = Path(path)
    entries: list[TraceEntry] = []
    with trace_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"trace line {line_number} must be a JSON object")
            raw_class = payload.get("request_class")
            request_class = RequestClass(raw_class) if raw_class is not None else None
            prefix_id = payload.get("prefix_id")
            if prefix_id is not None and not isinstance(prefix_id, str):
                raise ValueError(f"trace line {line_number} prefix_id must be a string or null")
            entries.append(
                TraceEntry(
                    timestamp_s=float(payload["timestamp_s"]),
                    input_tokens=int(payload["input_tokens"]),
                    output_tokens=int(payload["output_tokens"]),
                    request_class=request_class,
                    prefix_id=prefix_id,
                )
            )
    if not entries:
        raise ValueError(f"trace file {trace_path} contains no entries")
    base_ts = entries[0].timestamp_s
    normalized: list[TraceEntry] = []
    prev_ts = 0.0
    for entry in entries:
        rel_ts = max(prev_ts, entry.timestamp_s - base_ts)
        prev_ts = rel_ts
        normalized.append(
            TraceEntry(
                timestamp_s=rel_ts,
                input_tokens=entry.input_tokens,
                output_tokens=entry.output_tokens,
                request_class=entry.request_class,
                prefix_id=entry.prefix_id,
            )
        )
    return tuple(normalized)
