#!/usr/bin/env python3
"""Prepare Azure LLM Inference Trace or BurstGPT CSV into SLOServe trace JSONL."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path


def _parse_timestamp_s(raw: str) -> float:
    text = raw.strip()
    try:
        return float(text)
    except ValueError:
        iso = text.replace("Z", "+00:00")
        return datetime.fromisoformat(iso).timestamp()


def prepare_trace(
    *,
    input_csv: Path,
    output_jsonl: Path,
    limit: int,
    offset: int,
    max_input_tokens: int,
    max_output_tokens: int,
    interactive_max_input: int,
    interactive_max_output: int,
) -> int:
    """Convert Azure/BurstGPT CSV rows into standardized trace JSONL."""
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    with input_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"empty CSV header in {input_csv}")
        fields = {name.strip().lower(): name for name in reader.fieldnames}

        ts_col = fields.get("timestamp") or fields.get("time") or fields.get("timestamp_s")
        in_col = (
            fields.get("contexttokens")
            or fields.get("request tokens")
            or fields.get("input_tokens")
            or fields.get("prompt_tokens")
        )
        out_col = (
            fields.get("generatedtokens")
            or fields.get("response tokens")
            or fields.get("output_tokens")
            or fields.get("completion_tokens")
        )
        if not (ts_col and in_col and out_col):
            raise ValueError(f"unrecognized trace columns in {input_csv}: {reader.fieldnames}")

        skipped = 0
        for raw_row in reader:
            input_tokens = int(float(raw_row[in_col]))
            output_tokens = int(float(raw_row[out_col]))
            if input_tokens < 1 or output_tokens < 1:
                continue
            if input_tokens > max_input_tokens or output_tokens > max_output_tokens:
                continue
            if skipped < offset:
                skipped += 1
                continue
            ts_s = _parse_timestamp_s(raw_row[ts_col])
            request_class = (
                "interactive"
                if (
                    input_tokens <= interactive_max_input
                    and output_tokens <= interactive_max_output
                )
                else "batch"
            )
            rows.append(
                {
                    "timestamp_s": ts_s,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "request_class": request_class,
                }
            )
            if len(rows) >= limit:
                break

    if not rows:
        raise ValueError(f"no valid rows extracted from {input_csv}")

    base_ts = float(rows[0]["timestamp_s"])
    with output_jsonl.open("w", encoding="utf-8") as handle:
        for row in rows:
            row["timestamp_s"] = round(max(0.0, float(row["timestamp_s"]) - base_ts), 6)
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Raw Azure/BurstGPT CSV")
    parser.add_argument("--output", type=Path, required=True, help="Output trace JSONL")
    parser.add_argument("--limit", type=int, default=400, help="Number of requests to extract")
    parser.add_argument("--offset", type=int, default=0, help="Valid rows to skip before slicing")
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--max-output-tokens", type=int, default=1024)
    parser.add_argument("--interactive-max-input", type=int, default=1024)
    parser.add_argument("--interactive-max-output", type=int, default=256)
    args = parser.parse_args()

    count = prepare_trace(
        input_csv=args.input,
        output_jsonl=args.output,
        limit=args.limit,
        offset=args.offset,
        max_input_tokens=args.max_input_tokens,
        max_output_tokens=args.max_output_tokens,
        interactive_max_input=args.interactive_max_input,
        interactive_max_output=args.interactive_max_output,
    )
    print(f"Wrote {count} trace entries to {args.output}")


if __name__ == "__main__":
    main()
