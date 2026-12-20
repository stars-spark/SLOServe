"""Unit tests for real-world trace replay (Azure/BurstGPT) arrival and generation."""

from __future__ import annotations

import json
from pathlib import Path

from sloserve.config import (
    ArrivalProcess,
    RequestProfileConfig,
    TokenRangeConfig,
    TraceWorkloadConfig,
    WorkloadConfig,
)
from sloserve.router.models import RequestClass
from sloserve.workload.generator import generate_requests
from sloserve.workload.trace import load_trace_entries


def _write_sample_trace(path: Path) -> None:
    rows = [
        {
            "timestamp_s": 100.0,
            "input_tokens": 120,
            "output_tokens": 40,
            "request_class": "interactive",
        },
        {
            "timestamp_s": 100.5,
            "input_tokens": 1800,
            "output_tokens": 500,
            "request_class": "batch",
        },
        {
            "timestamp_s": 101.5,
            "input_tokens": 256,
            "output_tokens": 80,
            "request_class": "interactive",
        },
        {
            "timestamp_s": 102.0,
            "input_tokens": 5000,
            "output_tokens": 2000,
            "request_class": "batch",
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_load_trace_entries_normalizes_timestamps(tmp_path: Path) -> None:
    trace_file = tmp_path / "sample.jsonl"
    _write_sample_trace(trace_file)
    entries = load_trace_entries(trace_file)
    assert len(entries) == 4
    assert [e.timestamp_s for e in entries] == [0.0, 0.5, 1.5, 2.0]
    assert entries[0].request_class is RequestClass.INTERACTIVE
    assert entries[1].request_class is RequestClass.BATCH


def test_generate_trace_requests_scales_rate_clamps_tokens_and_assigns_prefix(
    tmp_path: Path,
) -> None:
    trace_file = tmp_path / "sample.jsonl"
    _write_sample_trace(trace_file)

    profile_i = RequestProfileConfig(
        input_tokens=TokenRangeConfig(minimum=16, maximum=1024),
        output_tokens=TokenRangeConfig(minimum=16, maximum=256),
        ttft_slo_ms=1500.0,
        end_to_end_slo_ms=10000.0,
    )
    profile_b = RequestProfileConfig(
        input_tokens=TokenRangeConfig(minimum=64, maximum=4096),
        output_tokens=TokenRangeConfig(minimum=64, maximum=1024),
        ttft_slo_ms=10000.0,
        end_to_end_slo_ms=120000.0,
    )
    workload = WorkloadConfig(
        arrival_process=ArrivalProcess.TRACE,
        request_rate_rps=2.0,
        total_requests=3,
        interactive_fraction=0.5,
        random_seed=42,
        warmup_requests=1,
        repetitions=1,
        interactive=profile_i,
        batch=profile_b,
        trace=TraceWorkloadConfig(
            trace_path=trace_file,
            rate_scale=2.0,
            max_input_tokens=3072,
            max_output_tokens=1024,
            force_exact_output_tokens=True,
            prefix_pool_size=4,
            prefix_reuse_probability=1.0,
        ),
    )

    envelopes = generate_requests(workload)
    assert len(envelopes) == 4
    assert [e.arrival_time_s for e in envelopes] == [0.0, 0.25, 0.75, 1.0]
    # 4th entry exceeds max_input_tokens=3072 and max_output_tokens=1024 -> clamped
    assert envelopes[3].input_tokens == 3072
    assert envelopes[3].max_output_tokens == 1024
    assert all(e.prefix_id is not None and e.prefix_id.startswith("prefix-") for e in envelopes)
    assert all(e.force_exact_output_tokens for e in envelopes)
