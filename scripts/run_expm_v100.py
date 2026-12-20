#!/usr/bin/env python3
"""Run ExpM: single-V100S Qwen2.5-7B-Instruct + Azure Conv Trace policy comparison."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import httpx

from sloserve.config import (
    AdmissionControlConfig,
    ArrivalProcess,
    BackendConfig,
    ClipSource,
    ExperimentConfig,
    MetricsConfig,
    RequestProfileConfig,
    RouterConfig,
    SchedulerPolicyName,
    ServerConfig,
    SloAwareConfig,
    TokenRangeConfig,
    TorchDtype,
    TraceWorkloadConfig,
    WorkloadConfig,
)
from sloserve.experiments.benchmark import run_benchmark
from sloserve.workload.http_backend import HttpStreamingBackend


def _build_config(
    *,
    policy: SchedulerPolicyName,
    clip_max_tokens: int | None,
    trace_path: Path,
    rate_scale: float,
    total_requests: int,
    warmup_requests: int,
    repetitions: int,
    max_in_flight: int,
    output_dir: Path,
) -> ExperimentConfig:
    admission = (
        AdmissionControlConfig(
            clip_enabled=True,
            clip_max_tokens=clip_max_tokens,
            clip_source=ClipSource.ADVERTISED,
        )
        if clip_max_tokens is not None
        else AdmissionControlConfig()
    )
    return ExperimentConfig(
        backend=BackendConfig(
            base_url="http://127.0.0.1:8000/v1",
            model="Qwen/Qwen2.5-7B-Instruct",
            model_revision="a09a35458c702b33eeacc393d103063234e8bc28",
            tokenizer_revision="a09a35458c702b33eeacc393d103063234e8bc28",
            request_timeout_s=120.0,
        ),
        server=ServerConfig(
            host="127.0.0.1",
            port=8000,
            gpu_memory_utilization=0.88,
            max_model_len=4096,
            max_num_seqs=32,
            enable_prefix_caching=True,
            dtype=TorchDtype.FLOAT16,
            enforce_eager=True,
        ),
        router=RouterConfig(
            policy=policy,
            listen_host="127.0.0.1",
            listen_port=8080,
            max_in_flight=max_in_flight,
            queue_capacity=256,
        ),
        admission=admission,
        slo_aware=SloAwareConfig(
            input_token_seconds=0.0004,
            output_token_seconds=0.025,
            cost_weight=0.2,
            slack_weight=0.6,
            waiting_weight=0.2,
            aging_threshold_s=15.0,
        ),
        workload=WorkloadConfig(
            arrival_process=ArrivalProcess.TRACE,
            request_rate_rps=4.0,
            total_requests=total_requests,
            interactive_fraction=0.5,
            random_seed=20250825,
            warmup_requests=warmup_requests,
            repetitions=repetitions,
            trace=TraceWorkloadConfig(
                trace_path=trace_path,
                rate_scale=rate_scale,
                max_input_tokens=3072,
                max_output_tokens=1024,
                force_exact_output_tokens=True,
            ),
            interactive=RequestProfileConfig(
                input_tokens=TokenRangeConfig(minimum=16, maximum=1024),
                output_tokens=TokenRangeConfig(minimum=16, maximum=256),
                ttft_slo_ms=1500.0,
                end_to_end_slo_ms=10000.0,
            ),
            batch=RequestProfileConfig(
                input_tokens=TokenRangeConfig(minimum=64, maximum=3072),
                output_tokens=TokenRangeConfig(minimum=64, maximum=1024),
                ttft_slo_ms=10000.0,
                end_to_end_slo_ms=120000.0,
            ),
        ),
        metrics=MetricsConfig(
            output_directory=output_dir,
            gpu_sample_interval_s=1.0,
            save_jsonl=True,
            save_csv=True,
        ),
    )


async def _run_all(args: argparse.Namespace) -> None:
    scenarios: list[tuple[str, SchedulerPolicyName, int | None]] = [
        ("fcfs", SchedulerPolicyName.FCFS, None),
        ("static_priority", SchedulerPolicyName.STATIC_PRIORITY, None),
        ("slo_aware", SchedulerPolicyName.SLO_AWARE, None),
        ("slo_aware_clip256", SchedulerPolicyName.SLO_AWARE, 256),
    ]
    summary_rows: list[dict[str, object]] = []
    out_root: Path = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)

    async with httpx.AsyncClient() as client:
        for label, policy, clip_cap in scenarios:
            cfg = _build_config(
                policy=policy,
                clip_max_tokens=clip_cap,
                trace_path=args.trace,
                rate_scale=args.rate_scale,
                total_requests=args.total_requests,
                warmup_requests=args.warmup_requests,
                repetitions=args.repetitions,
                max_in_flight=args.max_in_flight,
                output_dir=out_root / label,
            )
            backend = HttpStreamingBackend(backend_config=cfg.backend, client=client)
            res = await run_benchmark(
                config=cfg,
                backend=backend,
                env_version="seu-v100s-vllm0.6.6.post1-qwen2.5-7b",
                file_stem=label,
            )
            m = res.metrics
            inter_slo = m.slo_by_class.get("interactive")
            batch_slo = m.slo_by_class.get("batch")
            row = {
                "label": label,
                "success": m.success_count,
                "total": m.request_count,
                "tok_per_s": round(m.token_throughput_per_s, 2),
                "ttft_p50_s": round(m.ttft_s.p50 or 0.0, 3),
                "ttft_p99_s": round(m.ttft_s.p99 or 0.0, 3),
                "e2e_p99_s": round(m.end_to_end_s.p99 or 0.0, 3),
                "qwait_mean_s": round(m.queue_wait_mean_s or 0.0, 3),
                "slo_overall": round(m.slo_overall.rate, 3),
                "slo_interactive": round(inter_slo.rate, 3) if inter_slo else None,
                "slo_batch": round(batch_slo.rate, 3) if batch_slo else None,
                "jain_fairness": round(m.jain_fairness_index or 0.0, 3),
                "clip_rate": round(m.clip_applied_rate, 3),
            }
            summary_rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    (out_root / "expM-summary.json").write_text(
        json.dumps(summary_rows, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace",
        type=Path,
        default=Path("/home/lzd/lijiale/datasets/azure_conv_400.jsonl"),
    )
    parser.add_argument("--rate-scale", type=float, default=2.0)
    parser.add_argument("--total-requests", type=int, default=60)
    parser.add_argument("--warmup-requests", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--max-in-flight", type=int, default=4)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/raw/expM-v100-qwen7b-azure"),
    )
    args = parser.parse_args()
    asyncio.run(_run_all(args))


if __name__ == "__main__":
    main()
