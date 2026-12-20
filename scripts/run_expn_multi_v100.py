#!/usr/bin/env python3
"""Run ExpN: dual-V100S Qwen2.5-7B-Instruct + Azure Conv Trace multi-replica routing comparison."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

import httpx

from sloserve.config import (
    ArrivalProcess,
    BackendConfig,
    ExperimentConfig,
    MetricsConfig,
    ReplicaEndpointConfig,
    RequestProfileConfig,
    RouterConfig,
    RoutingConfig,
    RoutingPolicyName,
    SchedulerPolicyName,
    ServerConfig,
    SloAwareConfig,
    TokenRangeConfig,
    TorchDtype,
    TraceWorkloadConfig,
    WorkloadConfig,
)
from sloserve.experiments.benchmark import run_benchmark
from sloserve.router.pool import BackendPool, ReplicaState
from sloserve.router.routing import build_routing_policy
from sloserve.workload.http_backend import HttpStreamingBackend
from sloserve.workload.multi_backend import MultiReplicaBackend


def _build_config(
    *,
    routing_policy: RoutingPolicyName,
    trace_path: Path,
    rate_scale: float,
    total_requests: int,
    warmup_requests: int,
    repetitions: int,
    max_in_flight: int,
    output_dir: Path,
) -> ExperimentConfig:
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
            gpu_memory_utilization=0.80,
            max_model_len=4096,
            max_num_seqs=32,
            dtype=TorchDtype.FLOAT16,
            enforce_eager=True,
        ),
        router=RouterConfig(
            policy=SchedulerPolicyName.SLO_AWARE,
            listen_host="127.0.0.1",
            listen_port=8080,
            max_in_flight=max_in_flight,
            queue_capacity=256,
        ),
        routing=RoutingConfig(
            policy=routing_policy,
            prefix_lru_capacity=256,
            prefix_overload_margin=2,
            soft_isolate_batch=True,
            replicas=(
                ReplicaEndpointConfig(
                    replica_id="replica-gpu0",
                    base_url="http://127.0.0.1:8000/v1",
                    max_in_flight=max_in_flight // 2,
                ),
                ReplicaEndpointConfig(
                    replica_id="replica-gpu1",
                    base_url="http://127.0.0.1:8001/v1",
                    max_in_flight=max_in_flight // 2,
                ),
            ),
        ),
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
                prefix_pool_size=16,
                prefix_reuse_probability=0.5,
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
    policies = [
        RoutingPolicyName.ROUND_ROBIN,
        RoutingPolicyName.LEAST_LOAD,
        RoutingPolicyName.PREFIX_AWARE,
        RoutingPolicyName.SLO_HYBRID,
    ]
    summary_rows: list[dict[str, object]] = []
    out_root: Path = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)

    async with httpx.AsyncClient() as client:
        for routing_policy in policies:
            label = routing_policy.value
            cfg = _build_config(
                routing_policy=routing_policy,
                trace_path=args.trace,
                rate_scale=args.rate_scale,
                total_requests=args.total_requests,
                warmup_requests=args.warmup_requests,
                repetitions=args.repetitions,
                max_in_flight=args.max_in_flight,
                output_dir=out_root / label,
            )
            pool = BackendPool(
                tuple(
                    ReplicaState(
                        replica_id=r.replica_id,
                        base_url=r.base_url,
                        max_in_flight=r.max_in_flight,
                        prefix_lru_capacity=cfg.routing.prefix_lru_capacity,
                    )
                    for r in cfg.routing.replicas
                )
            )
            child_backends = {
                r.replica_id: HttpStreamingBackend(
                    backend_config=cfg.backend.model_copy(update={"base_url": r.base_url}),
                    client=client,
                    materialize_prompt=args.materialize_prompt,
                )
                for r in cfg.routing.replicas
            }
            multi_backend = MultiReplicaBackend(
                pool=pool,
                routing_policy=build_routing_policy(cfg.routing),
                backends=child_backends,
            )
            res = await run_benchmark(
                config=cfg,
                backend=multi_backend,
                env_version="seu-2xv100s-vllm0.6.6.post1-qwen2.5-7b",
                file_stem=label,
            )
            m = res.metrics
            inter_slo = m.slo_by_class.get("interactive")
            batch_slo = m.slo_by_class.get("batch")
            replica_counts = Counter(
                t.replica_id for t in multi_backend.telemetry.values() if t.replica_id
            )
            row = {
                "routing_policy": label,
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
                "gpu0_dispatches": replica_counts.get("replica-gpu0", 0),
                "gpu1_dispatches": replica_counts.get("replica-gpu1", 0),
            }
            summary_rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    (out_root / "expN-summary.json").write_text(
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
    parser.add_argument("--max-in-flight", type=int, default=8)
    parser.add_argument("--materialize-prompt", action="store_true")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/raw/expN-v100-multi-qwen7b-azure"),
    )
    args = parser.parse_args()
    asyncio.run(_run_all(args))


if __name__ == "__main__":
    main()
