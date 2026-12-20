#!/usr/bin/env python3
"""ExpP: 3-seed evaluation of 3-Tier Overload Defense on dual V100S + Qwen2.5-7B.

Compares 4 overload defense strategies under the Azure Conv Trace with materialized prompts:
  1. baseline_slo_aware     : SLO-aware scheduling + prefix_aware dual-GPU routing (no clip, no ER)
  2. mooncake_early_reject  : class-blind predictive early rejection only (emulates the shape of
                              Mooncake-style rejection; this is not the Mooncake system)
  3. clip_only              : adaptive output clipping only
  4. sloserve_3tier         : clip first, then class-aware early rejection that drops batch only

Reports mean +/- std across the configured seeds for goodput, interactive SLO, TTFT P50/P99,
E2E P99, early-rejection rate, clipping rate, and token utility. The trace timestamps are fixed
across seeds; the seed changes prefix assignment, so the std is not an arrival-process variance.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from dataclasses import dataclass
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
from sloserve.router.models import RequestClass, RequestEnvelope
from sloserve.router.pool import BackendPool, ReplicaState
from sloserve.router.routing import build_routing_policy
from sloserve.workload.backend import AsyncRequestBackend
from sloserve.workload.http_backend import HttpCallTelemetry, HttpStreamingBackend
from sloserve.workload.multi_backend import MultiReplicaBackend


@dataclass(frozen=True, slots=True)
class DefenseMode:
    name: str
    clip_enabled: bool
    early_reject_enabled: bool
    early_reject_ttft_margin: float = 1.25
    early_reject_batch_only: bool = False


class ThreeTierDefenseBackend(AsyncRequestBackend):
    """Wraps MultiReplicaBackend with Level-2 Adaptive Clipping and Level-3 Early Rejection."""

    def __init__(
        self,
        *,
        inner: MultiReplicaBackend,
        mode: DefenseMode,
        prefill_s_per_token: float = 0.0005,
        decode_s_per_token: float = 0.025,
    ) -> None:
        self._inner = inner
        self._mode = mode
        self._prefill_s_per_token = prefill_s_per_token
        self._decode_s_per_token = decode_s_per_token
        self.telemetry: dict[str, HttpCallTelemetry] = {}
        self.early_rejected_ids: set[str] = set()
        self.clipped_ids: set[str] = set()
        self.requested_tokens_by_id: dict[str, int] = {}

    async def send(self, request: RequestEnvelope) -> None:
        self.requested_tokens_by_id[request.request_id] = request.max_output_tokens
        pool = self._inner.pool
        total_inflight = sum(r.in_flight_requests for r in pool.replicas)
        min_inflight_tokens = min(r.in_flight_tokens for r in pool.replicas)
        est_ttft_s = min_inflight_tokens * 0.004 + request.input_tokens * self._prefill_s_per_token
        ttft_slo_s = 1.5 if request.request_class is RequestClass.INTERACTIVE else 10.0

        # Level 2: Adaptive Output Clipping based on live pool congestion.
        effective_req = request
        if self._mode.clip_enabled:
            cap = request.max_output_tokens
            if total_inflight >= 6:
                cap = min(cap, 128)
            elif total_inflight >= 4:
                cap = min(cap, 256)
            elif total_inflight >= 2:
                cap = min(cap, 512)
            if cap < request.max_output_tokens:
                self.clipped_ids.add(request.request_id)
                effective_req = RequestEnvelope(
                    request_id=request.request_id,
                    sequence_id=request.sequence_id,
                    request_class=request.request_class,
                    arrival_time_s=request.arrival_time_s,
                    input_tokens=request.input_tokens,
                    max_output_tokens=request.max_output_tokens,
                    deadline_time_s=request.deadline_time_s,
                    advertised_cap_tokens=request.advertised_cap_tokens,
                    prompt_kind=request.prompt_kind,
                    backend_max_output_tokens=cap,
                    force_exact_output_tokens=request.force_exact_output_tokens,
                    prefix_id=request.prefix_id,
                )

        # Level 3: Mooncake-style predictive Early Rejection (after clipping).
        if (
            self._mode.early_reject_enabled
            and est_ttft_s > ttft_slo_s * self._mode.early_reject_ttft_margin
            and (
                not self._mode.early_reject_batch_only
                or request.request_class is RequestClass.BATCH
            )
        ):
            self.early_rejected_ids.add(request.request_id)
            self.telemetry[request.request_id] = HttpCallTelemetry(error="early_rejected_ttft_slo")
            raise RuntimeError("early_rejected_ttft_slo")

        try:
            await self._inner.send(effective_req)
        finally:
            if request.request_id in self._inner.telemetry:
                self.telemetry[request.request_id] = self._inner.telemetry[request.request_id]


def _build_config(
    *,
    seed: int,
    trace_path: Path,
    rate_scale: float,
    total_requests: int,
    warmup_requests: int,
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
            policy=RoutingPolicyName.PREFIX_AWARE,
            prefix_lru_capacity=256,
            prefix_overload_margin=2,
            soft_isolate_batch=False,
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
            input_token_seconds=0.0005,
            output_token_seconds=0.025,
            cost_weight=0.2,
            slack_weight=0.6,
            waiting_weight=0.2,
            aging_threshold_s=15.0,
        ),
        workload=WorkloadConfig(
            arrival_process=ArrivalProcess.TRACE,
            request_rate_rps=5.0,
            total_requests=total_requests,
            interactive_fraction=0.5,
            random_seed=seed,
            warmup_requests=warmup_requests,
            repetitions=1,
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


def _mean_std(values: list[float]) -> tuple[float, float]:
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return round(mean, 3), round(std, 3)


async def _run_all(args: argparse.Namespace) -> None:
    modes = [
        DefenseMode("baseline_slo_aware", clip_enabled=False, early_reject_enabled=False),
        DefenseMode("mooncake_early_reject", clip_enabled=False, early_reject_enabled=True),
        DefenseMode("clip_only", clip_enabled=True, early_reject_enabled=False),
        DefenseMode(
            "sloserve_3tier",
            clip_enabled=True,
            early_reject_enabled=True,
            early_reject_batch_only=True,
        ),
    ]
    seeds = [20250825, 20250826, 20250827][: args.num_seeds]
    out_root: Path = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)
    per_seed_rows: list[dict[str, object]] = []
    agg_rows: list[dict[str, object]] = []

    async with httpx.AsyncClient() as client:
        for mode in modes:
            mode_runs: list[dict[str, float]] = []
            for seed in seeds:
                cfg = _build_config(
                    seed=seed,
                    trace_path=args.trace,
                    rate_scale=args.rate_scale,
                    total_requests=args.total_requests,
                    warmup_requests=args.warmup_requests,
                    max_in_flight=args.max_in_flight,
                    output_dir=out_root / mode.name / f"seed_{seed}",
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
                        materialize_prompt=True,
                    )
                    for r in cfg.routing.replicas
                }
                multi = MultiReplicaBackend(
                    pool=pool,
                    routing_policy=build_routing_policy(cfg.routing),
                    backends=child_backends,
                )
                defense_backend = ThreeTierDefenseBackend(inner=multi, mode=mode)
                res = await run_benchmark(
                    config=cfg,
                    backend=defense_backend,
                    env_version="seu-2xv100s-vllm0.6.6.post1-qwen2.5-7b-expp",
                    file_stem=f"{mode.name}_s{seed}",
                )
                m = res.metrics
                inter_slo = m.slo_by_class.get("interactive")
                formal_ids = {rec.request_id for rec in res.formal_records}
                er_count = len(defense_backend.early_rejected_ids & formal_ids)
                clip_count = len(defense_backend.clipped_ids & formal_ids)
                req_toks = sum(
                    defense_backend.requested_tokens_by_id.get(rec.request_id, rec.output_tokens)
                    for rec in res.formal_records
                )
                real_toks = sum(rec.output_tokens for rec in res.formal_records)
                token_utility = real_toks / max(1, req_toks)
                wall_s = max(1e-6, m.wall_clock_window_s or 1.0)
                goodput_rps = (m.slo_overall.met_count) / wall_s

                run_metrics = {
                    "goodput_rps": goodput_rps,
                    "tok_per_s": m.token_throughput_per_s,
                    "slo_overall": m.slo_overall.rate,
                    "slo_interactive": inter_slo.rate if inter_slo else 0.0,
                    "ttft_p50_s": m.ttft_s.p50 or 0.0,
                    "ttft_p99_s": m.ttft_s.p99 or 0.0,
                    "e2e_p99_s": m.end_to_end_s.p99 or 0.0,
                    "early_reject_rate": er_count / max(1, m.request_count),
                    "clip_rate": clip_count / max(1, m.request_count),
                    "token_utility": token_utility,
                }
                mode_runs.append(run_metrics)
                row = {
                    "mode": mode.name,
                    "seed": seed,
                    **{k: round(v, 3) for k, v in run_metrics.items()},
                }
                per_seed_rows.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)

            agg: dict[str, object] = {"mode": mode.name, "seeds": len(seeds)}
            for key in (
                "goodput_rps",
                "tok_per_s",
                "slo_overall",
                "slo_interactive",
                "ttft_p50_s",
                "ttft_p99_s",
                "e2e_p99_s",
                "early_reject_rate",
                "clip_rate",
                "token_utility",
            ):
                mean_v, std_v = _mean_std([r[key] for r in mode_runs])
                agg[f"{key}_mean"] = mean_v
                agg[f"{key}_std"] = std_v
            agg_rows.append(agg)
            print("AGG:", json.dumps(agg, ensure_ascii=False), flush=True)

    (out_root / "expP-per-seed.json").write_text(
        json.dumps(per_seed_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_root / "expP-aggregate.json").write_text(
        json.dumps(agg_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace",
        type=Path,
        default=Path("/home/lzd/lijiale/datasets/azure_conv_400.jsonl"),
    )
    parser.add_argument("--rate-scale", type=float, default=3.0)
    parser.add_argument("--total-requests", type=int, default=80)
    parser.add_argument("--warmup-requests", type=int, default=5)
    parser.add_argument("--num-seeds", type=int, default=3)
    parser.add_argument("--max-in-flight", type=int, default=8)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/raw/expP-v100-3tier-pareto"),
    )
    args = parser.parse_args()
    asyncio.run(_run_all(args))


if __name__ == "__main__":
    main()
