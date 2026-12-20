"""Deterministic request generation from versioned workload configuration."""

from __future__ import annotations

import random

from sloserve.config import ArrivalProcess, LengthModel, RequestProfileConfig, WorkloadConfig
from sloserve.router.models import RequestClass, RequestEnvelope
from sloserve.workload.arrivals import ArrivalSchedule, arrival_schedule_from_config
from sloserve.workload.trace import load_trace_entries


def generate_requests(
    config: WorkloadConfig,
    *,
    arrival_schedule: ArrivalSchedule | None = None,
) -> tuple[RequestEnvelope, ...]:
    """Generate warmup requests followed by measured requests.

    Warmup requests are extra requests prepended to ``total_requests``. They use sequence IDs
    starting at zero and consume the same deterministic RNG stream. Consequently, measured
    requests start at ``sequence_id == warmup_requests``.
    """
    if config.arrival_process is ArrivalProcess.TRACE:
        return _generate_trace_requests(config, arrival_schedule=arrival_schedule)

    schedule = arrival_schedule or arrival_schedule_from_config(config)
    request_count = config.warmup_requests + config.total_requests
    arrival_times = schedule.arrival_times(request_count)
    if len(arrival_times) != request_count:
        raise ValueError("arrival schedule returned an unexpected number of timestamps")

    rng = random.Random(config.random_seed)
    requests: list[RequestEnvelope] = []
    for sequence_id, arrival_time_s in enumerate(arrival_times):
        request_class = _sample_request_class(rng, config.interactive_fraction)
        profile = _profile_for_class(config, request_class)
        input_tokens = rng.randint(
            profile.input_tokens.minimum,
            profile.input_tokens.maximum,
        )
        if config.length_model is LengthModel.REALISTIC:
            realistic = config.realistic_length
            if realistic is None:
                raise ValueError("realistic length model requires realistic_length")
            kind_index = rng.choices(
                range(len(realistic.kinds)), weights=realistic.kind_fractions, k=1
            )[0]
            prompt_kind = realistic.kinds[kind_index]
            target = round(
                rng.lognormvariate(realistic.log_mu_by_kind[kind_index], realistic.log_sigma)
            )
            max_output_tokens = max(realistic.clamp_min, min(realistic.clamp_max, target))
            advertised_cap_tokens = realistic.advertised_cap_tokens
            force_exact_output_tokens = realistic.force_exact_output_tokens
        else:
            max_output_tokens = rng.randint(
                profile.output_tokens.minimum,
                profile.output_tokens.maximum,
            )
            advertised_cap_tokens = None
            prompt_kind = None
            force_exact_output_tokens = False
        requests.append(
            RequestEnvelope(
                request_id=f"request-{sequence_id:06d}",
                sequence_id=sequence_id,
                request_class=request_class,
                arrival_time_s=arrival_time_s,
                input_tokens=input_tokens,
                max_output_tokens=max_output_tokens,
                deadline_time_s=arrival_time_s + profile.end_to_end_slo_ms / 1000.0,
                advertised_cap_tokens=advertised_cap_tokens,
                prompt_kind=prompt_kind,
                force_exact_output_tokens=force_exact_output_tokens,
            )
        )
    return tuple(requests)


def _generate_trace_requests(
    config: WorkloadConfig,
    *,
    arrival_schedule: ArrivalSchedule | None = None,
) -> tuple[RequestEnvelope, ...]:
    trace_cfg = config.trace
    if trace_cfg is None:
        raise ValueError("trace arrival process requires workload.trace")
    entries = load_trace_entries(trace_cfg.trace_path)
    request_count = config.warmup_requests + config.total_requests
    if request_count > len(entries):
        raise ValueError(
            f"trace contains only {len(entries)} entries, cannot generate {request_count} requests"
        )
    schedule = arrival_schedule or arrival_schedule_from_config(config)
    arrival_times = schedule.arrival_times(request_count)
    if len(arrival_times) != request_count:
        raise ValueError("arrival schedule returned an unexpected number of timestamps")

    rng = random.Random(config.random_seed)
    requests: list[RequestEnvelope] = []
    for sequence_id, arrival_time_s in enumerate(arrival_times):
        entry = entries[sequence_id]
        request_class = (
            entry.request_class
            if entry.request_class is not None
            else _sample_request_class(rng, config.interactive_fraction)
        )
        profile = _profile_for_class(config, request_class)
        input_tokens = max(1, min(trace_cfg.max_input_tokens, entry.input_tokens))
        max_output_tokens = max(1, min(trace_cfg.max_output_tokens, entry.output_tokens))
        prefix_id = entry.prefix_id
        if (
            prefix_id is None
            and trace_cfg.prefix_pool_size > 0
            and rng.random() < trace_cfg.prefix_reuse_probability
        ):
            prefix_idx = rng.randrange(trace_cfg.prefix_pool_size)
            prefix_id = f"prefix-{prefix_idx:03d}"
        requests.append(
            RequestEnvelope(
                request_id=f"request-{sequence_id:06d}",
                sequence_id=sequence_id,
                request_class=request_class,
                arrival_time_s=arrival_time_s,
                input_tokens=input_tokens,
                max_output_tokens=max_output_tokens,
                deadline_time_s=arrival_time_s + profile.end_to_end_slo_ms / 1000.0,
                advertised_cap_tokens=trace_cfg.max_output_tokens,
                prompt_kind=None,
                force_exact_output_tokens=trace_cfg.force_exact_output_tokens,
                prefix_id=prefix_id,
            )
        )
    return tuple(requests)


def _sample_request_class(rng: random.Random, interactive_fraction: float) -> RequestClass:
    if rng.random() < interactive_fraction:
        return RequestClass.INTERACTIVE
    return RequestClass.BATCH


def _profile_for_class(config: WorkloadConfig, request_class: RequestClass) -> RequestProfileConfig:
    if request_class is RequestClass.INTERACTIVE:
        return config.interactive
    return config.batch
