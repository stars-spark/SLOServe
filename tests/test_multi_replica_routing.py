"""Unit tests for multi-replica BackendPool, RoutingPolicy, and MultiReplicaBackend."""

from __future__ import annotations

import asyncio

import pytest

from sloserve.config import ReplicaEndpointConfig, RoutingConfig, RoutingPolicyName, load_config
from sloserve.router.models import RequestClass, RequestEnvelope
from sloserve.router.pool import BackendPool, ReplicaState
from sloserve.router.routing import (
    LeastLoadRoutingPolicy,
    PrefixAwareRoutingPolicy,
    RoundRobinRoutingPolicy,
    SloHybridRoutingPolicy,
    build_routing_policy,
)
from sloserve.workload.backend import FakeBackend
from sloserve.workload.multi_backend import MultiReplicaBackend


def _make_request(
    seq: int,
    *,
    request_class: RequestClass = RequestClass.INTERACTIVE,
    input_tokens: int = 128,
    max_output_tokens: int = 64,
    prefix_id: str | None = None,
) -> RequestEnvelope:
    return RequestEnvelope(
        request_id=f"req-{seq:03d}",
        sequence_id=seq,
        request_class=request_class,
        arrival_time_s=0.0,
        input_tokens=input_tokens,
        max_output_tokens=max_output_tokens,
        deadline_time_s=10.0,
        prefix_id=prefix_id,
    )


def _make_pool() -> BackendPool:
    return BackendPool(
        (
            ReplicaState(replica_id="r0", base_url="http://127.0.0.1:8000/v1", max_in_flight=4),
            ReplicaState(replica_id="r1", base_url="http://127.0.0.1:8001/v1", max_in_flight=4),
        )
    )


def test_round_robin_cycles_replicas() -> None:
    pool = _make_pool()
    policy = RoundRobinRoutingPolicy()
    chosen = [policy.select(_make_request(i), pool).replica_id for i in range(4)]
    assert chosen == ["r0", "r1", "r0", "r1"]


def test_least_load_prefers_fewer_inflight_tokens() -> None:
    pool = _make_pool()
    pool.get("r0").record_dispatch(_make_request(0, input_tokens=1000, max_output_tokens=500))
    policy = LeastLoadRoutingPolicy()
    decision = policy.select(_make_request(1), pool)
    assert decision.replica_id == "r1"


def test_prefix_aware_hits_warm_replica_and_spills_on_overload() -> None:
    pool = _make_pool()
    req_warm = _make_request(0, prefix_id="sys-a")
    pool.get("r1").record_dispatch(req_warm)

    policy = PrefixAwareRoutingPolicy(overload_margin=1)
    hit = policy.select(_make_request(1, prefix_id="sys-a"), pool)
    assert hit.replica_id == "r1"
    assert hit.prefix_hit_est is True

    # Overload r1 beyond overload_margin=1 relative to r0 (0 in-flight).
    pool.get("r1").record_dispatch(_make_request(2, prefix_id="sys-a"))
    spill = policy.select(_make_request(3, prefix_id="sys-a"), pool)
    assert spill.replica_id == "r0"
    assert spill.prefix_hit_est is False


def test_slo_hybrid_soft_isolates_batch_from_interactive_lane() -> None:
    pool = _make_pool()
    policy = SloHybridRoutingPolicy(overload_margin=2, soft_isolate_batch=True)

    batch_decision = policy.select(
        _make_request(
            0, request_class=RequestClass.BATCH, input_tokens=1024, max_output_tokens=512
        ),
        pool,
    )
    interactive_decision = policy.select(
        _make_request(1, request_class=RequestClass.INTERACTIVE),
        pool,
    )
    assert batch_decision.replica_id == "r1"
    assert interactive_decision.replica_id == "r0"


def test_multi_replica_backend_dispatches_and_records_telemetry() -> None:
    pool = _make_pool()
    b0 = FakeBackend()
    b1 = FakeBackend()
    cfg = RoutingConfig(
        policy=RoutingPolicyName.ROUND_ROBIN,
        replicas=(
            ReplicaEndpointConfig(replica_id="r0", base_url="http://127.0.0.1:8000/v1"),
            ReplicaEndpointConfig(replica_id="r1", base_url="http://127.0.0.1:8001/v1"),
        ),
    )
    multi = MultiReplicaBackend(
        pool=pool,
        routing_policy=build_routing_policy(cfg),
        backends={"r0": b0, "r1": b1},
    )

    async def _run() -> None:
        await multi.send(_make_request(0, prefix_id="p0"))
        await multi.send(_make_request(1, prefix_id="p1"))

    asyncio.run(_run())
    assert b0.started_request_ids == ["req-000"]
    assert b1.started_request_ids == ["req-001"]
    assert multi.telemetry["req-000"].replica_id == "r0"
    assert multi.telemetry["req-001"].replica_id == "r1"
    assert pool.get("r0").in_flight_requests == 0
    assert pool.get("r1").in_flight_requests == 0


def test_v100_multi_config_template_validates() -> None:
    cfg = load_config("configs/v100-qwen25-7b-multi.yaml")
    assert cfg.routing.policy is RoutingPolicyName.SLO_HYBRID
    assert len(cfg.routing.replicas) == 2
    assert cfg.workload.trace is not None


def test_duplicate_replica_ids_rejected() -> None:
    with pytest.raises(ValueError, match="unique replica_id"):
        RoutingConfig(
            replicas=(
                ReplicaEndpointConfig(replica_id="dup", base_url="http://127.0.0.1:8000/v1"),
                ReplicaEndpointConfig(replica_id="dup", base_url="http://127.0.0.1:8001/v1"),
            )
        )
