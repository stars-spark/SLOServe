"""Multi-replica telemetry backend wrapping BackendPool and RoutingPolicy."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping

from sloserve.router.models import RequestEnvelope
from sloserve.router.pool import BackendPool
from sloserve.router.routing import RoutingPolicy
from sloserve.workload.backend import AsyncRequestBackend
from sloserve.workload.http_backend import HttpCallTelemetry


class TelemetryCapableBackend(AsyncRequestBackend):
    """Protocol-compatible typing helper for per-replica backends with telemetry."""

    telemetry: Mapping[str, HttpCallTelemetry]


class MultiReplicaBackend(AsyncRequestBackend):
    """Route admitted requests across multiple vLLM replicas and aggregate telemetry."""

    def __init__(
        self,
        *,
        pool: BackendPool,
        routing_policy: RoutingPolicy,
        backends: Mapping[str, AsyncRequestBackend],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        for replica in pool.replicas:
            if replica.replica_id not in backends:
                raise ValueError(f"missing backend implementation for replica {replica.replica_id}")
        self._pool = pool
        self._routing_policy = routing_policy
        self._backends = dict(backends)
        self._clock = clock
        self.telemetry: dict[str, HttpCallTelemetry] = {}

    @property
    def pool(self) -> BackendPool:
        """Expose the live replica pool for diagnostics and tests."""
        return self._pool

    async def send(self, request: RequestEnvelope) -> None:
        """Select a replica, dispatch the request, and record unified telemetry."""
        decision = self._routing_policy.select(request, self._pool)
        replica = self._pool.get(decision.replica_id)
        inflight_before = replica.record_dispatch(request)
        backend = self._backends[decision.replica_id]
        start_s = self._clock()
        try:
            await backend.send(request)
        finally:
            latency_s = max(0.0, self._clock() - start_s)
            replica.record_completion(request, latency_s=latency_s)
            child_telemetry_map = getattr(backend, "telemetry", None)
            if (
                isinstance(child_telemetry_map, Mapping)
                and request.request_id in child_telemetry_map
            ):
                child = child_telemetry_map[request.request_id]
                self.telemetry[request.request_id] = HttpCallTelemetry(
                    first_token_time_s=child.first_token_time_s,
                    output_tokens=child.output_tokens,
                    http_status=child.http_status,
                    finish_reason=child.finish_reason,
                    error=child.error,
                    replica_id=decision.replica_id,
                    prefix_hit_est=decision.prefix_hit_est,
                    replica_inflight_at_dispatch=inflight_before,
                )
            else:
                self.telemetry[request.request_id] = HttpCallTelemetry(
                    replica_id=decision.replica_id,
                    prefix_hit_est=decision.prefix_hit_est,
                    replica_inflight_at_dispatch=inflight_before,
                )
