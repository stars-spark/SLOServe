"""Replica state tracking for multi-replica external routing."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

from sloserve.router.models import RequestClass, RequestEnvelope


@dataclass(slots=True)
class ReplicaState:
    """Live router-side view of one vLLM replica."""

    replica_id: str
    base_url: str
    max_in_flight: int
    prefix_lru_capacity: int = 256
    in_flight_requests: int = 0
    in_flight_interactive: int = 0
    in_flight_batch: int = 0
    in_flight_tokens: int = 0
    total_dispatched: int = 0
    ewma_latency_s: float = 0.0
    _prefix_lru: OrderedDict[str, None] = field(default_factory=OrderedDict)

    def has_prefix(self, prefix_id: str | None) -> bool:
        """Return whether ``prefix_id`` is estimated to be warm on this replica."""
        return prefix_id is not None and prefix_id in self._prefix_lru

    def record_dispatch(self, request: RequestEnvelope) -> int:
        """Update in-flight counters on dispatch and return prior in-flight count."""
        inflight_before = self.in_flight_requests
        self.in_flight_requests += 1
        if request.request_class is RequestClass.INTERACTIVE:
            self.in_flight_interactive += 1
        else:
            self.in_flight_batch += 1
        self.in_flight_tokens += request.input_tokens + request.effective_max_output_tokens
        self.total_dispatched += 1
        if request.prefix_id is not None:
            self._touch_prefix(request.prefix_id)
        return inflight_before

    def record_completion(
        self, request: RequestEnvelope, *, latency_s: float | None = None
    ) -> None:
        """Release in-flight accounting and update EWMA latency."""
        self.in_flight_requests = max(0, self.in_flight_requests - 1)
        if request.request_class is RequestClass.INTERACTIVE:
            self.in_flight_interactive = max(0, self.in_flight_interactive - 1)
        else:
            self.in_flight_batch = max(0, self.in_flight_batch - 1)
        est_tokens = request.input_tokens + request.effective_max_output_tokens
        self.in_flight_tokens = max(0, self.in_flight_tokens - est_tokens)
        if latency_s is not None and latency_s >= 0.0:
            if self.ewma_latency_s == 0.0:
                self.ewma_latency_s = latency_s
            else:
                self.ewma_latency_s = 0.7 * self.ewma_latency_s + 0.3 * latency_s

    def _touch_prefix(self, prefix_id: str) -> None:
        if prefix_id in self._prefix_lru:
            self._prefix_lru.move_to_end(prefix_id)
        else:
            self._prefix_lru[prefix_id] = None
            while len(self._prefix_lru) > self.prefix_lru_capacity:
                self._prefix_lru.popitem(last=False)


class BackendPool:
    """Ordered collection of replica states tracked by the external router."""

    def __init__(self, replicas: tuple[ReplicaState, ...]) -> None:
        if not replicas:
            raise ValueError("BackendPool requires at least one replica")
        ids = [replica.replica_id for replica in replicas]
        if len(set(ids)) != len(ids):
            raise ValueError("BackendPool replica_id values must be unique")
        self._replicas = replicas
        self._by_id = {replica.replica_id: replica for replica in replicas}

    @property
    def replicas(self) -> tuple[ReplicaState, ...]:
        """Return all managed replicas in deterministic configuration order."""
        return self._replicas

    def get(self, replica_id: str) -> ReplicaState:
        """Look up one replica by identifier."""
        return self._by_id[replica_id]
