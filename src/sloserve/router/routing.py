"""Multi-replica routing policies sitting below admission scheduling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from sloserve.config import RoutingConfig, RoutingPolicyName
from sloserve.router.models import RequestClass, RequestEnvelope
from sloserve.router.pool import BackendPool, ReplicaState


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    """Replica choice and router-side diagnostic signals for one dispatch."""

    replica_id: str
    prefix_hit_est: bool
    replica_inflight_at_dispatch: int


class RoutingPolicy(Protocol):
    """Select one target replica from a :class:`BackendPool` for an admitted request."""

    def select(self, request: RequestEnvelope, pool: BackendPool) -> RoutingDecision:
        """Choose the target replica for ``request``."""


class RoundRobinRoutingPolicy:
    """Cycle deterministically across replicas in configuration order."""

    def __init__(self) -> None:
        self._cursor = 0

    def select(self, request: RequestEnvelope, pool: BackendPool) -> RoutingDecision:
        replicas = pool.replicas
        chosen = replicas[self._cursor % len(replicas)]
        self._cursor += 1
        return RoutingDecision(
            replica_id=chosen.replica_id,
            prefix_hit_est=chosen.has_prefix(request.prefix_id),
            replica_inflight_at_dispatch=chosen.in_flight_requests,
        )


class LeastLoadRoutingPolicy:
    """Route to the replica with the fewest in-flight estimated tokens (tie-break by requests)."""

    def select(self, request: RequestEnvelope, pool: BackendPool) -> RoutingDecision:
        chosen = min(
            pool.replicas,
            key=lambda replica: (
                replica.in_flight_tokens,
                replica.in_flight_requests,
                replica.total_dispatched,
            ),
        )
        return RoutingDecision(
            replica_id=chosen.replica_id,
            prefix_hit_est=chosen.has_prefix(request.prefix_id),
            replica_inflight_at_dispatch=chosen.in_flight_requests,
        )


class PrefixAwareRoutingPolicy:
    """Prefer a replica with a warm prefix unless it is overloaded relative to the least-loaded."""

    def __init__(self, *, overload_margin: int = 2) -> None:
        self._overload_margin = overload_margin

    def select(self, request: RequestEnvelope, pool: BackendPool) -> RoutingDecision:
        replicas = pool.replicas
        least = min(
            replicas,
            key=lambda replica: (replica.in_flight_requests, replica.in_flight_tokens),
        )
        warm = [replica for replica in replicas if replica.has_prefix(request.prefix_id)]
        if warm:
            best_warm = min(
                warm,
                key=lambda replica: (replica.in_flight_requests, replica.in_flight_tokens),
            )
            if best_warm.in_flight_requests <= least.in_flight_requests + self._overload_margin:
                return RoutingDecision(
                    replica_id=best_warm.replica_id,
                    prefix_hit_est=True,
                    replica_inflight_at_dispatch=best_warm.in_flight_requests,
                )
        return RoutingDecision(
            replica_id=least.replica_id,
            prefix_hit_est=least.has_prefix(request.prefix_id),
            replica_inflight_at_dispatch=least.in_flight_requests,
        )


class SloHybridRoutingPolicy:
    """Combine load, prefix affinity, and soft interactive/batch isolation across replicas.

    With >=2 replicas and ``soft_isolate_batch=True``, replica 0 is softly preferred for
    latency-sensitive interactive traffic while heavy batch requests are steered toward the
    remaining replicas unless those replicas are significantly more loaded.
    """

    def __init__(self, *, overload_margin: int = 2, soft_isolate_batch: bool = True) -> None:
        self._overload_margin = overload_margin
        self._soft_isolate_batch = soft_isolate_batch

    def select(self, request: RequestEnvelope, pool: BackendPool) -> RoutingDecision:
        replicas = pool.replicas
        chosen = min(
            replicas,
            key=lambda replica: self._score(request, replica, replicas),
        )
        return RoutingDecision(
            replica_id=chosen.replica_id,
            prefix_hit_est=chosen.has_prefix(request.prefix_id),
            replica_inflight_at_dispatch=chosen.in_flight_requests,
        )

    def _score(
        self,
        request: RequestEnvelope,
        replica: ReplicaState,
        replicas: tuple[ReplicaState, ...],
    ) -> tuple[float, int, int]:
        # Base load score in normalized in-flight token units (~1024 tokens per unit).
        load_score = replica.in_flight_tokens / 1024.0 + 0.5 * replica.in_flight_requests

        # Prefix affinity bonus when the replica is not overloaded.
        if replica.has_prefix(request.prefix_id):
            min_inflight = min(r.in_flight_requests for r in replicas)
            if replica.in_flight_requests <= min_inflight + self._overload_margin:
                load_score -= 1.5

        # Soft interactive/batch isolation when multiple replicas exist.
        if self._soft_isolate_batch and len(replicas) >= 2:
            is_interactive_lane = replica.replica_id == replicas[0].replica_id
            if request.request_class is RequestClass.INTERACTIVE:
                # Penalize replicas currently busy with heavy batch requests.
                load_score += 1.25 * replica.in_flight_batch
                if is_interactive_lane:
                    load_score -= 0.5
            else:
                # Steer batch traffic away from the primary interactive lane unless needed.
                if is_interactive_lane:
                    load_score += 2.0

        return (load_score, replica.in_flight_requests, replica.total_dispatched)


def build_routing_policy(config: RoutingConfig) -> RoutingPolicy:
    """Construct the configured multi-replica routing policy."""
    if config.policy is RoutingPolicyName.ROUND_ROBIN:
        return RoundRobinRoutingPolicy()
    if config.policy is RoutingPolicyName.LEAST_LOAD:
        return LeastLoadRoutingPolicy()
    if config.policy is RoutingPolicyName.PREFIX_AWARE:
        return PrefixAwareRoutingPolicy(overload_margin=config.prefix_overload_margin)
    if config.policy is RoutingPolicyName.SLO_HYBRID:
        return SloHybridRoutingPolicy(
            overload_margin=config.prefix_overload_margin,
            soft_isolate_batch=config.soft_isolate_batch,
        )
    raise ValueError(f"unsupported routing policy: {config.policy.value}")
