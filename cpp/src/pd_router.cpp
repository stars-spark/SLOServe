#include "sloserve/pd_router.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace sloserve {

SimulatedKvStoreClient::SimulatedKvStoreClient(size_t capacity, double tcp_gbps)
    : capacity_(capacity), tcp_gbps_(tcp_gbps) {}

std::vector<KvHitInfo> SimulatedKvStoreClient::query_prefix_hits(
    const std::string& prefix_id,
    int32_t input_tokens
) const {
    std::vector<KvHitInfo> hits;
    auto it = prefix_map_.find(prefix_id);
    if (it == prefix_map_.end()) {
        return hits;
    }
    // Qwen2.5-7B FP16 KV cache ~ 56 KB/token (28 layers * 2 * 4 kv_heads * 128 * 2B).
    constexpr double kBytesPerToken = 57344.0;
    const double bytes_per_sec = std::max(1e6, tcp_gbps_ * 1e9 / 8.0);
    for (const auto& [replica_id, cached] : it->second) {
        const int32_t usable = std::min(cached, input_tokens);
        hits.push_back(KvHitInfo{
            .replica_id = replica_id,
            .cached_tokens = usable,
            .est_transfer_s = (static_cast<double>(usable) * kBytesPerToken) / bytes_per_sec,
        });
    }
    return hits;
}

void SimulatedKvStoreClient::record_prefix_placement(
    const std::string& prefix_id,
    const std::string& replica_id,
    int32_t cached_tokens
) {
    if (prefix_map_.find(prefix_id) == prefix_map_.end()) {
        if (lru_.size() >= capacity_ && !lru_.empty()) {
            prefix_map_.erase(lru_.front());
            lru_.pop_front();
        }
        lru_.push_back(prefix_id);
    }
    prefix_map_[prefix_id][replica_id] = cached_tokens;
}

MooncakePdRouter::MooncakePdRouter(
    std::vector<ReplicaState> replicas,
    std::shared_ptr<IKvStoreClient> kv_client,
    double prefill_s_per_token,
    bool soft_isolate_batch
)
    : replicas_(std::move(replicas)),
      kv_client_(std::move(kv_client)),
      prefill_s_per_token_(prefill_s_per_token),
      soft_isolate_batch_(soft_isolate_batch) {
    if (replicas_.empty()) {
        throw std::invalid_argument("MooncakePdRouter requires at least one replica");
    }
}

ReplicaState* MooncakePdRouter::find_replica(const std::string& replica_id) {
    for (auto& r : replicas_) {
        if (r.replica_id == replica_id) {
            return &r;
        }
    }
    return nullptr;
}

PdRouteDecision MooncakePdRouter::route(const RequestMeta& req) {
    // Partition candidates into prefill-capable and decode-capable pools.
    std::vector<const ReplicaState*> prefill_pool;
    std::vector<const ReplicaState*> decode_pool;
    for (const auto& r : replicas_) {
        if (r.role == ReplicaRole::PREFILL || r.role == ReplicaRole::UNIFIED) {
            prefill_pool.push_back(&r);
        }
        if (r.role == ReplicaRole::DECODE || r.role == ReplicaRole::UNIFIED) {
            decode_pool.push_back(&r);
        }
    }
    if (prefill_pool.empty()) prefill_pool.push_back(&replicas_.front());
    if (decode_pool.empty()) decode_pool.push_back(&replicas_.back());

    std::unordered_map<std::string, KvHitInfo> hit_by_replica;
    if (kv_client_ && req.prefix_id.has_value()) {
        for (const auto& hit : kv_client_->query_prefix_hits(*req.prefix_id, req.input_tokens)) {
            hit_by_replica[hit.replica_id] = hit;
        }
    }

    // 1. Choose best Prefill replica minimizing estimated TTFT (queue + uncached prefill).
    const ReplicaState* best_p = prefill_pool.front();
    double best_p_cost = std::numeric_limits<double>::infinity();
    int32_t best_cached = 0;
    double best_transfer_s = 0.0;

    for (const auto* r : prefill_pool) {
        int32_t cached = 0;
        double xfer_s = 0.0;
        if (auto it = hit_by_replica.find(r->replica_id); it != hit_by_replica.end()) {
            cached = it->second.cached_tokens;
            xfer_s = it->second.est_transfer_s;
        }
        const double queue_wait_s =
            static_cast<double>(r->in_flight_prompt_tokens) * prefill_s_per_token_;
        const double uncached_prefill_s =
            static_cast<double>(std::max(0, req.input_tokens - cached)) * prefill_s_per_token_;
        double cost = queue_wait_s + uncached_prefill_s;

        // Soft interactive/batch isolation for unified multi-replica pools.
        if (soft_isolate_batch_ && prefill_pool.size() >= 2 && r->role == ReplicaRole::UNIFIED) {
            const bool is_interactive_lane = (r->replica_id == prefill_pool.front()->replica_id);
            if (req.request_class == RequestClass::INTERACTIVE) {
                cost += 0.25 * static_cast<double>(r->in_flight_batch);
                if (is_interactive_lane) cost -= 0.05;
            } else if (is_interactive_lane) {
                cost += 0.50;
            }
        }

        if (cost < best_p_cost) {
            best_p_cost = cost;
            best_p = r;
            best_cached = cached;
            best_transfer_s = xfer_s;
        }
    }

    // 2. Choose best Decode replica minimizing decode token load (with PD transfer awareness).
    const ReplicaState* best_d = decode_pool.front();
    double best_d_cost = std::numeric_limits<double>::infinity();
    for (const auto* r : decode_pool) {
        double cost = static_cast<double>(r->in_flight_decode_tokens) / 1024.0 +
                      0.5 * static_cast<double>(r->in_flight_requests);
        if (r->replica_id == best_p->replica_id && r->role == ReplicaRole::UNIFIED) {
            cost -= 0.1;  // Local decode avoids cross-node KV transfer in unified mode.
        }
        if (cost < best_d_cost) {
            best_d_cost = cost;
            best_d = r;
        }
    }

    const double est_kv_xfer =
        (best_p->replica_id == best_d->replica_id) ? 0.0 : best_transfer_s;

    return PdRouteDecision{
        .prefill_replica_id = best_p->replica_id,
        .decode_replica_id = best_d->replica_id,
        .cached_tokens = best_cached,
        .est_prefill_wait_s = best_p_cost,
        .est_kv_transfer_s = est_kv_xfer,
    };
}

void MooncakePdRouter::on_dispatch(const RequestMeta& req, const PdRouteDecision& decision) {
    if (auto* p = find_replica(decision.prefill_replica_id)) {
        p->in_flight_requests += 1;
        if (req.request_class == RequestClass::BATCH) p->in_flight_batch += 1;
        p->in_flight_prompt_tokens += req.input_tokens;
        p->total_dispatched += 1;
        if (kv_client_ && req.prefix_id.has_value()) {
            kv_client_->record_prefix_placement(*req.prefix_id, p->replica_id, req.input_tokens);
        }
    }
    if (auto* d = find_replica(decision.decode_replica_id)) {
        if (decision.decode_replica_id != decision.prefill_replica_id) {
            d->in_flight_requests += 1;
            if (req.request_class == RequestClass::BATCH) d->in_flight_batch += 1;
            d->total_dispatched += 1;
        }
        d->in_flight_decode_tokens += req.max_output_tokens;
    }
}

void MooncakePdRouter::on_complete(const RequestMeta& req, const PdRouteDecision& decision) {
    if (auto* p = find_replica(decision.prefill_replica_id)) {
        p->in_flight_requests = std::max(0, p->in_flight_requests - 1);
        if (req.request_class == RequestClass::BATCH) {
            p->in_flight_batch = std::max(0, p->in_flight_batch - 1);
        }
        p->in_flight_prompt_tokens =
            std::max<int64_t>(0, p->in_flight_prompt_tokens - req.input_tokens);
    }
    if (auto* d = find_replica(decision.decode_replica_id)) {
        if (decision.decode_replica_id != decision.prefill_replica_id) {
            d->in_flight_requests = std::max(0, d->in_flight_requests - 1);
            if (req.request_class == RequestClass::BATCH) {
                d->in_flight_batch = std::max(0, d->in_flight_batch - 1);
            }
        }
        d->in_flight_decode_tokens =
            std::max<int64_t>(0, d->in_flight_decode_tokens - req.max_output_tokens);
    }
}

}  // namespace sloserve
