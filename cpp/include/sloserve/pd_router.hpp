#pragma once

#include "sloserve/types.hpp"

#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace sloserve {

/// Abstract interface to Mooncake Store (or an offline simulated stub for unit tests).
class IKvStoreClient {
public:
    virtual ~IKvStoreClient() = default;
    virtual std::vector<KvHitInfo> query_prefix_hits(
        const std::string& prefix_id,
        int32_t input_tokens
    ) const = 0;
    virtual void record_prefix_placement(
        const std::string& prefix_id,
        const std::string& replica_id,
        int32_t cached_tokens
    ) = 0;
};

/// Lightweight in-memory LRU KV store client used when SLOSERVE_ENABLE_MOONCAKE=OFF.
class SimulatedKvStoreClient final : public IKvStoreClient {
public:
    explicit SimulatedKvStoreClient(size_t capacity = 256, double tcp_gbps = 10.0);

    std::vector<KvHitInfo> query_prefix_hits(
        const std::string& prefix_id,
        int32_t input_tokens
    ) const override;

    void record_prefix_placement(
        const std::string& prefix_id,
        const std::string& replica_id,
        int32_t cached_tokens
    ) override;

private:
    size_t capacity_;
    double tcp_gbps_;
    std::unordered_map<std::string, std::unordered_map<std::string, int32_t>> prefix_map_;
    std::list<std::string> lru_;
};

struct ReplicaState {
    std::string replica_id;
    ReplicaRole role = ReplicaRole::UNIFIED;
    int32_t max_in_flight = 8;
    int32_t in_flight_requests = 0;
    int32_t in_flight_batch = 0;
    int64_t in_flight_prompt_tokens = 0;
    int64_t in_flight_decode_tokens = 0;
    uint64_t total_dispatched = 0;
};

class MooncakePdRouter {
public:
    MooncakePdRouter(
        std::vector<ReplicaState> replicas,
        std::shared_ptr<IKvStoreClient> kv_client,
        double prefill_s_per_token = 0.0004,
        bool soft_isolate_batch = true
    );

    /// Select (Prefill, Decode) replica pair using live pool load + Mooncake KV prefix hits.
    PdRouteDecision route(const RequestMeta& req);

    /// Account for dispatch and completion on the chosen replicas.
    void on_dispatch(const RequestMeta& req, const PdRouteDecision& decision);
    void on_complete(const RequestMeta& req, const PdRouteDecision& decision);

    const std::vector<ReplicaState>& replicas() const { return replicas_; }

private:
    ReplicaState* find_replica(const std::string& replica_id);

    std::vector<ReplicaState> replicas_;
    std::shared_ptr<IKvStoreClient> kv_client_;
    double prefill_s_per_token_;
    bool soft_isolate_batch_;
};

}  // namespace sloserve
