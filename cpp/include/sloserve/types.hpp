#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace sloserve {

enum class RequestClass : uint8_t {
    INTERACTIVE = 0,
    BATCH = 1,
};

enum class PolicyKind : uint8_t {
    FCFS = 0,
    STATIC_PRIORITY = 1,
    SLO_AWARE = 2,
};

enum class ReplicaRole : uint8_t {
    UNIFIED = 0,
    PREFILL = 1,
    DECODE = 2,
};

enum class DefenseAction : uint8_t {
    ADMIT = 0,
    CLIP = 1,
    EARLY_REJECT = 2,
};

struct RequestMeta {
    std::string request_id;
    uint64_t sequence_id = 0;
    RequestClass request_class = RequestClass::INTERACTIVE;
    double arrival_time_s = 0.0;
    double deadline_time_s = 10.0;
    double ttft_slo_s = 1.5;
    int32_t input_tokens = 128;
    int32_t max_output_tokens = 64;
    std::optional<std::string> prefix_id;
};

struct KvHitInfo {
    std::string replica_id;
    int32_t cached_tokens = 0;
    double est_transfer_s = 0.0;
};

struct DefenseDecision {
    DefenseAction action = DefenseAction::ADMIT;
    int32_t effective_max_output_tokens = 0;
    double est_ttft_s = 0.0;
};

struct PdRouteDecision {
    std::string prefill_replica_id;
    std::string decode_replica_id;
    int32_t cached_tokens = 0;
    double est_prefill_wait_s = 0.0;
    double est_kv_transfer_s = 0.0;
};

}  // namespace sloserve
