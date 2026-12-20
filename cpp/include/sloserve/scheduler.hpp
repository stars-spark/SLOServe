#pragma once

#include "sloserve/types.hpp"

#include <array>
#include <vector>

namespace sloserve {

struct SchedulerConfig {
    PolicyKind policy = PolicyKind::SLO_AWARE;
    double input_token_seconds = 0.0004;
    double output_token_seconds = 0.025;
    double cost_weight = 0.2;
    double slack_weight = 0.6;
    double waiting_weight = 0.2;
    double aging_threshold_s = 15.0;
};

struct ThreeTierConfig {
    bool clip_enabled = true;
    std::array<int32_t, 3> clip_caps = {1024, 512, 256};
    std::array<double, 3> clip_queue_thresholds = {2.0, 6.0, 12.0};
    bool early_reject_enabled = true;
    double early_reject_ttft_margin = 1.25;
    bool early_reject_batch_only = true;
};

class SloScheduler {
public:
    explicit SloScheduler(SchedulerConfig config);

    /// Return the index of the highest-priority request in ``waiting`` at ``now_s``.
    size_t select_next_index(const std::vector<RequestMeta>& waiting, double now_s) const;

    /// Compute normalized priority score (lower is higher priority).
    double score(const RequestMeta& req, double now_s) const;

private:
    SchedulerConfig config_;
};

class ThreeTierDefense {
public:
    explicit ThreeTierDefense(ThreeTierConfig config);

    /// Evaluate Level 1 (Admit) -> Level 2 (Adaptive Clip) -> Level 3 (Mooncake Early Reject).
    DefenseDecision evaluate(
        const RequestMeta& req,
        double queue_depth_ewma,
        double est_ttft_s
    ) const;

private:
    ThreeTierConfig config_;
};

}  // namespace sloserve
