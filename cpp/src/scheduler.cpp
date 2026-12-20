#include "sloserve/scheduler.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace sloserve {

SloScheduler::SloScheduler(SchedulerConfig config) : config_(config) {}

double SloScheduler::score(const RequestMeta& req, double now_s) const {
    const double budget = std::max(1e-6, req.deadline_time_s - req.arrival_time_s);
    const double service_time_s =
        static_cast<double>(req.input_tokens) * config_.input_token_seconds +
        static_cast<double>(req.max_output_tokens) * config_.output_token_seconds;
    const double slack = req.deadline_time_s - now_s - service_time_s;
    const double waiting = std::max(0.0, now_s - req.arrival_time_s);
    return (config_.cost_weight * service_time_s +
            config_.slack_weight * slack -
            config_.waiting_weight * waiting) /
           budget;
}

size_t SloScheduler::select_next_index(const std::vector<RequestMeta>& waiting, double now_s) const {
    if (waiting.empty()) {
        throw std::invalid_argument("waiting queue must not be empty");
    }

    size_t best_idx = 0;
    for (size_t i = 1; i < waiting.size(); ++i) {
        const auto& cand = waiting[i];
        const auto& best = waiting[best_idx];

        if (config_.policy == PolicyKind::FCFS) {
            if (std::tie(cand.arrival_time_s, cand.sequence_id) <
                std::tie(best.arrival_time_s, best.sequence_id)) {
                best_idx = i;
            }
            continue;
        }

        if (config_.policy == PolicyKind::STATIC_PRIORITY) {
            const uint8_t cand_cls = static_cast<uint8_t>(cand.request_class);
            const uint8_t best_cls = static_cast<uint8_t>(best.request_class);
            if (std::tie(cand_cls, cand.arrival_time_s, cand.sequence_id) <
                std::tie(best_cls, best.arrival_time_s, best.sequence_id)) {
                best_idx = i;
            }
            continue;
        }

        // SLO_AWARE with hard aging ceiling.
        const double cand_wait = std::max(0.0, now_s - cand.arrival_time_s);
        const double best_wait = std::max(0.0, now_s - best.arrival_time_s);
        const int cand_tier = (cand_wait >= config_.aging_threshold_s) ? 0 : 1;
        const int best_tier = (best_wait >= config_.aging_threshold_s) ? 0 : 1;
        const double cand_score = (cand_tier == 0) ? 0.0 : score(cand, now_s);
        const double best_score = (best_tier == 0) ? 0.0 : score(best, now_s);

        if (std::tie(cand_tier, cand_score, cand.arrival_time_s, cand.sequence_id) <
            std::tie(best_tier, best_score, best.arrival_time_s, best.sequence_id)) {
            best_idx = i;
        }
    }
    return best_idx;
}

ThreeTierDefense::ThreeTierDefense(ThreeTierConfig config) : config_(config) {}

DefenseDecision ThreeTierDefense::evaluate(
    const RequestMeta& req,
    double queue_depth_ewma,
    double est_ttft_s
) const {
    DefenseDecision out;
    out.effective_max_output_tokens = req.max_output_tokens;
    out.est_ttft_s = est_ttft_s;

    // Level 2: Adaptive Output Clipping to compress E[S^2] without dropping requests.
    if (config_.clip_enabled) {
        int32_t active_cap = std::numeric_limits<int32_t>::max();
        for (size_t lvl = 0; lvl < config_.clip_caps.size(); ++lvl) {
            if (queue_depth_ewma >= config_.clip_queue_thresholds[lvl]) {
                active_cap = config_.clip_caps[lvl];
            }
        }
        if (active_cap < req.max_output_tokens) {
            out.action = DefenseAction::CLIP;
            out.effective_max_output_tokens = active_cap;
        }
    }

    // Level 3: Mooncake-style predictive Early Rejection under extreme TTFT overload.
    // Runs after clipping so clipping can rescue requests that are only marginally over SLO.
    if (config_.early_reject_enabled &&
        est_ttft_s > req.ttft_slo_s * config_.early_reject_ttft_margin &&
        (!config_.early_reject_batch_only ||
         req.request_class == RequestClass::BATCH)) {
        out.action = DefenseAction::EARLY_REJECT;
        return out;
    }

    // Level 1: Normal SLO-aware admission (or clipped admission when only Level 2 fired).
    return out;
}

}  // namespace sloserve
