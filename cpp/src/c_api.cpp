#include "sloserve/scheduler.hpp"

#include <cstdint>

extern "C" {

/// C ABI helper for Python ctypes / Go cgo / Rust FFI hot-path scoring without GIL overhead.
double sloserve_score_request(
    double arrival_time_s,
    double deadline_time_s,
    int32_t input_tokens,
    int32_t max_output_tokens,
    double now_s,
    double input_token_seconds,
    double output_token_seconds,
    double cost_weight,
    double slack_weight,
    double waiting_weight
) {
    sloserve::SchedulerConfig cfg;
    cfg.input_token_seconds = input_token_seconds;
    cfg.output_token_seconds = output_token_seconds;
    cfg.cost_weight = cost_weight;
    cfg.slack_weight = slack_weight;
    cfg.waiting_weight = waiting_weight;

    sloserve::RequestMeta req;
    req.arrival_time_s = arrival_time_s;
    req.deadline_time_s = deadline_time_s;
    req.input_tokens = input_tokens;
    req.max_output_tokens = max_output_tokens;

    sloserve::SloScheduler sched(cfg);
    return sched.score(req, now_s);
}

/// Evaluate 3-tier defense: returns 0=ADMIT, 1=CLIP, 2=EARLY_REJECT; writes effective cap.
int32_t sloserve_evaluate_defense(
    int32_t max_output_tokens,
    double ttft_slo_s,
    double queue_depth_ewma,
    double est_ttft_s,
    int32_t* out_effective_max_tokens
) {
    sloserve::ThreeTierConfig cfg;
    sloserve::ThreeTierDefense defense(cfg);
    sloserve::RequestMeta req;
    req.max_output_tokens = max_output_tokens;
    req.ttft_slo_s = ttft_slo_s;
    const auto decision = defense.evaluate(req, queue_depth_ewma, est_ttft_s);
    if (out_effective_max_tokens != nullptr) {
        *out_effective_max_tokens = decision.effective_max_output_tokens;
    }
    return static_cast<int32_t>(decision.action);
}

}  // extern "C"
