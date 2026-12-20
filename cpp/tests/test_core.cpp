#include "sloserve/pd_router.hpp"
#include "sloserve/scheduler.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <iostream>
#include <memory>
#include <vector>

using namespace sloserve;

static void test_slo_scheduler_and_aging() {
    SchedulerConfig cfg;
    cfg.policy = PolicyKind::SLO_AWARE;
    cfg.aging_threshold_s = 10.0;
    SloScheduler sched(cfg);

    RequestMeta batch{
        .request_id = "b0",
        .sequence_id = 0,
        .request_class = RequestClass::BATCH,
        .arrival_time_s = 0.0,
        .deadline_time_s = 120.0,
        .ttft_slo_s = 10.0,
        .input_tokens = 2048,
        .max_output_tokens = 512,
        .prefix_id = std::nullopt,
    };
    RequestMeta inter{
        .request_id = "i1",
        .sequence_id = 1,
        .request_class = RequestClass::INTERACTIVE,
        .arrival_time_s = 1.0,
        .deadline_time_s = 11.0,
        .ttft_slo_s = 1.5,
        .input_tokens = 128,
        .max_output_tokens = 64,
        .prefix_id = std::nullopt,
    };

    // At t=2.0s, interactive has tighter slack and wins.
    assert(sched.select_next_index({batch, inter}, 2.0) == 1);
    // At t=10.5s, batch exceeds aging_threshold_s=10.0s and enters hard-aging tier.
    assert(sched.select_next_index({batch, inter}, 10.5) == 0);
}

static void test_three_tier_defense() {
    ThreeTierConfig cfg;
    ThreeTierDefense defense(cfg);

    RequestMeta req{
        .request_id = "r0",
        .sequence_id = 0,
        .request_class = RequestClass::BATCH,
        .arrival_time_s = 0.0,
        .deadline_time_s = 120.0,
        .ttft_slo_s = 2.0,
        .input_tokens = 512,
        .max_output_tokens = 1024,
        .prefix_id = std::nullopt,
    };

    // Level 1: low queue, low est_ttft -> ADMIT
    auto d1 = defense.evaluate(req, 1.0, 0.5);
    assert(d1.action == DefenseAction::ADMIT);
    assert(d1.effective_max_output_tokens == 1024);

    // Level 2: moderate overload -> CLIP to 512
    auto d2 = defense.evaluate(req, 7.0, 1.5);
    assert(d2.action == DefenseAction::CLIP);
    assert(d2.effective_max_output_tokens == 512);

    // Level 3: extreme TTFT overload -> EARLY_REJECT (batch request)
    auto d3 = defense.evaluate(req, 15.0, 3.0);
    assert(d3.action == DefenseAction::EARLY_REJECT);

    // Class-aware early rejection (batch-only) must not reject interactive requests.
    RequestMeta interactive = req;
    interactive.request_id = "i0";
    interactive.request_class = RequestClass::INTERACTIVE;
    interactive.ttft_slo_s = 1.5;
    auto d4 = defense.evaluate(interactive, 15.0, 3.0);
    assert(d4.action == DefenseAction::CLIP);

    // Class-blind mode rejects the interactive request as well.
    ThreeTierConfig class_blind_cfg;
    class_blind_cfg.early_reject_batch_only = false;
    ThreeTierDefense class_blind_defense(class_blind_cfg);
    auto d5 = class_blind_defense.evaluate(interactive, 15.0, 3.0);
    assert(d5.action == DefenseAction::EARLY_REJECT);
}

static void test_mooncake_pd_router_1p1d_and_kv_hit() {
    auto kv = std::make_shared<SimulatedKvStoreClient>(256, 10.0);
    std::vector<ReplicaState> replicas = {
        ReplicaState{.replica_id = "p0", .role = ReplicaRole::PREFILL, .max_in_flight = 8},
        ReplicaState{.replica_id = "p1", .role = ReplicaRole::PREFILL, .max_in_flight = 8},
        ReplicaState{.replica_id = "d0", .role = ReplicaRole::DECODE, .max_in_flight = 8},
    };
    MooncakePdRouter router(replicas, kv);

    RequestMeta r0{
        .request_id = "r0",
        .sequence_id = 0,
        .request_class = RequestClass::INTERACTIVE,
        .arrival_time_s = 0.0,
        .deadline_time_s = 10.0,
        .ttft_slo_s = 1.5,
        .input_tokens = 2048,
        .max_output_tokens = 64,
        .prefix_id = std::string("sys-code-agent"),
    };
    auto dec0 = router.route(r0);
    assert(dec0.prefill_replica_id == "p0");
    assert(dec0.decode_replica_id == "d0");
    router.on_dispatch(r0, dec0);
    router.on_complete(r0, dec0);

    // Second request with same prefix should hit p0's warm KV cache (cached_tokens == 2048).
    auto dec1 = router.route(r0);
    assert(dec1.prefill_replica_id == "p0");
    assert(dec1.cached_tokens == 2048);
}

static void run_microbenchmark() {
    auto kv = std::make_shared<SimulatedKvStoreClient>(256, 10.0);
    std::vector<ReplicaState> replicas = {
        ReplicaState{.replica_id = "p0", .role = ReplicaRole::PREFILL, .max_in_flight = 8},
        ReplicaState{.replica_id = "d0", .role = ReplicaRole::DECODE, .max_in_flight = 8},
    };
    MooncakePdRouter router(replicas, kv);
    SloScheduler sched(SchedulerConfig{});
    ThreeTierDefense defense(ThreeTierConfig{});

    std::vector<RequestMeta> queue;
    for (int i = 0; i < 32; ++i) {
        queue.push_back(RequestMeta{
            .request_id = "q" + std::to_string(i),
            .sequence_id = static_cast<uint64_t>(i),
            .request_class = (i % 2 == 0) ? RequestClass::INTERACTIVE : RequestClass::BATCH,
            .arrival_time_s = 0.01 * i,
            .deadline_time_s = (i % 2 == 0) ? 10.0 : 120.0,
            .ttft_slo_s = (i % 2 == 0) ? 1.5 : 10.0,
            .input_tokens = 256 + (i * 64),
            .max_output_tokens = 64 + (i * 16),
            .prefix_id = std::string("p-") + std::to_string(i % 8),
        });
    }

    constexpr int kIters = 10000;
    std::vector<double> latencies_us;
    latencies_us.reserve(kIters);

    for (int i = 0; i < kIters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        size_t idx = sched.select_next_index(queue, 1.0);
        auto route = router.route(queue[idx]);
        auto def = defense.evaluate(queue[idx], 4.0, route.est_prefill_wait_s);
        (void)def;
        auto t1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        latencies_us.push_back(us);
    }
    std::sort(latencies_us.begin(), latencies_us.end());
    double p50 = latencies_us[kIters / 2];
    double p99 = latencies_us[static_cast<size_t>(kIters * 0.99)];
    std::cout << "MICROBENCH (10k iters, Q=32): p50=" << p50 << " us, p99=" << p99 << " us\n";
    assert(p99 < 50.0);
}

int main() {
    test_slo_scheduler_and_aging();
    test_three_tier_defense();
    test_mooncake_pd_router_1p1d_and_kv_hit();
    run_microbenchmark();
    std::cout << "ALL_CPP_CORE_TESTS_PASSED\n";
    return 0;
}
