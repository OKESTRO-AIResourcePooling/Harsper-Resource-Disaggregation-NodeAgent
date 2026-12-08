#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>

// Cumulative Control-Plane RPC latency counter (Web Monitoring Plane, Plane
// Monitor feature). Same shape as AcceleratorSessionManager's pre-existing
// execute_count_/execute_total_micros_ atomic pair (accelerator_session_
// manager.h) -- factored out here because the same pattern is now needed in
// three more places (HostAgent::allocate_resource/free_resource,
// AcceleratorSessionManager::SessionCreate/AssetRegister). Not mutex_-
// protected by design: every caller is a hot RPC path that must never
// contend with a business mutex just to update a monitoring counter.
class LatencyCounter {
public:
    struct Snapshot {
        uint64_t count = 0;
        uint64_t total_micros = 0;
    };

    void record(std::chrono::steady_clock::time_point t0) {
        auto micros = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count();
        count_.fetch_add(1, std::memory_order_relaxed);
        total_micros_.fetch_add(static_cast<uint64_t>(micros), std::memory_order_relaxed);
    }

    Snapshot snapshot() const {
        return {count_.load(std::memory_order_relaxed), total_micros_.load(std::memory_order_relaxed)};
    }

private:
    std::atomic<uint64_t> count_{0};
    std::atomic<uint64_t> total_micros_{0};
};

// RAII guard that calls LatencyCounter::record() on destruction, covering
// every return path of the guarded function (including early returns)
// without duplicating timing code at each one. Use this when the whole call
// is "the work" (e.g. HostAgent::allocate_resource(), which includes
// idempotency-lock wait + node round-trip) -- for a function where only one
// inner call is the meaningful work (e.g. AcceleratorSessionManager::Execute()
// timing just the backend dispatch), call LatencyCounter::record() directly
// at that call site instead.
class ScopedLatencyRecorder {
public:
    explicit ScopedLatencyRecorder(LatencyCounter& counter)
        : counter_(counter), t0_(std::chrono::steady_clock::now()) {}
    ~ScopedLatencyRecorder() { counter_.record(t0_); }

    ScopedLatencyRecorder(const ScopedLatencyRecorder&) = delete;
    ScopedLatencyRecorder& operator=(const ScopedLatencyRecorder&) = delete;

private:
    LatencyCounter& counter_;
    std::chrono::steady_clock::time_point t0_;
};
