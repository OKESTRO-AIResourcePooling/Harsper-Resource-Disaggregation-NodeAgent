#pragma once
#include <chrono>
#include <random>
#include <thread>
#include <grpcpp/grpcpp.h>
#include "config.h"

// Idempotent-RPC retry (WBS 5.3, docs/architecture/grpc-security-and-resilience.md
// Part B). Runs `fn` -- a callable returning grpc::Status -- up to
// max_attempts times, retrying ONLY on UNAVAILABLE / DEADLINE_EXCEEDED with
// exponential backoff + jitter. Any other status (including OK) returns at
// once. `fn` MUST build a fresh grpc::ClientContext on each call (a context is
// single-use). Use only for RPCs with no side effects on retry
// (RegisterNode / SendHeartbeat / GetResourceStatus / QueryAllocation) --
// never Allocate*/Free*.
namespace grpc_retry {

template <typename Fn>
grpc::Status call_with_retry(Fn&& fn,
                             int max_attempts = config::GRPC_RETRY_MAX_ATTEMPTS,
                             int base_backoff_ms = config::GRPC_RETRY_BASE_BACKOFF_MS) {
    static thread_local std::mt19937 rng{std::random_device{}()};
    grpc::Status status;
    for (int attempt = 1;; ++attempt) {
        status = fn();
        if (status.ok()) return status;
        const auto code = status.error_code();
        const bool retryable = (code == grpc::StatusCode::UNAVAILABLE ||
                                code == grpc::StatusCode::DEADLINE_EXCEEDED);
        if (!retryable || attempt >= max_attempts) return status;
        const int backoff = base_backoff_ms << (attempt - 1); // 200, 400, 800, ...
        std::uniform_int_distribution<int> jitter(0, backoff / 2);
        std::this_thread::sleep_for(std::chrono::milliseconds(backoff + jitter(rng)));
    }
}

} // namespace grpc_retry
