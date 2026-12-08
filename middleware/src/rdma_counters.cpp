#include "rdma_counters.h"
#include <atomic>

namespace {
std::atomic<uint64_t> g_active_qp{0};
std::atomic<uint64_t> g_active_cq{0};
} // namespace

namespace RdmaCounters {

uint64_t active_qp_count() { return g_active_qp.load(std::memory_order_relaxed); }
uint64_t active_cq_count() { return g_active_cq.load(std::memory_order_relaxed); }

void qp_created() { g_active_qp.fetch_add(1, std::memory_order_relaxed); }
void qp_destroyed() { g_active_qp.fetch_sub(1, std::memory_order_relaxed); }
void cq_created() { g_active_cq.fetch_add(1, std::memory_order_relaxed); }
void cq_destroyed() { g_active_cq.fetch_sub(1, std::memory_order_relaxed); }

} // namespace RdmaCounters
