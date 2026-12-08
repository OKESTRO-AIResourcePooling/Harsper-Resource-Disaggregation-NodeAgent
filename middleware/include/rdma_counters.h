#pragma once
#include <cstdint>

// Process-wide counts of RDMA objects this process currently owns (WBS 8.2).
// MR already has a registry (RdmaMemoryManager::active_mr_count(), see
// rdma_memory.h) -- QP/CQ don't, so this adds the minimal atomic counter
// needed, incremented/decremented alongside RdmaQp::create()/destroy() and
// RdmaContext::init()/init_with_shared_pd()/destroy(). Correct in both Real
// and Mock RDMA Mode: verbs QP/CQ counts aren't visible in /sys either way,
// so an in-process counter is the only available source (no subprocess/
// perfquery dependency -- see docs/architecture/rdma-counter-collector.md
// §설계결정 1).
namespace RdmaCounters {
    uint64_t active_qp_count();
    uint64_t active_cq_count();

    // Only RdmaQp::create()/destroy() and RdmaContext::init()/
    // init_with_shared_pd()/destroy() call these.
    void qp_created();
    void qp_destroyed();
    void cq_created();
    void cq_destroyed();
}
