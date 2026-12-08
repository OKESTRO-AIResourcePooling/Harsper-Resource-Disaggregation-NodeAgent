#pragma once
#include <cstdint>

// Wraps Queue Pair creation/teardown.
// Real Mode: creates an ibv_qp via rdma_create_qp(), tied to an rdma_cm_id
// so the RDMA Connection Manager negotiates the QP transition
// (INIT -> RTR -> RTS) as part of rdma_connect()/rdma_accept().
// Mock Mode: structural no-op kept for symmetry with the real data plane.
class RdmaQp {
public:
    RdmaQp();
    ~RdmaQp();

    // cm_id: rdma_cm_id* (Real Mode). pd/cq: from the matching RdmaContext.
    bool create(void* cm_id, void* pd, void* cq);
    void destroy(void* cm_id);

    void* qp() const { return qp_; }
    uint32_t qp_num() const;

private:
    void* qp_ = nullptr;
};
