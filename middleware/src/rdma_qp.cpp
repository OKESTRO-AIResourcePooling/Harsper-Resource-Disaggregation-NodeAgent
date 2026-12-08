#include "rdma_qp.h"
#include "rdma_counters.h"
#include "log.h"
#include <cstring>
#include <cerrno>

#ifndef ENABLE_MOCK_RDMA
#include <rdma/rdma_cma.h>
#include <infiniband/verbs.h>
#endif

RdmaQp::RdmaQp() = default;
RdmaQp::~RdmaQp() {}

bool RdmaQp::create(void* cm_id, void* pd, void* cq) {
#ifdef ENABLE_MOCK_RDMA
    (void)pd; (void)cq;
    (void)cm_id;
    qp_ = reinterpret_cast<void*>(0x1); // non-null sentinel, no real resource
    RdmaCounters::qp_created();
    return true;
#else
    if (!cm_id) {
        LOG_ERROR("RdmaQp", "create failed: null cm_id");
        return false;
    }
    ibv_qp_init_attr attr;
    std::memset(&attr, 0, sizeof(attr));
    attr.qp_type = IBV_QPT_RC;
    attr.send_cq = static_cast<ibv_cq*>(cq);
    attr.recv_cq = static_cast<ibv_cq*>(cq);
    attr.cap.max_send_wr = 64;
    attr.cap.max_recv_wr = 64;
    attr.cap.max_send_sge = 1;
    attr.cap.max_recv_sge = 1;
    attr.sq_sig_all = 1;

    auto* id = static_cast<rdma_cm_id*>(cm_id);
    if (rdma_create_qp(id, static_cast<ibv_pd*>(pd), &attr) != 0) {
        LOG_ERROR("RdmaQp", "rdma_create_qp failed: " << strerror(errno));
        return false;
    }
    qp_ = id->qp;
    LOG_DEBUG("RdmaQp", "qp created, qp_num=" << static_cast<ibv_qp*>(qp_)->qp_num);
    RdmaCounters::qp_created();
    return true;
#endif
}

void RdmaQp::destroy(void* cm_id) {
    if (!qp_) return; // nothing was ever created -- don't double-decrement
#ifndef ENABLE_MOCK_RDMA
    if (cm_id) {
        rdma_destroy_qp(static_cast<rdma_cm_id*>(cm_id));
    }
#else
    (void)cm_id;
#endif
    qp_ = nullptr;
    RdmaCounters::qp_destroyed();
}

uint32_t RdmaQp::qp_num() const {
#ifdef ENABLE_MOCK_RDMA
    return 0x0000FACEu;
#else
    if (!qp_) return 0;
    return static_cast<ibv_qp*>(qp_)->qp_num;
#endif
}
