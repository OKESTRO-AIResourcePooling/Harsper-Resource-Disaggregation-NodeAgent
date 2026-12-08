#include "rdma_context.h"
#include "rdma_counters.h"
#include "log.h"
#include <cstring>

#ifndef ENABLE_MOCK_RDMA
#include <infiniband/verbs.h>
#endif

RdmaContext::RdmaContext() = default;
RdmaContext::~RdmaContext() { destroy(); }

bool RdmaContext::init(void* verbs_device_ctx) {
#ifdef ENABLE_MOCK_RDMA
    (void)verbs_device_ctx;
    valid_ = true;
    RdmaCounters::cq_created();
    return true;
#else
    auto* ctx = static_cast<ibv_context*>(verbs_device_ctx);
    if (!ctx) {
        LOG_ERROR("RdmaContext", "init failed: null verbs device context");
        return false;
    }

    ibv_pd* pd = ibv_alloc_pd(ctx);
    if (!pd) {
        LOG_ERROR("RdmaContext", "ibv_alloc_pd failed");
        return false;
    }

    ibv_comp_channel* cc = ibv_create_comp_channel(ctx);
    if (!cc) {
        LOG_ERROR("RdmaContext", "ibv_create_comp_channel failed");
        ibv_dealloc_pd(pd);
        return false;
    }

    ibv_cq* cq = ibv_create_cq(ctx, 256, nullptr, cc, 0);
    if (!cq) {
        LOG_ERROR("RdmaContext", "ibv_create_cq failed");
        ibv_destroy_comp_channel(cc);
        ibv_dealloc_pd(pd);
        return false;
    }

    if (ibv_req_notify_cq(cq, 0) != 0) {
        LOG_WARN("RdmaContext", "ibv_req_notify_cq failed (continuing, will fall back to polling)");
    }

    pd_ = pd;
    cq_ = cq;
    comp_channel_ = cc;
    valid_ = true;
    RdmaCounters::cq_created();
    LOG_DEBUG("RdmaContext", "verbs context initialized: pd/cq/comp_channel created");
    return true;
#endif
}

bool RdmaContext::init_with_shared_pd(RdmaContext& shared) {
#ifdef ENABLE_MOCK_RDMA
    (void)shared;
    valid_ = true;
    RdmaCounters::cq_created();
    return true;
#else
    if (!shared.is_valid() || !shared.pd_) {
        LOG_ERROR("RdmaContext", "init_with_shared_pd failed: shared context not initialized");
        return false;
    }
    auto* pd = static_cast<ibv_pd*>(shared.pd_);

    ibv_comp_channel* cc = ibv_create_comp_channel(pd->context);
    if (!cc) {
        LOG_ERROR("RdmaContext", "ibv_create_comp_channel failed");
        return false;
    }

    ibv_cq* cq = ibv_create_cq(pd->context, 256, nullptr, cc, 0);
    if (!cq) {
        LOG_ERROR("RdmaContext", "ibv_create_cq failed");
        ibv_destroy_comp_channel(cc);
        return false;
    }

    if (ibv_req_notify_cq(cq, 0) != 0) {
        LOG_WARN("RdmaContext", "ibv_req_notify_cq failed (continuing, will fall back to polling)");
    }

    pd_ = pd;
    pd_owned_ = false; // borrowed from `shared` -- destroy() must not dealloc it
    cq_ = cq;
    comp_channel_ = cc;
    valid_ = true;
    RdmaCounters::cq_created();
    LOG_DEBUG("RdmaContext", "verbs context initialized with shared PD: cq/comp_channel created");
    return true;
#endif
}

void RdmaContext::destroy() {
    if (valid_) RdmaCounters::cq_destroyed(); // pairs with init()/init_with_shared_pd() above
#ifndef ENABLE_MOCK_RDMA
    if (cq_) {
        ibv_destroy_cq(static_cast<ibv_cq*>(cq_));
        cq_ = nullptr;
    }
    if (comp_channel_) {
        ibv_destroy_comp_channel(static_cast<ibv_comp_channel*>(comp_channel_));
        comp_channel_ = nullptr;
    }
    if (pd_) {
        if (pd_owned_) ibv_dealloc_pd(static_cast<ibv_pd*>(pd_));
        pd_ = nullptr;
    }
    pd_owned_ = true;
#endif
    valid_ = false;
}
