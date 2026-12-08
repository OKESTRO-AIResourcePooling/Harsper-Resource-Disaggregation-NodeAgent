#pragma once
#include <cstdint>

// Wraps ibv_pd / ibv_cq / ibv_comp_channel (Real RDMA Mode) built on top of
// a verbs device context obtained from an rdma_cm_id after route resolution.
// In Mock RDMA Mode this is a lightweight no-op placeholder that keeps the
// call sequence identical so upper layers never need to branch on mode.
//
// Handles are exposed as void* so consumers of this header never need to
// include libibverbs/librdmacm headers directly (those are only included by
// the corresponding .cpp files, guarded by ENABLE_MOCK_RDMA).
class RdmaContext {
public:
    RdmaContext();
    ~RdmaContext();

    // verbs_device_ctx: ibv_context* in Real Mode; ignored in Mock Mode.
    //
    // For a passive/listening endpoint that must register memory (RDMA MRs)
    // before any client has connected -- the classic rdma_cm chicken-and-egg
    // problem -- pass RdmaEndpoint::bound_device_context() (valid once
    // RdmaEndpoint::rdma_bind() succeeds, since rdma_bind_addr() resolves the
    // local device without needing a connection). Do NOT independently
    // ibv_open_device() a second context for the same physical device: a
    // previous version of this class did exactly that via an
    // init_standalone() method, and it silently starved the listening
    // rdma_cm_id's event channel -- the accept thread would block forever in
    // the kernel's ucma_get_event with CONNECT_REQUEST never delivered,
    // confirmed via /proc/<tid>/wchan (see known-issues.md ISSUE-005,
    // software-errata ERR-015). init(bound_device_context()) reuses the
    // listening cm_id's own already-resolved context instead, which does not
    // have this problem.
    bool init(void* verbs_device_ctx);

    // WBS 6.2 (concurrent connections): reuses `shared`'s already-allocated
    // PD (borrowed, not owned -- destroy() will not ibv_dealloc_pd it) but
    // creates a brand new CQ/comp_channel of its own. Lets each concurrently
    // accepted peer connection register against the same memory-registration
    // PD while polling its own CQ independently -- ibv_poll_cq() on a CQ
    // shared across threads is undefined behavior, but sharing a PD across
    // QPs/MRs is a standard, safe RDMA pattern. See docs/architecture/
    // rdma-connection-manager-parallelization.md §3.2.
    bool init_with_shared_pd(RdmaContext& shared);

    void destroy();

    void* pd() const { return pd_; }
    void* cq() const { return cq_; }
    void* comp_channel() const { return comp_channel_; }
    bool is_valid() const { return valid_; }

private:
    void* pd_ = nullptr;
    void* cq_ = nullptr;
    void* comp_channel_ = nullptr;
    bool pd_owned_ = true; // false when pd_ is borrowed via init_with_shared_pd()
    bool valid_ = false;
};
