#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "accelerator_backend.h"
#include "accelerator_control.pb.h"
#include "latency_counter.h"
#include "rdma_memory.h"

class DeviceManager;

// WBS 14.4/14.5/14.6 (docs/architecture/remote-gpu-memory-and-data-path.md):
// the Node-local heart of the Accelerator Session/Virtual Handle/Tensor
// layer. One instance per node_agent process, owning exactly one
// AcceleratorBackend (Mock or Real, chosen at construction by main.cpp's
// --accelerator-backend flag). All three tables (session/memory/tensor) are
// behind a single mutex -- the same single-lock-for-this-scale strategy
// ResourceDB and WBS 12.5 Round 5 already validated (R5-02: no contention
// problem up to ~100 concurrent entities).
class AcceleratorSessionManager {
public:
    // `enable_safe_reclaim` (PAT-01, docs/patent/PAT01_STATE_MACHINE.md,
    // additive/PROPOSED): defaults to false so every pre-existing call site
    // (tests/unit/test_accelerator_session_manager.cpp, node_agent.cpp) keeps
    // building and behaving exactly as before without touching them. When
    // false, SessionRelease()/release_sessions_for_alloc_id()/
    // reap_idle_sessions() all take the original immediate-release code path
    // unconditionally; SessionRenewLease()/TensorReadComplete()/poll_reclaim()
    // are no-ops. See config::ENABLE_SAFE_RECLAIM_DEFAULT.
    AcceleratorSessionManager(DeviceManager& device_mgr, std::unique_ptr<AcceleratorBackend> backend,
                               void* pd, std::string node_uuid, bool enable_safe_reclaim = false);
    ~AcceleratorSessionManager();

    rdma_resource::accel::SessionCreateReply SessionCreate(const rdma_resource::accel::SessionCreateRequest& req);
    rdma_resource::accel::SessionReleaseReply SessionRelease(const rdma_resource::accel::SessionReleaseRequest& req);
    rdma_resource::accel::SessionStatusReply GetSessionStatus(const rdma_resource::accel::SessionStatusRequest& req);

    rdma_resource::accel::MemoryAllocReply MemoryAlloc(const rdma_resource::accel::MemoryAllocRequest& req);
    rdma_resource::accel::MemoryFreeReply MemoryFree(const rdma_resource::accel::MemoryFreeRequest& req);

    rdma_resource::accel::TensorCreateReply TensorCreate(const rdma_resource::accel::TensorCreateRequest& req);
    rdma_resource::accel::TensorReleaseReply TensorRelease(const rdma_resource::accel::TensorReleaseRequest& req);

    rdma_resource::accel::TensorRdmaBindReply TensorRdmaBind(const rdma_resource::accel::TensorRdmaBindRequest& req);
    rdma_resource::accel::TensorCommitH2DReply TensorCommitH2D(const rdma_resource::accel::TensorCommitH2DRequest& req);
    rdma_resource::accel::TensorFetchD2HReply TensorFetchD2H(const rdma_resource::accel::TensorFetchD2HRequest& req);

    rdma_resource::accel::ExecuteReply Execute(const rdma_resource::accel::ExecuteRequest& req);
    rdma_resource::accel::SynchronizeReply Synchronize(const rdma_resource::accel::SynchronizeRequest& req);

    // WBS 15.4 (docs/architecture/framework-adapters-and-engine-cache.md §3.3):
    // TensorRT Engine Cache -- same session_token-gated shape as every RPC
    // above (WBS 14.4 Round 4 R4-01 pattern).
    rdma_resource::accel::AssetRegisterReply AssetRegister(const rdma_resource::accel::AssetRegisterRequest& req);
    rdma_resource::accel::AssetReleaseReply AssetRelease(const rdma_resource::accel::AssetReleaseRequest& req);

    // WBS 17/MON-05 (docs/architecture/accelerator-session-monitoring.md):
    // read-only snapshot of every session on this node, for the Web
    // Monitoring Plane. Never fills session_token (same omission
    // GetSessionStatus already makes for a single session).
    rdma_resource::accel::ListSessionsReply ListSessions(const rdma_resource::accel::ListSessionsRequest& req);

    // WBS 12.3 R3-01 pattern re-applied here: called from
    // NodeAgent::register_to_host() on every (re-)registration so a node
    // that the Host force-reregisters never leaves stale Sessions/handles
    // behind (first boot: no-op, nothing created yet).
    void release_all();

    // WBS 14.4 Round 4 R4-02 (High): Session validated accelerator_alloc_id
    // ownership ONLY once, at SessionCreate time -- if the Host frees that
    // alloc_id and reassigns the same device slot to a different client, the
    // old Session kept operating against the reassigned device with no
    // revalidation. Called from NodeAgent::free_on_node() (the exact point
    // where the Host already notifies this node that alloc_id is gone) so
    // every Session built on it is torn down immediately, the same instant
    // the device slot becomes available for reassignment.
    void release_sessions_for_alloc_id(int accelerator_alloc_id);

    // PAT-01 R2-01/R2-02 fix (docs/verification/accelerator-session-safe-
    // reclaim/round-2-concurrency.md). Caller: NodeAgent::free_on_node(),
    // BEFORE calling device_mgr_->free_by_alloc_id() -- freeing that
    // DeviceManager slot while a session still references it is exactly the
    // device-slot/RDMA-MR exclusivity violation R2-01 found (and R2-02's
    // collateral-quarantine consequence).
    //
    // If no session currently references accelerator_alloc_id, returns false
    // and does nothing -- the caller must free the device slot itself,
    // immediately, same as always (plain memory/NPU/FPGA frees, or a GPU
    // alloc_id whose session was already fully reclaimed).
    //
    // If a session DOES reference it, returns true and ensures that
    // session ends up with notify_on_finish=true, regardless of whether it
    // was already draining for some OTHER reason first (an explicit
    // SessionRelease the client correctly called just before FreeResource,
    // or reap_idle_sessions()/lease-expiry already revoking it) -- in every
    // case poll_reclaim() is now guaranteed to report accelerator_alloc_id
    // back once that session is actually reclaimed (success or
    // DRAIN_TIMEOUT_MS quarantine), so heartbeat_loop()'s existing
    // free_slot_and_report() frees the DeviceManager slot only then (same
    // mechanism idle-timeout/lease-expiry already use). Does NOT restart an
    // already-running drain (revoke_started_at/generation untouched) -- only
    // flips notify_on_finish if it wasn't already true.
    bool defer_device_free_for_alloc_id(int accelerator_alloc_id);

    // WBS 14.4 Round 5 R5-05 (High): a Session that never reaches
    // SessionRelease/FreeResource (client crashed before cleanup, a request
    // was malformed and the client gave up without freeing, etc.) held its
    // RDMA MR/tensors/assets forever -- node_agent restart was the only
    // recovery for those. Call this periodically (NodeAgent's existing
    // heartbeat thread, no new thread needed) to reap any session idle
    // longer than `idle_timeout`. "Idle" = no authenticated RPC touched it
    // (see authenticate_session_locked(), which stamps last_activity on
    // every successful lookup) -- a session under active, if slow, use is
    // never reaped just because one single operation takes a while, since
    // each call's own entry/exit both count as activity.
    //
    // WBS E2E-14 (docs/tests/CAT_DOG_E2E_GAP_ANALYSIS.md): R5-05's own fix
    // only ever released the Session-layer state above -- it never freed
    // the underlying GPU/NPU/FPGA device slot (DeviceManager, Node-local)
    // or told Host its allocation is gone (Host's ResourceDB, found still
    // ACTIVE forever otherwise) -- a real leak the original fix's own
    // comment claimed was closed but wasn't, caught by the Cat/Dog E2E's
    // Failure Recovery test (test_failure.py TEST-08b) actually abandoning
    // a session and checking the allocation afterward. Returns each reaped
    // session's accelerator_alloc_id so the caller (NodeAgent::heartbeat_loop())
    // can release the device slot and call GrpcHostClient::report_allocation_
    // failure() (WBS 7.3's existing, previously-never-called mechanism for
    // exactly this "Node notices on its own, unprompted" case).
    std::vector<int> reap_idle_sessions(std::chrono::milliseconds idle_timeout);

    // PAT-01 (docs/patent/PAT01_STATE_MACHINE.md §3/§5, additive/PROPOSED).
    // SessionRenewLease/TensorReadComplete: thin RPC bodies, same shape as
    // every other RPC method above. No-ops (STATUS_OK) when
    // enable_safe_reclaim_ is false.
    rdma_resource::accel::SessionRenewLeaseReply SessionRenewLease(const rdma_resource::accel::SessionRenewLeaseRequest& req);
    rdma_resource::accel::TensorReadCompleteReply TensorReadComplete(const rdma_resource::accel::TensorReadCompleteRequest& req);

    // Call periodically from the same thread/cadence as reap_idle_sessions()
    // (NodeAgent::heartbeat_loop()). Always safe to call even when
    // enable_safe_reclaim_ is false -- it is a no-op in that mode (returns an
    // empty vector immediately, does not touch sessions_/tensors_/mutex_
    // beyond acquiring and releasing the lock). When enabled, this is where
    // §3's lease-expiry check and §5's DRAINING->INVALIDATING/QUARANTINED
    // advancement actually happen (both are "pull", not "push" -- no new
    // thread, no condition_variable, see design doc §0.3). Returns the
    // accelerator_alloc_id of every session whose resources finished being
    // reclaimed (RELEASED or QUARANTINED) THIS call, but ONLY for sessions
    // that reached REVOKING via reap_idle_sessions()/reap_expired_leases()
    // (i.e. Node decided independently that the client is presumed gone) --
    // exactly mirroring reap_idle_sessions()'s existing contract, so the
    // caller can device_mgr_->free_by_alloc_id()+report_allocation_failure()
    // the same way. A session revoked via an explicit SessionRelease RPC or
    // release_sessions_for_alloc_id() (Host already notified / already
    // freeing the device slot itself) is deliberately NOT included here --
    // see PAT01_STATE_MACHINE.md implementation notes for why conflating the
    // two would double-handle the device slot.
    std::vector<int> poll_reclaim();

    // WBS 16.2 (docs/architecture/accelerator-telemetry-integration.md):
    // per-device GPU telemetry (collected here, not in NodeAgent, so
    // backend_ stays encapsulated the same way every other access to it
    // already is) plus cumulative Execute() count/latency across both
    // opcodes. Snapshot, not a delta -- same convention as RdmaLiveCounters.
    struct GpuTelemetrySnapshot { int device_id; GpuTelemetry telemetry; };
    struct AccelTelemetrySnapshot {
        std::vector<GpuTelemetrySnapshot> gpu;
        uint64_t execute_count = 0;
        uint64_t execute_total_micros = 0;
        // Web Monitoring Plane Monitor 기능 -- see .proto AcceleratorLiveTelemetry comment.
        uint64_t session_create_count = 0;
        uint64_t session_create_total_micros = 0;
        uint64_t asset_register_count = 0;
        uint64_t asset_register_total_micros = 0;
    };
    AccelTelemetrySnapshot collect_telemetry();

private:
    // PAT-01 (docs/patent/PAT01_STATE_MACHINE.md §1, additive/PROPOSED,
    // internal only -- never serialized). Session-level reclaim state reuses
    // the existing rdma_resource::accel::SessionState enum directly (its
    // SESSION_REVOKING/DRAINING/INVALIDATING/QUARANTINED values, added in the
    // same PAT-01 change) instead of a second parallel enum -- Tensor/Memory
    // need their own type here because, unlike Session, they have no
    // corresponding proto field to begin with (Ponytail: no duplicate enum).
    // Only two values needed: INVALIDATING is handled in one locked pass per
    // entry (try to free -> erase on success, no need to persist an
    // in-between marker), and a successfully RELEASED entry is simply erased
    // from tensors_/memory_ rather than kept around with a terminal marker.
    enum class ReclaimState : uint8_t { kActive, kQuarantined };

    struct SessionEntry {
        std::string client_id;
        std::string token; // WBS 14.4 Round 4 R4-01 (Critical) -- see .proto session_token comment
        int accelerator_alloc_id;
        int device_id;
        rdma_resource::accel::BackendType backend_type;
        rdma_resource::accel::SessionState state;
        uint64_t generation;
        StreamHandle stream = kInvalidStreamHandle;
        std::vector<std::string> memory_handles;
        std::vector<std::string> tensor_ids;
        std::vector<std::string> asset_ids; // WBS 15.4
        std::chrono::steady_clock::time_point last_activity = std::chrono::steady_clock::now();
        // PAT-01 additions below -- all inert (never read) when
        // enable_safe_reclaim_ is false; see accelerator_session_manager.h
        // constructor comment and PAT01_STATE_MACHINE.md §1/§3/§5.
        uint32_t in_flight_unlocked_ops = 0;    // AssetRegister()/Execute(OP_TRT_ENGINE_EXECUTE) unlock-section fencing + GPU-completion proxy (design §4.4)
        std::chrono::steady_clock::time_point lease_deadline;      // monotonic hard cap, set at SessionCreate (design §3)
        std::chrono::steady_clock::time_point revoke_started_at;   // set on entering REVOKING, for DRAIN_TIMEOUT_MS (design §5.2)
        bool notify_on_finish = false; // true only if revoked via reap_idle_sessions()/reap_expired_leases() -- see poll_reclaim() comment
    };
    struct MemoryEntry {
        DeviceHandle backend_handle;
        int device_id;
        uint64_t size;
        uint64_t generation;
        std::string session_id;
        ReclaimState reclaim_state = ReclaimState::kActive; // PAT-01, Quarantine unit (design §7)
    };
    struct TensorEntry {
        std::string memory_handle;
        std::string dtype;
        std::vector<int64_t> shape, stride;
        uint64_t generation;
        std::string session_id;
        void* bounce_addr = nullptr;
        MemoryRegionInfo bounce_mr;
        bool bounce_registered = false;
        ReclaimState reclaim_state = ReclaimState::kActive; // PAT-01, Quarantine unit (design §7)
        uint32_t active_rdma_ops = 0; // PAT-01 -- approximate, control-plane proxy, not wire completion (design §4.2)
        // PAT-01 Round 3 R3-01 fix (docs/verification/accelerator-session-safe-reclaim/
        // round-3-rdma-failure.md): true from the moment TensorRdmaBind()'s
        // one-time, first-bind active_rdma_ops+=1 happens, until whichever of
        // TensorCommitH2D()/TensorFetchD2H() is called *first* afterwards.
        // That first call consumes (clears) this flag WITHOUT itself re-arming
        // the counter -- it is simply closing the single credit Bind opened,
        // identical to this tensor's pre-fix behavior. Every TensorFetchD2H()
        // call *after* that point independently arms its own +1 (this is the
        // actual fix: a second, third, ... D2H fetch cycle on an
        // already-bound tensor used to be invisible to poll_reclaim(), since
        // nothing ever re-armed the counter past the first cycle). Keeps
        // bind's "MR is live" meaning (bounce_registered) strictly separate
        // from the "RDMA op currently outstanding" count (active_rdma_ops),
        // per the design's own intended separation (PAT01_STATE_MACHINE.md §1).
        bool bind_credit_open = false;
    };
    // WBS 15.4: a registered TensorRT engine (this PoC's only CompiledAsset
    // kind). `framework` is carried through unvalidated -- purely informational,
    // same as AcceleratorSession.client_id.
    struct AssetEntry {
        EngineHandle backend_handle;
        int device_id;
        std::string session_id;
        std::string framework;
        ReclaimState reclaim_state = ReclaimState::kActive; // PAT-01 -- design §5.2 prose covers asset
                                                             // quarantine but its §1 struct listing omitted
                                                             // this field; added here for consistency with
                                                             // MemoryEntry/TensorEntry (see STEP 3 report).
    };

    // Releases a single session's every memory_handle/tensor_id and the
    // session entry itself -- shared by SessionRelease(), the FAILED path,
    // and release_all(). Caller must already hold mutex_.
    void release_session_locked(const std::string& session_id);
    void release_tensor_locked(const std::string& tensor_id);
    void release_memory_locked(const std::string& memory_handle);
    void release_asset_locked(const std::string& asset_id);
    std::string next_id_locked(const char* prefix);
    static std::string generate_session_token();

    // Looks up session_id, then checks session_token (STATUS_NOT_FOUND if the
    // session doesn't exist, STATUS_INVALID_REQUEST if the token doesn't
    // match -- same two-step distinction host_agent.cpp's ownership_key check
    // already makes). Returns nullptr on failure with *out_status/*out_message
    // set; caller must already hold mutex_ and must not use the returned
    // pointer past any call that could erase the entry.
    SessionEntry* authenticate_session_locked(const std::string& session_id, const std::string& token,
                                               rdma_resource::StatusCode& out_status, std::string& out_message);

    // PAT-01 (docs/patent/PAT01_STATE_MACHINE.md §5, additive/PROPOSED). Only
    // ever called when enable_safe_reclaim_ is true. Caller must hold mutex_.
    // begin_revoke_locked(): Phase 1 (Revoke) -- bumps generation, moves the
    // session straight to DRAINING (design §5.2: "같은 호출 안에서 즉시 전이").
    // `notify_on_finish` controls whether poll_reclaim() later reports this
    // session's accelerator_alloc_id back to the caller once reclaimed -- see
    // poll_reclaim()'s header comment for which triggers pass true/false.
    void begin_revoke_locked(const std::string& session_id, bool notify_on_finish);

    // Phase 2 (Invalidate, design §5.2). `attempt_backend_free`=false is the
    // DRAIN_TIMEOUT_MS path (§7.1 case 1): quarantines every resource WITHOUT
    // calling the backend at all, because a timeout means the in-flight/
    // pending-RDMA counters never reached zero -- attempting a real free in
    // that state is exactly the unsafe condition this design exists to avoid.
    // `attempt_backend_free`=true is the normal drain-succeeded path: calls
    // RdmaMemoryManager::deregister_region()/backend_->free()/release_engine()
    // and quarantines only the resources that themselves report failure
    // (§7.1 case 2). Returns true if anything under this session ended up
    // QUARANTINED. Caller (poll_reclaim()) erases the Session entry
    // regardless of this return value -- see that method's deviation note
    // for why (differs from design §5.2's literal "keep the Session entry
    // for QUARANTINED visibility").
    bool invalidate_session_locked(SessionEntry& session, bool attempt_backend_free);

    // PAT-01 §3.2: remaining lease time for reporting via AcceleratorSession.
    // lease_expires_ms (field 8, previously dead -- see Gap Analysis Q7).
    // Only called when enable_safe_reclaim_ is true (see call sites) --
    // otherwise this field stays exactly as unset as it always was.
    int64_t lease_remaining_ms_locked(const SessionEntry& s) const;

    // WBS 16.2: adds (now - t0) to the cumulative execute_count_/
    // execute_total_micros_ atomics. Deliberately callable without holding
    // mutex_ (and in fact called right after Execute() unlocks it around the
    // slow TensorRT path) -- these two counters are the only state this
    // touches, and they're atomics for exactly this reason.
    void record_execute_latency(std::chrono::steady_clock::time_point t0);

    DeviceManager& device_mgr_;
    std::unique_ptr<AcceleratorBackend> backend_;
    void* pd_;
    std::string node_uuid_;
    bool enable_safe_reclaim_; // PAT-01, see constructor comment

    std::mutex mutex_;
    std::map<std::string, SessionEntry> sessions_;
    std::map<std::string, MemoryEntry> memory_;
    std::map<std::string, TensorEntry> tensors_;
    std::map<std::string, AssetEntry> assets_;
    uint64_t next_id_ = 1;

    // WBS 16.2: atomics, not mutex_-protected -- Execute() already runs this
    // on its hot path and collect_telemetry() (called from the heartbeat
    // thread) must never contend with it for the big mutex_.
    std::atomic<uint64_t> execute_count_{0};
    std::atomic<uint64_t> execute_total_micros_{0};

    // Web Monitoring Plane Monitor 기능 -- SessionCreate()의 backend_->create_stream()
    // 호출 하나, AssetRegister()의 backend_->register_engine() 호출 하나만 측정(Execute()의
    // execute_count_/execute_total_micros_와 동일한 "실제 backend 작업 시간만" 관례).
    LatencyCounter session_create_latency_;
    LatencyCounter asset_register_latency_;
};
