#include "accelerator_session_manager.h"
#include "config.h"
#include "device_manager.h"
#include "log.h"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <sys/random.h>

using namespace rdma_resource::accel;
using rdma_resource::StatusCode;

AcceleratorSessionManager::AcceleratorSessionManager(DeviceManager& device_mgr,
                                                       std::unique_ptr<AcceleratorBackend> backend,
                                                       void* pd, std::string node_uuid,
                                                       bool enable_safe_reclaim)
    : device_mgr_(device_mgr), backend_(std::move(backend)), pd_(pd), node_uuid_(std::move(node_uuid)),
      enable_safe_reclaim_(enable_safe_reclaim) {
    if (enable_safe_reclaim_) {
        LOG_WARN("AcceleratorSessionManager", "PAT-01 ENABLE_SAFE_RECLAIM is ON -- two-phase safe reclaim "
                 "(REVOKING/DRAINING/INVALIDATING/QUARANTINED) is active. This path has not yet completed "
                 "Red/Blue verification (CLAUDE.md Definition of Done) -- see docs/patent/PAT01_STATE_MACHINE.md");
    }
    if (!backend_->init()) {
        LOG_WARN("AcceleratorSessionManager", "backend init() failed -- SessionCreate will reject "
                 "every request until a working backend is available");
    }
}

AcceleratorSessionManager::~AcceleratorSessionManager() { release_all(); }

std::string AcceleratorSessionManager::next_id_locked(const char* prefix) {
    return std::string(prefix) + std::to_string(next_id_++);
}

// WBS 14.4 Round 4 R4-01 (Critical): same getrandom()-direct approach as
// host_agent.cpp's generate_ownership_key() fix (ERR-023/DEC-024) -- no PRNG
// seed to recover, no state reused across calls.
std::string AcceleratorSessionManager::generate_session_token() {
    unsigned char buf[16];
    size_t filled = 0;
    while (filled < sizeof(buf)) {
        ssize_t n = getrandom(buf + filled, sizeof(buf) - filled, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            LOG_ERROR("AcceleratorSessionManager", "getrandom() failed: " << strerror(errno));
            continue;
        }
        filled += static_cast<size_t>(n);
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (unsigned char b : buf) oss << std::setw(2) << static_cast<unsigned int>(b);
    return oss.str();
}

AcceleratorSessionManager::SessionEntry* AcceleratorSessionManager::authenticate_session_locked(
        const std::string& session_id, const std::string& token,
        StatusCode& out_status, std::string& out_message) {
    auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
        out_status = StatusCode::STATUS_NOT_FOUND;
        out_message = "session_id=" + session_id + " not found";
        return nullptr;
    }
    if (it->second.token != token) {
        out_status = StatusCode::STATUS_INVALID_REQUEST;
        out_message = "session_token does not match session_id=" + session_id;
        return nullptr;
    }
    it->second.last_activity = std::chrono::steady_clock::now();
    return &it->second;
}

void AcceleratorSessionManager::release_memory_locked(const std::string& memory_handle) {
    auto it = memory_.find(memory_handle);
    if (it == memory_.end()) return;
    backend_->free(it->second.backend_handle);
    memory_.erase(it);
}

void AcceleratorSessionManager::release_tensor_locked(const std::string& tensor_id) {
    auto it = tensors_.find(tensor_id);
    if (it == tensors_.end()) return;
    if (it->second.bounce_registered) {
        // PAT-01 (Gap Analysis Q10): log-only here -- this is the BASELINE
        // immediate-release path (used when enable_safe_reclaim_ is false,
        // and unconditionally by release_all()/the FAILED path regardless of
        // the flag). It deletes the buffer unconditionally either way,
        // exactly as before; Quarantine-on-failure only exists on the
        // enable_safe_reclaim_=true path (invalidate_session_locked()).
        if (!RdmaMemoryManager::deregister_region(it->second.bounce_mr)) {
            LOG_ERROR("AcceleratorSessionManager", "release_tensor_locked: deregister_region failed for tensor_id="
                      << tensor_id << " (proceeding with delete[] regardless, as before PAT-01)");
        }
        delete[] static_cast<unsigned char*>(it->second.bounce_addr);
    }
    tensors_.erase(it);
}

void AcceleratorSessionManager::release_asset_locked(const std::string& asset_id) {
    auto it = assets_.find(asset_id);
    if (it == assets_.end()) return;
    backend_->release_engine(it->second.backend_handle);
    assets_.erase(it);
}

void AcceleratorSessionManager::release_session_locked(const std::string& session_id) {
    auto it = sessions_.find(session_id);
    if (it == sessions_.end()) return;
    for (const auto& aid : it->second.asset_ids) release_asset_locked(aid);
    for (const auto& tid : it->second.tensor_ids) release_tensor_locked(tid);
    for (const auto& mh : it->second.memory_handles) release_memory_locked(mh);
    if (it->second.stream != kInvalidStreamHandle) backend_->destroy_stream(it->second.stream);
    sessions_.erase(it);
}

void AcceleratorSessionManager::release_all() {
    std::lock_guard<std::mutex> lk(mutex_);
    std::vector<std::string> ids;
    for (auto& kv : sessions_) ids.push_back(kv.first);
    for (const auto& id : ids) {
        LOG_INFO("AcceleratorSessionManager", "release_all: released orphaned session_id=" << id);
        release_session_locked(id);
    }
}

std::vector<int> AcceleratorSessionManager::reap_idle_sessions(std::chrono::milliseconds idle_timeout) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto now = std::chrono::steady_clock::now();
    std::vector<std::string> ids;
    for (auto& kv : sessions_) {
        if (now - kv.second.last_activity > idle_timeout) ids.push_back(kv.first);
    }
    std::vector<int> reaped_alloc_ids;
    reaped_alloc_ids.reserve(ids.size());
    for (const auto& id : ids) {
        auto it = sessions_.find(id);
        int alloc_id = (it != sessions_.end()) ? it->second.accelerator_alloc_id : -1;
        LOG_WARN("AcceleratorSessionManager", "reap_idle_sessions: session_id=" << id
                 << " accelerator_alloc_id=" << alloc_id << " idle longer than " << idle_timeout.count()
                 << "ms, releasing (client likely crashed/disconnected before SessionRelease)");
        if (!enable_safe_reclaim_) {
            release_session_locked(id);
            if (alloc_id >= 0) reaped_alloc_ids.push_back(alloc_id);
            continue;
        }
        // PAT-01: hand off to begin_revoke_locked()/poll_reclaim() instead of
        // releasing immediately -- the caller gets this alloc_id back later
        // from poll_reclaim(), once the resource is ACTUALLY reclaimed
        // (design §5), not from this call's return value. reaped_alloc_ids
        // stays empty in this mode by construction.
        if (it != sessions_.end() && it->second.state != rdma_resource::accel::SESSION_REVOKING &&
            it->second.state != rdma_resource::accel::SESSION_DRAINING &&
            it->second.state != rdma_resource::accel::SESSION_INVALIDATING) {
            begin_revoke_locked(id, /*notify_on_finish=*/true);
        }
    }
    return reaped_alloc_ids;
}

void AcceleratorSessionManager::begin_revoke_locked(const std::string& session_id, bool notify_on_finish) {
    auto it = sessions_.find(session_id);
    if (it == sessions_.end()) return;
    SessionEntry& s = it->second;
    s.generation += 1; // PAT-01 §2.3 -- the only increment point in this whole class
    s.revoke_started_at = std::chrono::steady_clock::now();
    s.notify_on_finish = notify_on_finish;
    s.state = rdma_resource::accel::SESSION_DRAINING; // REVOKING collapses into DRAINING in the same call (design §5.2)
    LOG_WARN("AcceleratorSessionManager", "PAT-01 REVOKE->DRAIN session_id=" << session_id
             << " accelerator_alloc_id=" << s.accelerator_alloc_id << " generation=" << s.generation
             << " notify_on_finish=" << notify_on_finish);
}

bool AcceleratorSessionManager::invalidate_session_locked(SessionEntry& session, bool attempt_backend_free) {
    bool any_quarantined = false;
    for (const auto& tid : session.tensor_ids) {
        auto tit = tensors_.find(tid);
        if (tit == tensors_.end()) continue;
        if (!attempt_backend_free) {
            tit->second.reclaim_state = ReclaimState::kQuarantined;
            any_quarantined = true;
            continue;
        }
        bool ok = true;
        if (tit->second.bounce_registered) ok = RdmaMemoryManager::deregister_region(tit->second.bounce_mr);
        if (ok) {
            if (tit->second.bounce_registered) delete[] static_cast<unsigned char*>(tit->second.bounce_addr);
            tensors_.erase(tit);
        } else {
            // Keep bounce_addr/bounce_mr -- do not delete[] -- the HCA may
            // still reference this memory if ibv_dereg_mr() itself failed
            // (design §5.2/§7.1 case 2).
            tit->second.reclaim_state = ReclaimState::kQuarantined;
            any_quarantined = true;
        }
    }
    for (const auto& mh : session.memory_handles) {
        auto mit = memory_.find(mh);
        if (mit == memory_.end()) continue;
        if (!attempt_backend_free) {
            mit->second.reclaim_state = ReclaimState::kQuarantined;
            any_quarantined = true;
            continue;
        }
        // AcceleratorBackend::free() is void -- the backend interface has no
        // failure signal today (PAT-01 §5.2 assumed one; it does not exist in
        // accelerator_backend.h). Treat as always-succeeding, matching the
        // pre-PAT-01 behavior. Extending AcceleratorBackend to report failure
        // is out of this change's approved scope.
        backend_->free(mit->second.backend_handle);
        memory_.erase(mit);
    }
    for (const auto& aid : session.asset_ids) {
        auto ait = assets_.find(aid);
        if (ait == assets_.end()) continue;
        if (!attempt_backend_free) {
            ait->second.reclaim_state = ReclaimState::kQuarantined;
            any_quarantined = true;
            continue;
        }
        // Same AcceleratorBackend limitation as backend_->free() above --
        // release_engine() is void, no failure signal available.
        backend_->release_engine(ait->second.backend_handle);
        assets_.erase(ait);
    }
    // R5-02 (Round 5 Blue Team fix, CONFIRMED): the stream is the one piece of
    // per-session backend state the attempt_backend_free-gated blocks above do
    // NOT cover -- Execute(OP_TRT_ENGINE_EXECUTE) captures session.stream and
    // passes it into backend_->execute_engine(stream, ...) while
    // AcceleratorSessionManager::mutex_ is unlocked (Round 2 R2-01), so on the
    // !attempt_backend_free (DRAIN_TIMEOUT_MS) path we cannot assume the
    // stream is not still genuinely in flight. Apply the exact same "don't
    // touch anything we're not sure is done" rule the tensor/memory/asset
    // blocks above already apply: quarantine the handle (leak it, burn this
    // GPU slot via quarantine_slot() below -- same already-accepted
    // no-un-quarantine-API trade-off as the other resource kinds) instead of
    // racing a destroy_stream() against an in-flight execute_engine() call on
    // the same handle.
    if (session.stream != kInvalidStreamHandle) {
        if (!attempt_backend_free) {
            any_quarantined = true;
        } else {
            backend_->destroy_stream(session.stream); // best-effort -- release_session_locked() doesn't check this return value either
            session.stream = kInvalidStreamHandle;
        }
    }
    if (any_quarantined) {
        device_mgr_.quarantine_slot(ResourceType::GPU, session.device_id);
        LOG_ERROR("AcceleratorSessionManager", "PAT-01 QUARANTINE accelerator_alloc_id="
                  << session.accelerator_alloc_id << " device_id=" << session.device_id
                  << " attempt_backend_free=" << attempt_backend_free
                  << " -- one or more resources could not be safely reclaimed");
    }
    return any_quarantined;
}

int64_t AcceleratorSessionManager::lease_remaining_ms_locked(const SessionEntry& s) const {
    auto now = std::chrono::steady_clock::now();
    if (s.lease_deadline <= now) return 0;
    return std::chrono::duration_cast<std::chrono::milliseconds>(s.lease_deadline - now).count();
}

std::vector<int> AcceleratorSessionManager::poll_reclaim() {
    std::vector<int> finished_alloc_ids;
    if (!enable_safe_reclaim_) return finished_alloc_ids;
    std::lock_guard<std::mutex> lk(mutex_);
    auto now = std::chrono::steady_clock::now();

    // §3.2 lease-expiry check.
    // Red/Blue Round 1 R1-02 fix: SESSION_FAILED added to this filter.
    // §3.1 promises the lease is a hard cap "활동 여부와 무관" (independent of
    // activity) -- but SESSION_FAILED (set by TensorCommitH2D/TensorFetchD2H/
    // Execute/Synchronize on a backend failure, reachable regardless of
    // enable_safe_reclaim_) was previously excluded here, so a FAILED session
    // was bounded only by the 60s idle timeout (reap_idle_sessions(), which
    // last_activity-stamping RPCs like GetSessionStatus can keep pushing out
    // indefinitely), not by this hard cap. lease_deadline is already stamped
    // at SessionCreate() whenever enable_safe_reclaim_ is true, independent of
    // later state, so reusing it here for FAILED sessions needs no new field.
    std::vector<std::string> expired;
    for (auto& kv : sessions_) {
        if ((kv.second.state == rdma_resource::accel::SESSION_ACTIVE ||
             kv.second.state == rdma_resource::accel::SESSION_READY ||
             kv.second.state == rdma_resource::accel::SESSION_FAILED) &&
            kv.second.lease_deadline != std::chrono::steady_clock::time_point() && now > kv.second.lease_deadline) {
            expired.push_back(kv.first);
        }
    }
    for (const auto& id : expired) {
        LOG_WARN("AcceleratorSessionManager", "PAT-01 lease expired session_id=" << id);
        begin_revoke_locked(id, /*notify_on_finish=*/true);
    }

    // §5.2 DRAINING exit check.
    std::vector<std::string> draining_ids;
    for (auto& kv : sessions_) {
        if (kv.second.state == rdma_resource::accel::SESSION_DRAINING) draining_ids.push_back(kv.first);
    }
    for (const auto& id : draining_ids) {
        auto it = sessions_.find(id);
        if (it == sessions_.end()) continue;
        SessionEntry& s = it->second;
        bool in_flight = s.in_flight_unlocked_ops > 0;
        bool pending_rdma = false;
        for (const auto& tid : s.tensor_ids) {
            auto tit = tensors_.find(tid);
            if (tit != tensors_.end() && tit->second.active_rdma_ops > 0) { pending_rdma = true; break; }
        }
        bool timed_out = (now - s.revoke_started_at) > std::chrono::milliseconds(config::DRAIN_TIMEOUT_MS);

        if (!in_flight && !pending_rdma) {
            s.state = rdma_resource::accel::SESSION_INVALIDATING;
            int alloc_id = s.accelerator_alloc_id;
            bool notify = s.notify_on_finish;
            invalidate_session_locked(s, /*attempt_backend_free=*/true);
            LOG_INFO("AcceleratorSessionManager", "PAT-01 session_id=" << id << " drained and invalidated");
            // Deviation from design §5.2's literal text (see
            // invalidate_session_locked()'s header comment): the Session
            // entry is erased here even if some resource under it ended up
            // QUARANTINED. Keeping it alive would require every other RPC
            // handler to treat SESSION_QUARANTINED as unusable too (today
            // only SESSION_FAILED/REVOKING/DRAINING/INVALIDATING are
            // checked) -- reopening exactly the "stale credential still
            // accepted" class of problem §6 exists to close. QUARANTINED
            // Tensor/Memory/Asset entries themselves still survive in their
            // own maps (tensors_/memory_/assets_) independent of this erase.
            sessions_.erase(it);
            if (notify) finished_alloc_ids.push_back(alloc_id);
        } else if (timed_out) {
            int alloc_id = s.accelerator_alloc_id;
            bool notify = s.notify_on_finish;
            invalidate_session_locked(s, /*attempt_backend_free=*/false);
            LOG_ERROR("AcceleratorSessionManager", "PAT-01 session_id=" << id
                      << " DRAIN_TIMEOUT_MS exceeded -- quarantined without attempting backend free");
            sessions_.erase(it);
            if (notify) finished_alloc_ids.push_back(alloc_id);
        }
        // else: stays DRAINING, re-checked next poll_reclaim() call.
    }
    return finished_alloc_ids;
}

rdma_resource::accel::SessionRenewLeaseReply AcceleratorSessionManager::SessionRenewLease(
        const rdma_resource::accel::SessionRenewLeaseRequest& req) {
    rdma_resource::accel::SessionRenewLeaseReply reply;
    std::lock_guard<std::mutex> lk(mutex_);
    if (!enable_safe_reclaim_) {
        reply.set_status(StatusCode::STATUS_OK);
        reply.set_lease_remaining_ms(0); // no lease tracked in this mode -- not a measured value, see Gap Analysis Q7
        return reply;
    }
    StatusCode st; std::string msg;
    SessionEntry* session = authenticate_session_locked(req.session_id(), req.session_token(), st, msg);
    if (!session) { reply.set_status(st); reply.set_message(msg); return reply; }
    session->lease_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(config::ACCEL_SESSION_LEASE_MS);
    reply.set_status(StatusCode::STATUS_OK);
    reply.set_lease_remaining_ms(lease_remaining_ms_locked(*session));
    return reply;
}

rdma_resource::accel::TensorReadCompleteReply AcceleratorSessionManager::TensorReadComplete(
        const rdma_resource::accel::TensorReadCompleteRequest& req) {
    rdma_resource::accel::TensorReadCompleteReply reply;
    std::lock_guard<std::mutex> lk(mutex_);
    if (!enable_safe_reclaim_) {
        reply.set_status(StatusCode::STATUS_OK); // no-op -- active_rdma_ops isn't read by anything in this mode
        return reply;
    }
    StatusCode st; std::string msg;
    if (!authenticate_session_locked(req.session_id(), req.session_token(), st, msg)) {
        reply.set_status(st); reply.set_message(msg);
        return reply;
    }
    auto tit = tensors_.find(req.tensor_id());
    if (tit == tensors_.end() || tit->second.session_id != req.session_id()) {
        reply.set_status(StatusCode::STATUS_NOT_FOUND);
        reply.set_message("tensor_id does not belong to this session (or does not exist)");
        return reply;
    }
    if (tit->second.active_rdma_ops > 0) tit->second.active_rdma_ops -= 1;
    reply.set_status(StatusCode::STATUS_OK);
    return reply;
}

void AcceleratorSessionManager::record_execute_latency(std::chrono::steady_clock::time_point t0) {
    auto micros = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count();
    execute_count_.fetch_add(1, std::memory_order_relaxed);
    execute_total_micros_.fetch_add(static_cast<uint64_t>(micros), std::memory_order_relaxed);
}

AcceleratorSessionManager::AccelTelemetrySnapshot AcceleratorSessionManager::collect_telemetry() {
    AccelTelemetrySnapshot snap;
    snap.execute_count = execute_count_.load(std::memory_order_relaxed);
    snap.execute_total_micros = execute_total_micros_.load(std::memory_order_relaxed);
    auto sc = session_create_latency_.snapshot();
    snap.session_create_count = sc.count;
    snap.session_create_total_micros = sc.total_micros;
    auto ar = asset_register_latency_.snapshot();
    snap.asset_register_count = ar.count;
    snap.asset_register_total_micros = ar.total_micros;
    // backend_->device_count()/get_gpu_telemetry() don't touch sessions_/
    // memory_/tensors_/assets_ -- no need to hold mutex_ here, same reasoning
    // as the atomics above (this runs from NodeAgent's heartbeat thread
    // alongside RPC threads, and must never contend with them for mutex_).
    int n = backend_->device_count();
    for (int i = 0; i < n; ++i) {
        snap.gpu.push_back(GpuTelemetrySnapshot{i, backend_->get_gpu_telemetry(i)});
    }
    return snap;
}

void AcceleratorSessionManager::release_sessions_for_alloc_id(int accelerator_alloc_id) {
    std::lock_guard<std::mutex> lk(mutex_);
    std::vector<std::string> ids;
    for (auto& kv : sessions_) {
        if (kv.second.accelerator_alloc_id == accelerator_alloc_id) ids.push_back(kv.first);
    }
    for (const auto& id : ids) {
        LOG_WARN("AcceleratorSessionManager", "release_sessions_for_alloc_id: accelerator_alloc_id="
                 << accelerator_alloc_id << " was freed on the Host -- tearing down stale session_id=" << id);
        if (!enable_safe_reclaim_) {
            release_session_locked(id);
            continue;
        }
        // PAT-01: Host already knows alloc_id is gone and (by the time this
        // runs) the device slot is already free -- notify_on_finish=false,
        // unlike reap_idle_sessions()/lease-expiry, which are Node deciding
        // independently. NodeAgent::free_on_node() only reaches this call
        // AFTER defer_device_free_for_alloc_id() below returned false (no
        // live session), so in practice this loop finds nothing for a GPU
        // alloc_id -- kept for the plain-memory-free case and defensively.
        auto it = sessions_.find(id);
        if (it != sessions_.end() && it->second.state != rdma_resource::accel::SESSION_REVOKING &&
            it->second.state != rdma_resource::accel::SESSION_DRAINING &&
            it->second.state != rdma_resource::accel::SESSION_INVALIDATING) {
            begin_revoke_locked(id, /*notify_on_finish=*/false);
        }
    }
}

bool AcceleratorSessionManager::defer_device_free_for_alloc_id(int accelerator_alloc_id) {
    std::lock_guard<std::mutex> lk(mutex_);
    for (auto& kv : sessions_) {
        if (kv.second.accelerator_alloc_id != accelerator_alloc_id) continue;
        SessionEntry& s = kv.second;
        if (s.state != rdma_resource::accel::SESSION_REVOKING &&
            s.state != rdma_resource::accel::SESSION_DRAINING &&
            s.state != rdma_resource::accel::SESSION_INVALIDATING) {
            // Not draining yet at all (e.g. SessionRelease was skipped
            // entirely, R2-01's scenario) -- start the drain now, flagged so
            // poll_reclaim() reports it back once finished.
            begin_revoke_locked(kv.first, /*notify_on_finish=*/true);
            LOG_WARN("AcceleratorSessionManager", "defer_device_free_for_alloc_id: accelerator_alloc_id="
                     << accelerator_alloc_id << " session_id=" << kv.first
                     << " had no prior SessionRelease -- starting drain now (PAT-01 R2-01/R2-02 fix)");
        } else if (!s.notify_on_finish) {
            // Already draining for some OTHER reason (an explicit
            // SessionRelease the client correctly called just before
            // FreeResource, or reap_idle_sessions()/lease-expiry) with
            // notify_on_finish still false from that original trigger --
            // flip it to true so poll_reclaim() does not silently finish
            // this session WITHOUT ever telling heartbeat_loop() to free the
            // device slot. Deliberately does NOT call begin_revoke_locked()
            // again -- that would bump generation and reset
            // revoke_started_at, restarting DRAIN_TIMEOUT_MS's clock for no
            // reason.
            s.notify_on_finish = true;
            LOG_WARN("AcceleratorSessionManager", "defer_device_free_for_alloc_id: accelerator_alloc_id="
                     << accelerator_alloc_id << " session_id=" << kv.first
                     << " already draining -- marked notify_on_finish=true so its device slot free is "
                        "reported back instead of silently dropped (PAT-01 R2-01/R2-02 fix)");
        }
        return true;
    }
    return false;
}

SessionCreateReply AcceleratorSessionManager::SessionCreate(const SessionCreateRequest& req) {
    SessionCreateReply reply;
    if (req.backend_type() != BACKEND_CUDA) {
        reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
        reply.set_message("only BACKEND_CUDA is implemented");
        return reply;
    }
    int device_id = -1;
    if (!device_mgr_.find_device_for_alloc(ResourceType::GPU, req.accelerator_alloc_id(), device_id)) {
        reply.set_status(StatusCode::STATUS_NOT_FOUND);
        reply.set_message("accelerator_alloc_id=" + std::to_string(req.accelerator_alloc_id())
                           + " is not a live GPU allocation on this node");
        return reply;
    }

    std::lock_guard<std::mutex> lk(mutex_);
    // WBS 14.4 Round 2 R2-01 (Medium): accelerator_alloc_id is a single GPU
    // reservation that design doc §3/§4 intends exactly one Session to open
    // at a time -- without this check, any number of concurrent SessionCreate
    // calls on the same alloc_id all succeeded, each with its own stream and
    // its own uncoordinated view of "this GPU", even though it's nominally
    // exclusive to one holder.
    for (const auto& kv : sessions_) {
        if (kv.second.accelerator_alloc_id == req.accelerator_alloc_id()) {
            reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
            reply.set_message("accelerator_alloc_id=" + std::to_string(req.accelerator_alloc_id())
                               + " already has an open session_id=" + kv.first);
            return reply;
        }
    }
    StreamHandle stream = kInvalidStreamHandle;
    auto create_stream_t0 = std::chrono::steady_clock::now();
    bool stream_ok = backend_->create_stream(device_id, stream);
    session_create_latency_.record(create_stream_t0); // Web Monitoring Plane Monitor 기능
    if (!stream_ok) {
        reply.set_status(StatusCode::STATUS_ERROR);
        reply.set_message("backend create_stream() failed (backend not initialized?)");
        return reply;
    }

    std::string session_id = next_id_locked("SESSION-");
    SessionEntry entry;
    entry.client_id = req.client_id();
    entry.token = generate_session_token();
    entry.accelerator_alloc_id = req.accelerator_alloc_id();
    entry.device_id = device_id;
    entry.backend_type = BACKEND_CUDA;
    entry.state = SESSION_READY; // CREATED->RESERVED->CONFIGURING collapse instantly, design doc §7
    entry.generation = 1;
    entry.stream = stream;
    if (enable_safe_reclaim_) {
        // PAT-01 §3.2 -- only set when the flag is on, so lease_expires_ms
        // stays exactly as unset/unreported as it always was otherwise (see
        // the reply-filling block below and GetSessionStatus()/ListSessions()).
        entry.lease_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(config::ACCEL_SESSION_LEASE_MS);
    }
    sessions_[session_id] = entry;

    reply.set_status(StatusCode::STATUS_OK);
    reply.set_message("session created");
    reply.set_session_token(entry.token);
    auto* s = reply.mutable_session();
    s->set_session_id(session_id);
    s->set_client_id(entry.client_id);
    s->set_node_uuid(node_uuid_);
    s->set_accelerator_alloc_id(entry.accelerator_alloc_id);
    s->set_backend_type(entry.backend_type);
    s->set_state(entry.state);
    s->set_generation(entry.generation);
    s->set_device_id(entry.device_id);
    if (enable_safe_reclaim_) s->set_lease_expires_ms(lease_remaining_ms_locked(entry)); // PAT-01 §3.2
    LOG_INFO("AcceleratorSessionManager", "SESSION CREATED session_id=" << session_id
             << " client_id=" << entry.client_id << " accelerator_alloc_id=" << entry.accelerator_alloc_id
             << " device_id=" << device_id
             << " trace_id=" << req.trace_id()); // PERF-09, opaque passthrough -- logging only
    return reply;
}

SessionReleaseReply AcceleratorSessionManager::SessionRelease(const SessionReleaseRequest& req) {
    SessionReleaseReply reply;
    std::lock_guard<std::mutex> lk(mutex_);
    StatusCode st; std::string msg;
    if (!authenticate_session_locked(req.session_id(), req.session_token(), st, msg)) {
        reply.set_status(st); reply.set_message(msg);
        return reply;
    }
    if (!enable_safe_reclaim_) {
        release_session_locked(req.session_id());
        reply.set_status(StatusCode::STATUS_OK);
        reply.set_message("session released");
        LOG_INFO("AcceleratorSessionManager", "SESSION RELEASED session_id=" << req.session_id());
        return reply;
    }
    // PAT-01 path (design §5): idempotent if already being torn down.
    auto it = sessions_.find(req.session_id());
    if (it != sessions_.end() && (it->second.state == rdma_resource::accel::SESSION_REVOKING ||
                                    it->second.state == rdma_resource::accel::SESSION_DRAINING ||
                                    it->second.state == rdma_resource::accel::SESSION_INVALIDATING)) {
        reply.set_status(StatusCode::STATUS_OK);
        reply.set_message("session is already being reclaimed (PAT-01)");
        return reply;
    }
    begin_revoke_locked(req.session_id(), /*notify_on_finish=*/false);
    reply.set_status(StatusCode::STATUS_OK);
    reply.set_message("session revoke accepted -- safe reclaim in progress (PAT-01)");
    LOG_INFO("AcceleratorSessionManager", "PAT-01 SESSION RELEASE ACCEPTED (async revoke) session_id=" << req.session_id());
    return reply;
}

SessionStatusReply AcceleratorSessionManager::GetSessionStatus(const SessionStatusRequest& req) {
    SessionStatusReply reply;
    std::lock_guard<std::mutex> lk(mutex_);
    StatusCode st; std::string msg;
    SessionEntry* session = authenticate_session_locked(req.session_id(), req.session_token(), st, msg);
    if (!session) { reply.set_status(st); return reply; }
    reply.set_status(StatusCode::STATUS_OK);
    auto* s = reply.mutable_session();
    s->set_session_id(req.session_id());
    s->set_client_id(session->client_id);
    s->set_node_uuid(node_uuid_);
    s->set_accelerator_alloc_id(session->accelerator_alloc_id);
    s->set_backend_type(session->backend_type);
    s->set_state(session->state);
    s->set_generation(session->generation);
    s->set_device_id(session->device_id);
    if (enable_safe_reclaim_) s->set_lease_expires_ms(lease_remaining_ms_locked(*session)); // PAT-01 §3.2
    return reply;
}

ListSessionsReply AcceleratorSessionManager::ListSessions(const ListSessionsRequest&) {
    ListSessionsReply reply;
    std::lock_guard<std::mutex> lk(mutex_);
    for (const auto& [session_id, entry] : sessions_) {
        auto* s = reply.add_sessions();
        s->set_session_id(session_id);
        s->set_client_id(entry.client_id);
        s->set_node_uuid(node_uuid_);
        s->set_accelerator_alloc_id(entry.accelerator_alloc_id);
        s->set_backend_type(entry.backend_type);
        s->set_state(entry.state);
        s->set_generation(entry.generation);
        s->set_device_id(entry.device_id);
        if (enable_safe_reclaim_) s->set_lease_expires_ms(lease_remaining_ms_locked(entry)); // PAT-01 §3.2
    }
    reply.set_status(StatusCode::STATUS_OK);
    return reply;
}

MemoryAllocReply AcceleratorSessionManager::MemoryAlloc(const MemoryAllocRequest& req) {
    MemoryAllocReply reply;
    std::lock_guard<std::mutex> lk(mutex_);
    StatusCode st; std::string msg;
    SessionEntry* session = authenticate_session_locked(req.session_id(), req.session_token(), st, msg);
    if (!session) { reply.set_status(st); reply.set_message(msg); return reply; }
    // PAT-01 (docs/patent/PAT01_STATE_MACHINE.md §5.3): broadened, not a new
    // check -- REVOKING/DRAINING/INVALIDATING are only ever set when
    // enable_safe_reclaim_ is true (begin_revoke_locked()), so this condition
    // is identical to the pre-PAT-01 one whenever the flag is off.
    if (session->state == SESSION_FAILED || session->state == rdma_resource::accel::SESSION_REVOKING ||
        session->state == rdma_resource::accel::SESSION_DRAINING ||
        session->state == rdma_resource::accel::SESSION_INVALIDATING) {
        reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
        reply.set_message("session is FAILED or being safely reclaimed (PAT-01) -- create a new session");
        return reply;
    }

    // WBS 14.4 Round 1/4 R1-02/R4-03 (High): no sanity bound previously
    // existed, and the Mock backend's std::vector allocation can throw
    // (std::bad_alloc/length_error) straight through every layer with
    // nothing catching it -- the exception happened to be swallowed by
    // gRPC's own internal catch-all, but the reply object it then sent back
    // was default-constructed, so `status()` read back as STATUS_OK(0) to a
    // caller that didn't separately check grpc::Status.ok() first. A
    // generous but finite cap plus an explicit try/catch turns this into a
    // clean, documented STATUS_ERROR on both backends instead of relying on
    // an accidental safety net.
    constexpr uint64_t kMaxSingleAllocBytes = 64ull * 1024 * 1024 * 1024; // 64 GiB
    if (req.bytes() == 0 || req.bytes() > kMaxSingleAllocBytes) {
        reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
        reply.set_message("bytes must be > 0 and <= 64GiB per allocation");
        return reply;
    }

    DeviceHandle h = kInvalidDeviceHandle;
    bool ok;
    try {
        ok = backend_->alloc(session->device_id, req.bytes(), h);
    } catch (const std::exception& e) {
        LOG_ERROR("AcceleratorSessionManager", "backend alloc() threw: " << e.what());
        ok = false;
    }
    if (!ok) {
        reply.set_status(StatusCode::STATUS_ERROR);
        reply.set_message("backend alloc() failed");
        return reply;
    }
    std::string memory_handle = next_id_locked("MEM-");
    memory_[memory_handle] = MemoryEntry{h, session->device_id, req.bytes(), 1, req.session_id()};
    session->memory_handles.push_back(memory_handle);

    reply.set_status(StatusCode::STATUS_OK);
    reply.set_memory_handle(memory_handle);
    reply.set_generation(1);
    LOG_INFO("AcceleratorSessionManager", "MEMORY ALLOC session_id=" << req.session_id()
             << " memory_handle=" << memory_handle << " bytes=" << req.bytes());
    return reply;
}

MemoryFreeReply AcceleratorSessionManager::MemoryFree(const MemoryFreeRequest& req) {
    MemoryFreeReply reply;
    std::lock_guard<std::mutex> lk(mutex_);
    StatusCode st; std::string msg;
    SessionEntry* session = authenticate_session_locked(req.session_id(), req.session_token(), st, msg);
    if (!session) { reply.set_status(st); reply.set_message(msg); return reply; }
    // Red/Blue Round 1 R1-01 fix (docs/verification/accelerator-session-safe-reclaim/
    // round-1-functional.md): unlike every other RPC handler, this "release" RPC
    // used to discard the SessionEntry* authenticate_session_locked() also returns
    // and never checked session state at all -- letting a client bypass
    // poll_reclaim()'s DRAINING wait for active_rdma_ops/in_flight_unlocked_ops by
    // calling MemoryFree directly instead of waiting for TensorReadComplete or
    // DRAIN_TIMEOUT_MS. SESSION_FAILED is deliberately NOT included here (unlike
    // the 8 other handlers' identical-looking gate) -- FAILED is reachable even
    // when enable_safe_reclaim_ is false (TensorCommitH2D/TensorFetchD2H/Execute/
    // Synchronize set it unconditionally), and blocking release on a FAILED
    // session would change flag-off behavior, violating this project's invariant
    // that ENABLE_SAFE_RECLAIM=false must stay byte-for-byte identical to
    // pre-PAT-01 behavior. REVOKING/DRAINING/INVALIDATING, by contrast, are only
    // ever set by begin_revoke_locked()/poll_reclaim(), both unreachable when the
    // flag is off, so gating on them alone is a true no-op in that mode.
    if (session->state == rdma_resource::accel::SESSION_REVOKING ||
        session->state == rdma_resource::accel::SESSION_DRAINING ||
        session->state == rdma_resource::accel::SESSION_INVALIDATING) {
        reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
        reply.set_message("session is being safely reclaimed (PAT-01) -- resource will be released "
                           "automatically, do not call release RPCs manually while draining");
        return reply;
    }
    auto mit = memory_.find(req.memory_handle());
    if (mit == memory_.end() || mit->second.session_id != req.session_id()) {
        reply.set_status(StatusCode::STATUS_NOT_FOUND);
        reply.set_message("memory_handle does not belong to this session (or does not exist)");
        return reply;
    }
    // WBS 14.4 Round 1 R1-04 (Medium): freeing a memory_handle while a live
    // Tensor still wraps it left that Tensor silently orphaned (every
    // subsequent RPC on it happened to fail safely only because the backend
    // handle lookup also failed -- accidental, not designed, safety).
    // Require TensorRelease first so the failure mode is explicit instead
    // of incidental.
    for (const auto& tid : sessions_[req.session_id()].tensor_ids) {
        auto tit = tensors_.find(tid);
        if (tit != tensors_.end() && tit->second.memory_handle == req.memory_handle()) {
            reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
            reply.set_message("memory_handle is still referenced by tensor_id=" + tid + " -- release it first");
            return reply;
        }
    }
    release_memory_locked(req.memory_handle());
    auto sit = sessions_.find(req.session_id());
    if (sit != sessions_.end()) {
        auto& v = sit->second.memory_handles;
        v.erase(std::remove(v.begin(), v.end(), req.memory_handle()), v.end());
    }
    reply.set_status(StatusCode::STATUS_OK);
    return reply;
}

AssetRegisterReply AcceleratorSessionManager::AssetRegister(const AssetRegisterRequest& req) {
    AssetRegisterReply reply;
    std::unique_lock<std::mutex> lk(mutex_);
    StatusCode st; std::string msg;
    SessionEntry* session = authenticate_session_locked(req.session_id(), req.session_token(), st, msg);
    if (!session) { reply.set_status(st); reply.set_message(msg); return reply; }
    // PAT-01 (docs/patent/PAT01_STATE_MACHINE.md §5.3): broadened, not a new
    // check -- REVOKING/DRAINING/INVALIDATING are only ever set when
    // enable_safe_reclaim_ is true (begin_revoke_locked()), so this condition
    // is identical to the pre-PAT-01 one whenever the flag is off.
    if (session->state == SESSION_FAILED || session->state == rdma_resource::accel::SESSION_REVOKING ||
        session->state == rdma_resource::accel::SESSION_DRAINING ||
        session->state == rdma_resource::accel::SESSION_INVALIDATING) {
        reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
        reply.set_message("session is FAILED or being safely reclaimed (PAT-01) -- create a new session");
        return reply;
    }
    // WBS 15.4 Red Team Round 2 R2-02 (Medium, confirmed): unlike MemoryAlloc's
    // 64GiB cap (WBS 14.4 R1-02/R4-03), AssetRegister had no size bound at all
    // before writing req.blob() to disk under asset_dir_ -- a client could
    // grow that scratch directory without limit across many sessions/assets.
    // Engines are expected to be tens of KB to a few MB (design doc §6); 2GiB
    // is already enormously generous headroom, not a real constraint on any
    // legitimate engine.
    constexpr uint64_t kMaxEngineBlobBytes = 2ull * 1024 * 1024 * 1024; // 2 GiB
    if (req.blob().empty() || req.blob().size() > kMaxEngineBlobBytes) {
        reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
        reply.set_message("blob must be non-empty and <= 2GiB");
        return reply;
    }

    int device_id = session->device_id;
    std::string session_id_copy = req.session_id();
    uint64_t generation_snapshot = session->generation; // PAT-01 §2.3 -- fences the unlock race below
    session->in_flight_unlocked_ops += 1;                // PAT-01 §4.4 -- always maintained, inert when disabled

    // WBS 15.4 Red Team Round 2 R2-01 (High, confirmed via reproduction):
    // register_engine() runs a ~1s TensorRT-validation subprocess
    // (RealCudaBackend::register_engine() -> trt_run_once.py --validate).
    // Holding mutex_ for that whole call stalled every OTHER session's RPCs
    // on this node (reproduced: a concurrent GetSessionStatus took 1.43s).
    // Unlocking here is safe because nothing below touches `session` again
    // by pointer -- the session is re-resolved fresh via sessions_.find()
    // after relocking, so a concurrent SessionRelease on this exact session
    // id while we're unlocked is handled as "session no longer exists"
    // rather than a dangling-pointer read.
    lk.unlock();
    EngineHandle h = kInvalidEngineHandle;
    bool ok;
    auto register_engine_t0 = std::chrono::steady_clock::now();
    try {
        ok = backend_->register_engine(device_id, req.framework(), req.blob(), h);
    } catch (const std::exception& e) {
        LOG_ERROR("AcceleratorSessionManager", "backend register_engine() threw: " << e.what());
        ok = false;
    }
    asset_register_latency_.record(register_engine_t0); // Web Monitoring Plane Monitor 기능
    lk.lock();

    auto sit = sessions_.find(session_id_copy);
    if (sit != sessions_.end() && sit->second.in_flight_unlocked_ops > 0) {
        sit->second.in_flight_unlocked_ops -= 1; // PAT-01 -- released regardless of outcome below
    }

    if (!ok) {
        reply.set_status(StatusCode::STATUS_ERROR);
        reply.set_message("backend register_engine() failed -- invalid/incompatible engine blob, or "
                           "TensorRT Engine Cache unavailable on this node (see --trt-python-path)");
        return reply;
    }

    if (sit == sessions_.end() || sit->second.generation != generation_snapshot) {
        // Session was released while we were unlocked, OR (PAT-01 §2.3,
        // unreachable when enable_safe_reclaim_ is false since generation
        // never changes in that mode) revoked -- release the engine we just
        // registered for it rather than leaking it.
        backend_->release_engine(h);
        reply.set_status(StatusCode::STATUS_NOT_FOUND);
        reply.set_message("session_id=" + session_id_copy + " no longer exists or was revoked");
        return reply;
    }

    std::string asset_id = next_id_locked("ASSET-");
    assets_[asset_id] = AssetEntry{h, device_id, session_id_copy, req.framework()};
    sit->second.asset_ids.push_back(asset_id);

    reply.set_status(StatusCode::STATUS_OK);
    reply.set_asset_id(asset_id);
    LOG_INFO("AcceleratorSessionManager", "ASSET REGISTERED session_id=" << session_id_copy
             << " asset_id=" << asset_id << " framework=" << req.framework() << " bytes=" << req.blob().size());
    return reply;
}

AssetReleaseReply AcceleratorSessionManager::AssetRelease(const AssetReleaseRequest& req) {
    AssetReleaseReply reply;
    std::lock_guard<std::mutex> lk(mutex_);
    StatusCode st; std::string msg;
    SessionEntry* session = authenticate_session_locked(req.session_id(), req.session_token(), st, msg);
    if (!session) { reply.set_status(st); reply.set_message(msg); return reply; }
    // Red/Blue Round 1 R1-01 fix -- see MemoryFree() above for the full rationale
    // (identical missing-gate defect, identical fix, SESSION_FAILED deliberately
    // excluded for the flag-off-invariant reason explained there). Red Team
    // flagged this as "same class of defect" by code reading but could not
    // independently reproduce it live (no TensorRT engine registration harness
    // available this round) -- fixed by the same symmetry argument, not a
    // separately re-derived root cause.
    if (session->state == rdma_resource::accel::SESSION_REVOKING ||
        session->state == rdma_resource::accel::SESSION_DRAINING ||
        session->state == rdma_resource::accel::SESSION_INVALIDATING) {
        reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
        reply.set_message("session is being safely reclaimed (PAT-01) -- resource will be released "
                           "automatically, do not call release RPCs manually while draining");
        return reply;
    }
    auto ait = assets_.find(req.asset_id());
    if (ait == assets_.end() || ait->second.session_id != req.session_id()) {
        reply.set_status(StatusCode::STATUS_NOT_FOUND);
        reply.set_message("asset_id does not belong to this session (or does not exist)");
        return reply;
    }
    release_asset_locked(req.asset_id());
    auto sit = sessions_.find(req.session_id());
    if (sit != sessions_.end()) {
        auto& v = sit->second.asset_ids;
        v.erase(std::remove(v.begin(), v.end(), req.asset_id()), v.end());
    }
    reply.set_status(StatusCode::STATUS_OK);
    LOG_INFO("AcceleratorSessionManager", "ASSET RELEASED session_id=" << req.session_id()
             << " asset_id=" << req.asset_id());
    return reply;
}

namespace {
// float32 is the only dtype this PoC's Execute(OP_VECTOR_ADD) ever reads --
// see accelerator_backend.h. Unrecognized dtype strings are allowed through
// untouched (no current consumer gives them any unsafe meaning); this check
// is deliberately scoped to the one dtype that matters today, not a general
// dtype registry (Ponytail -- no second real use case yet).
bool implied_bytes_for_float32(const std::vector<int64_t>& shape, uint64_t& out_bytes) {
    uint64_t count = 1;
    for (int64_t dim : shape) {
        if (dim <= 0) return false;
        count *= static_cast<uint64_t>(dim);
    }
    out_bytes = count * sizeof(float);
    return true;
}
} // namespace

TensorCreateReply AcceleratorSessionManager::TensorCreate(const TensorCreateRequest& req) {
    TensorCreateReply reply;
    std::lock_guard<std::mutex> lk(mutex_);
    StatusCode st; std::string msg;
    SessionEntry* session = authenticate_session_locked(req.session_id(), req.session_token(), st, msg);
    if (!session) { reply.set_status(st); reply.set_message(msg); return reply; }
    // PAT-01 (docs/patent/PAT01_STATE_MACHINE.md §5.3): broadened, not a new
    // check -- REVOKING/DRAINING/INVALIDATING are only ever set when
    // enable_safe_reclaim_ is true (begin_revoke_locked()), so this condition
    // is identical to the pre-PAT-01 one whenever the flag is off.
    if (session->state == SESSION_FAILED || session->state == rdma_resource::accel::SESSION_REVOKING ||
        session->state == rdma_resource::accel::SESSION_DRAINING ||
        session->state == rdma_resource::accel::SESSION_INVALIDATING) {
        reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
        reply.set_message("session is FAILED or being safely reclaimed (PAT-01) -- create a new session");
        return reply;
    }
    auto mit = memory_.find(req.memory_handle());
    if (mit == memory_.end() || mit->second.session_id != req.session_id()) {
        reply.set_status(StatusCode::STATUS_NOT_FOUND);
        reply.set_message("memory_handle does not belong to this session (or does not exist)");
        return reply;
    }

    // WBS 14.4 Round 1 R1-06 (Low, enabler of R1-01 Critical): a Tensor's
    // declared shape used to never be checked against its backing memory's
    // actual size, so a tiny allocation could claim an enormous shape.
    std::vector<int64_t> shape(req.shape().begin(), req.shape().end());
    if (req.dtype() == "float32") {
        uint64_t implied_bytes = 0;
        if (!implied_bytes_for_float32(shape, implied_bytes) || implied_bytes > mit->second.size) {
            reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
            reply.set_message("shape implies more bytes than memory_handle's allocated size");
            return reply;
        }
    }

    std::string tensor_id = next_id_locked("TENSOR-");
    TensorEntry entry;
    entry.memory_handle = req.memory_handle();
    entry.dtype = req.dtype();
    entry.shape = shape;
    entry.stride.assign(req.stride().begin(), req.stride().end());
    entry.generation = 1;
    entry.session_id = req.session_id();
    tensors_[tensor_id] = std::move(entry);
    session->tensor_ids.push_back(tensor_id);

    reply.set_status(StatusCode::STATUS_OK);
    reply.set_tensor_id(tensor_id);
    reply.set_generation(1);
    return reply;
}

TensorReleaseReply AcceleratorSessionManager::TensorRelease(const TensorReleaseRequest& req) {
    TensorReleaseReply reply;
    std::lock_guard<std::mutex> lk(mutex_);
    StatusCode st; std::string msg;
    SessionEntry* session = authenticate_session_locked(req.session_id(), req.session_token(), st, msg);
    if (!session) { reply.set_status(st); reply.set_message(msg); return reply; }
    // Red/Blue Round 1 R1-01 fix -- see MemoryFree() just above for the full
    // rationale (identical missing-gate defect, identical fix, SESSION_FAILED
    // deliberately excluded for the same flag-off-invariant reason). This is
    // the specific RPC Red Team's tests/patent/pat01/test_r1_bypass.py exploited
    // to tear down an RDMA MR (ibv_dereg_mr) while active_rdma_ops was still >0.
    if (session->state == rdma_resource::accel::SESSION_REVOKING ||
        session->state == rdma_resource::accel::SESSION_DRAINING ||
        session->state == rdma_resource::accel::SESSION_INVALIDATING) {
        reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
        reply.set_message("session is being safely reclaimed (PAT-01) -- resource will be released "
                           "automatically, do not call release RPCs manually while draining");
        return reply;
    }
    auto tit = tensors_.find(req.tensor_id());
    if (tit == tensors_.end() || tit->second.session_id != req.session_id()) {
        reply.set_status(StatusCode::STATUS_NOT_FOUND);
        reply.set_message("tensor_id does not belong to this session (or does not exist)");
        return reply;
    }
    release_tensor_locked(req.tensor_id());
    auto sit = sessions_.find(req.session_id());
    if (sit != sessions_.end()) {
        auto& v = sit->second.tensor_ids;
        v.erase(std::remove(v.begin(), v.end(), req.tensor_id()), v.end());
    }
    reply.set_status(StatusCode::STATUS_OK);
    return reply;
}

TensorRdmaBindReply AcceleratorSessionManager::TensorRdmaBind(const TensorRdmaBindRequest& req) {
    TensorRdmaBindReply reply;
    std::lock_guard<std::mutex> lk(mutex_);
    StatusCode st; std::string msg;
    SessionEntry* session = authenticate_session_locked(req.session_id(), req.session_token(), st, msg);
    if (!session) { reply.set_status(st); reply.set_message(msg); return reply; }
    // PAT-01 (docs/patent/PAT01_STATE_MACHINE.md §5.3): broadened, not a new
    // check -- REVOKING/DRAINING/INVALIDATING are only ever set when
    // enable_safe_reclaim_ is true (begin_revoke_locked()), so this condition
    // is identical to the pre-PAT-01 one whenever the flag is off.
    if (session->state == SESSION_FAILED || session->state == rdma_resource::accel::SESSION_REVOKING ||
        session->state == rdma_resource::accel::SESSION_DRAINING ||
        session->state == rdma_resource::accel::SESSION_INVALIDATING) {
        reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
        reply.set_message("session is FAILED or being safely reclaimed (PAT-01) -- create a new session");
        return reply;
    }
    auto tit = tensors_.find(req.tensor_id());
    if (tit == tensors_.end() || tit->second.session_id != req.session_id()) {
        reply.set_status(StatusCode::STATUS_NOT_FOUND);
        reply.set_message("tensor_id does not belong to this session (or does not exist)");
        return reply;
    }
    TensorEntry& tensor = tit->second;
    auto mit = memory_.find(tensor.memory_handle);
    if (mit == memory_.end()) {
        reply.set_status(StatusCode::STATUS_NOT_FOUND);
        reply.set_message("tensor's backing memory_handle no longer exists");
        return reply;
    }
    if (!tensor.bounce_registered) {
        uint64_t size = mit->second.size;
        auto* buf = new unsigned char[size]();
        tensor.bounce_mr = RdmaMemoryManager::register_region(pd_, buf, size, /*enable_write=*/true);
        if (tensor.bounce_mr.rkey == 0) {
            delete[] buf;
            reply.set_status(StatusCode::STATUS_ERROR);
            reply.set_message("RDMA memory registration failed for tensor bounce buffer");
            return reply;
        }
        tensor.bounce_addr = buf;
        tensor.bounce_registered = true;
        // PAT-01 (design §4.2): counted once per tensor, at first bind only --
        // a re-bind of an already-registered tensor is idempotent (just
        // returns the same rkey again below) and must not inflate this
        // counter. Always maintained, inert (never read) when
        // enable_safe_reclaim_ is false.
        tensor.active_rdma_ops += 1;
        // PAT-01 Round 3 R3-01 fix: this is a single credit, open until
        // whichever of TensorCommitH2D()/TensorFetchD2H() closes it first --
        // see TensorEntry::bind_credit_open's comment (accelerator_session_manager.h).
        tensor.bind_credit_open = true;
    }
    reply.set_status(StatusCode::STATUS_OK);
    reply.set_remote_addr(tensor.bounce_mr.remote_addr);
    reply.set_rkey(tensor.bounce_mr.rkey);
    return reply;
}

TensorCommitH2DReply AcceleratorSessionManager::TensorCommitH2D(const TensorCommitH2DRequest& req) {
    TensorCommitH2DReply reply;
    std::lock_guard<std::mutex> lk(mutex_);
    StatusCode st; std::string msg;
    SessionEntry* session = authenticate_session_locked(req.session_id(), req.session_token(), st, msg);
    if (!session) { reply.set_status(st); reply.set_message(msg); return reply; }
    // PAT-01 (docs/patent/PAT01_STATE_MACHINE.md §5.3): broadened, not a new
    // check -- REVOKING/DRAINING/INVALIDATING are only ever set when
    // enable_safe_reclaim_ is true (begin_revoke_locked()), so this condition
    // is identical to the pre-PAT-01 one whenever the flag is off.
    if (session->state == SESSION_FAILED || session->state == rdma_resource::accel::SESSION_REVOKING ||
        session->state == rdma_resource::accel::SESSION_DRAINING ||
        session->state == rdma_resource::accel::SESSION_INVALIDATING) {
        reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
        reply.set_message("session is FAILED or being safely reclaimed (PAT-01) -- create a new session");
        return reply;
    }
    auto tit = tensors_.find(req.tensor_id());
    if (tit == tensors_.end() || tit->second.session_id != req.session_id()) {
        reply.set_status(StatusCode::STATUS_NOT_FOUND);
        reply.set_message("tensor_id does not belong to this session (or does not exist)");
        return reply;
    }
    if (!tit->second.bounce_registered) {
        reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
        reply.set_message("call TensorRdmaBind before TensorCommitH2D");
        return reply;
    }
    auto mit = memory_.find(tit->second.memory_handle);
    if (mit == memory_.end() ||
        !backend_->memcpy_h2d(mit->second.backend_handle, tit->second.bounce_addr, mit->second.size)) {
        session->state = SESSION_FAILED;
        reply.set_status(StatusCode::STATUS_ERROR);
        reply.set_message("memcpy_h2d failed");
        return reply;
    }
    // PAT-01 (design §4.2): H2D direction's completion signal -- the client
    // calling this (successfully) means the RDMA WRITE it did before this
    // call is, by protocol convention, finished. Always maintained, inert
    // when enable_safe_reclaim_ is false.
    if (tit->second.active_rdma_ops > 0) tit->second.active_rdma_ops -= 1;
    // PAT-01 Round 3 R3-01 fix: this call (whether or not it's the one that
    // actually decremented active_rdma_ops above -- it is a no-op clamp
    // otherwise) is also, by construction, the first H2D-direction call
    // since the last TensorRdmaBind(), so any still-open bind credit is
    // closed here (see TensorEntry::bind_credit_open's comment). Without
    // this, a tensor later used for a D2H fetch after an H2D commit could
    // have TensorFetchD2H() mistakenly treat the (already-consumed) bind
    // credit as still open and skip arming its own.
    tit->second.bind_credit_open = false;
    reply.set_status(StatusCode::STATUS_OK);
    return reply;
}

TensorFetchD2HReply AcceleratorSessionManager::TensorFetchD2H(const TensorFetchD2HRequest& req) {
    TensorFetchD2HReply reply;
    std::lock_guard<std::mutex> lk(mutex_);
    StatusCode st; std::string msg;
    SessionEntry* session = authenticate_session_locked(req.session_id(), req.session_token(), st, msg);
    if (!session) { reply.set_status(st); reply.set_message(msg); return reply; }
    // PAT-01 (docs/patent/PAT01_STATE_MACHINE.md §5.3): broadened, not a new
    // check -- REVOKING/DRAINING/INVALIDATING are only ever set when
    // enable_safe_reclaim_ is true (begin_revoke_locked()), so this condition
    // is identical to the pre-PAT-01 one whenever the flag is off.
    if (session->state == SESSION_FAILED || session->state == rdma_resource::accel::SESSION_REVOKING ||
        session->state == rdma_resource::accel::SESSION_DRAINING ||
        session->state == rdma_resource::accel::SESSION_INVALIDATING) {
        reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
        reply.set_message("session is FAILED or being safely reclaimed (PAT-01) -- create a new session");
        return reply;
    }
    auto tit = tensors_.find(req.tensor_id());
    if (tit == tensors_.end() || tit->second.session_id != req.session_id()) {
        reply.set_status(StatusCode::STATUS_NOT_FOUND);
        reply.set_message("tensor_id does not belong to this session (or does not exist)");
        return reply;
    }
    if (!tit->second.bounce_registered) {
        reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
        reply.set_message("call TensorRdmaBind before TensorFetchD2H");
        return reply;
    }
    auto mit = memory_.find(tit->second.memory_handle);
    if (mit == memory_.end() ||
        !backend_->memcpy_d2h(tit->second.bounce_addr, mit->second.backend_handle, mit->second.size)) {
        session->state = SESSION_FAILED;
        reply.set_status(StatusCode::STATUS_ERROR);
        reply.set_message("memcpy_d2h failed");
        return reply;
    }
    // PAT-01 Round 3 R3-01 fix (docs/verification/accelerator-session-safe-reclaim/
    // round-3-rdma-failure.md): this call just placed fresh data in the
    // bounce buffer for the client to RDMA READ -- that is a new, genuinely
    // outstanding RDMA op, closed only by this tensor's next
    // TensorReadComplete(). If a bind credit from TensorRdmaBind() is still
    // open (this is the first D2H/H2D call since that bind), this call
    // simply closes it without adding a second +1 -- active_rdma_ops is
    // already carrying that one credit, same as before this fix (keeps the
    // existing single-cycle test behavior bit-for-bit identical). Every
    // subsequent call on an already-bound tensor (the bind credit is no
    // longer open) arms its own fresh credit -- this is what makes a
    // second/third/... fetch cycle on the same tensor visible to
    // poll_reclaim()'s DRAINING check again, instead of being permanently
    // invisible after the first TensorReadComplete() (R3-01).
    if (tit->second.bind_credit_open) {
        tit->second.bind_credit_open = false;
    } else {
        tit->second.active_rdma_ops += 1;
    }
    reply.set_status(StatusCode::STATUS_OK);
    return reply;
}

ExecuteReply AcceleratorSessionManager::Execute(const ExecuteRequest& req) {
    ExecuteReply reply;
    std::unique_lock<std::mutex> lk(mutex_);
    StatusCode st; std::string msg;
    SessionEntry* session = authenticate_session_locked(req.session_id(), req.session_token(), st, msg);
    if (!session) { reply.set_status(st); reply.set_message(msg); return reply; }
    // PAT-01 (docs/patent/PAT01_STATE_MACHINE.md §5.3): broadened, not a new
    // check -- REVOKING/DRAINING/INVALIDATING are only ever set when
    // enable_safe_reclaim_ is true (begin_revoke_locked()), so this condition
    // is identical to the pre-PAT-01 one whenever the flag is off.
    if (session->state == SESSION_FAILED || session->state == rdma_resource::accel::SESSION_REVOKING ||
        session->state == rdma_resource::accel::SESSION_DRAINING ||
        session->state == rdma_resource::accel::SESSION_INVALIDATING) {
        reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
        reply.set_message("session is FAILED or being safely reclaimed (PAT-01) -- create a new session");
        return reply;
    }
    if (req.opaque_descriptor().size() < 4) {
        reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
        reply.set_message("opaque_descriptor must be at least 4 bytes (int32 opcode)");
        return reply;
    }
    int32_t opcode = 0;
    std::memcpy(&opcode, req.opaque_descriptor().data(), 4);

    // WBS 15.4: OP_TRT_ENGINE_EXECUTE has its own variable-length descriptor
    // shape (int32 opcode + asset_id string, accelerator_backend.h) -- handled
    // entirely separately from OP_VECTOR_ADD's fixed 12-byte format below.
    if (opcode == OP_TRT_ENGINE_EXECUTE) {
        std::string asset_id(req.opaque_descriptor().begin() + 4, req.opaque_descriptor().end());
        auto ait = assets_.find(asset_id);
        if (ait == assets_.end() || ait->second.session_id != req.session_id()) {
            reply.set_status(StatusCode::STATUS_NOT_FOUND);
            reply.set_message("asset_id does not belong to this session (or does not exist)");
            return reply;
        }
        if (req.input_tensor_ids_size() == 0 || req.output_tensor_ids_size() == 0) {
            reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
            reply.set_message("OP_TRT_ENGINE_EXECUTE requires at least one input and one output tensor");
            return reply;
        }
        // Same ownership check as OP_VECTOR_ADD's resolve() below -- every
        // tensor_id must actually belong to this session before its backend
        // handle is handed to execute_engine() (WBS 14.4 Round 1 R1-01's
        // lesson: never trust a client-supplied id/size without re-checking
        // it here, independent of the backend's own behavior).
        auto resolve_any = [&](const std::string& tid, DeviceHandle& out) -> bool {
            auto tit = tensors_.find(tid);
            if (tit == tensors_.end() || tit->second.session_id != req.session_id()) return false;
            auto mit = memory_.find(tit->second.memory_handle);
            if (mit == memory_.end() || mit->second.size == 0) return false;
            out = mit->second.backend_handle;
            return true;
        };
        std::vector<DeviceHandle> inputs, outputs;
        bool ok = true;
        for (int i = 0; ok && i < req.input_tensor_ids_size(); ++i) {
            DeviceHandle h; ok = resolve_any(req.input_tensor_ids(i), h);
            if (ok) inputs.push_back(h);
        }
        for (int i = 0; ok && i < req.output_tensor_ids_size(); ++i) {
            DeviceHandle h; ok = resolve_any(req.output_tensor_ids(i), h);
            if (ok) outputs.push_back(h);
        }
        if (!ok) {
            reply.set_status(StatusCode::STATUS_NOT_FOUND);
            reply.set_message("one or more tensor_ids do not belong to this session, or exist");
            return reply;
        }

        // WBS 15.4 Red Team Round 1/Round 2 R1-High/R2-01 (High, confirmed via
        // reproduction): execute_engine() runs a ~1-1.5s TensorRT subprocess
        // (RealCudaBackend::execute_engine() -> trt_run_once.py). Holding
        // mutex_ for that whole call stalled every OTHER session's RPCs on
        // this node (reproduced: a concurrent GetSessionStatus took 1.43s).
        // Snapshot everything needed (stream/engine handle are plain
        // integers, inputs/outputs are already-resolved DeviceHandle
        // vectors) and unlock -- `session` is not touched again by pointer;
        // the session is re-resolved fresh via sessions_.find() after
        // relocking, so a concurrent SessionRelease on this exact session
        // while unlocked is handled as "session no longer exists" rather
        // than a dangling-pointer write.
        StreamHandle stream = session->stream;
        EngineHandle backend_engine = ait->second.backend_handle;
        std::string session_id_copy = req.session_id();
        uint64_t generation_snapshot = session->generation; // PAT-01 §2.3
        session->in_flight_unlocked_ops += 1;                // PAT-01 §4.4 -- always maintained, inert when disabled
        lk.unlock();
        auto t0 = std::chrono::steady_clock::now();
        std::optional<double> gpu_preparation_ms;
        bool exec_ok = backend_->execute_engine(stream, backend_engine, inputs, outputs, &gpu_preparation_ms);
        record_execute_latency(t0); // WBS 16.2 -- atomics, deliberately not under mutex_
        lk.lock();

        auto sit = sessions_.find(session_id_copy);
        if (sit != sessions_.end() && sit->second.in_flight_unlocked_ops > 0) {
            sit->second.in_flight_unlocked_ops -= 1; // PAT-01 -- released regardless of outcome below
        }
        if (sit == sessions_.end()) {
            reply.set_status(exec_ok ? StatusCode::STATUS_OK : StatusCode::STATUS_ERROR);
            return reply;
        }
        if (sit->second.generation != generation_snapshot) {
            // PAT-01 §2.3 -- session was revoked while unlocked. Unreachable
            // when enable_safe_reclaim_ is false (generation never changes).
            reply.set_status(StatusCode::STATUS_NOT_FOUND);
            reply.set_message("session_id=" + session_id_copy + " was revoked during Execute()");
            return reply;
        }
        if (!exec_ok) {
            sit->second.state = SESSION_FAILED;
            reply.set_status(StatusCode::STATUS_ERROR);
            reply.set_message("backend execute_engine() failed");
            return reply;
        }
        sit->second.state = SESSION_ACTIVE;
        reply.set_status(StatusCode::STATUS_OK);
        if (gpu_preparation_ms.has_value()) reply.set_gpu_preparation_ms(*gpu_preparation_ms);
        return reply;
    }

    if (req.opaque_descriptor().size() != 12) {
        reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
        reply.set_message("opaque_descriptor must be 12 bytes (int32 opcode + uint64 n) for this PoC format");
        return reply;
    }
    uint64_t n = 0;
    std::memcpy(&n, req.opaque_descriptor().data() + 4, 8);
    if (opcode != OP_VECTOR_ADD || req.input_tensor_ids_size() != 2 || req.output_tensor_ids_size() != 1) {
        reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
        reply.set_message("only OP_VECTOR_ADD(a, b -> out) or OP_TRT_ENGINE_EXECUTE is implemented");
        return reply;
    }
    // WBS 14.4 Round 1 R1-01 (CRITICAL): Execute never checked `n` (fully
    // client-controlled) against the tensors' actual backing allocation
    // size. MockCudaBackend::launch() happened to bounds-check internally,
    // but RealCudaBackend::launch() did not -- cublasSaxpy on real hardware
    // would read/write past a small tensor's real cudaMalloc buffer into
    // whatever VRAM happened to be adjacent (another session's data, in the
    // worst case). This check is the real defense, independent of either
    // backend's own (inconsistent) behavior, and independent of whatever a
    // TensorCreate call claimed its shape was (R1-06's check narrows the
    // opportunity but this is the check that actually matters at the point
    // where bytes get read/written).
    uint64_t need_bytes = n * sizeof(float);
    auto resolve = [&](const std::string& tid, DeviceHandle& out) -> bool {
        auto tit = tensors_.find(tid);
        if (tit == tensors_.end() || tit->second.session_id != req.session_id()) return false;
        auto mit = memory_.find(tit->second.memory_handle);
        if (mit == memory_.end() || mit->second.size < need_bytes) return false;
        out = mit->second.backend_handle;
        return true;
    };
    DeviceHandle a, b, out;
    if (!resolve(req.input_tensor_ids(0), a) || !resolve(req.input_tensor_ids(1), b) ||
        !resolve(req.output_tensor_ids(0), out)) {
        reply.set_status(StatusCode::STATUS_NOT_FOUND);
        reply.set_message("one or more tensor_ids do not belong to this session, or n exceeds their allocated size");
        return reply;
    }
    auto t0 = std::chrono::steady_clock::now();
    bool launch_ok = backend_->launch(session->stream, opcode, a, b, out, n);
    record_execute_latency(t0); // WBS 16.2
    if (!launch_ok) {
        session->state = SESSION_FAILED;
        reply.set_status(StatusCode::STATUS_ERROR);
        reply.set_message("backend launch() failed");
        return reply;
    }
    session->state = SESSION_ACTIVE;
    reply.set_status(StatusCode::STATUS_OK);
    return reply;
}

SynchronizeReply AcceleratorSessionManager::Synchronize(const SynchronizeRequest& req) {
    SynchronizeReply reply;
    std::lock_guard<std::mutex> lk(mutex_);
    StatusCode st; std::string msg;
    SessionEntry* session = authenticate_session_locked(req.session_id(), req.session_token(), st, msg);
    if (!session) { reply.set_status(st); reply.set_message(msg); return reply; }
    // PAT-01 (docs/patent/PAT01_STATE_MACHINE.md §5.3): broadened, not a new
    // check -- REVOKING/DRAINING/INVALIDATING are only ever set when
    // enable_safe_reclaim_ is true (begin_revoke_locked()), so this condition
    // is identical to the pre-PAT-01 one whenever the flag is off.
    if (session->state == SESSION_FAILED || session->state == rdma_resource::accel::SESSION_REVOKING ||
        session->state == rdma_resource::accel::SESSION_DRAINING ||
        session->state == rdma_resource::accel::SESSION_INVALIDATING) {
        reply.set_status(StatusCode::STATUS_INVALID_REQUEST);
        reply.set_message("session is FAILED or being safely reclaimed (PAT-01) -- create a new session");
        return reply;
    }
    if (!backend_->synchronize_stream(session->stream)) {
        session->state = SESSION_FAILED;
        reply.set_status(StatusCode::STATUS_ERROR);
        reply.set_message("backend synchronize_stream() failed");
        return reply;
    }
    reply.set_status(StatusCode::STATUS_OK);
    return reply;
}
