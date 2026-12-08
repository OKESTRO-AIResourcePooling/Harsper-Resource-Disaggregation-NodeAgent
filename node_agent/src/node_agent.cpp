#include "node_agent.h"
#include "grpc_host_client.h"
#include "grpc_node_server.h"
#include "node_identity.h"
#include "hardware_discovery.h"
#include "rdma_counters.h"
#include "rdma_memory.h"
#include "mock_cuda_backend.h"
#include "real_cuda_backend.h"
#include "log.h"
#include "config.h"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cstring>
#include <chrono>

// NOTE: deliberately no `using namespace rdma_resource;` here -- see the
// identical note in host_agent.cpp. The proto's `enum ResourceType`
// (rdma_resource::ResourceType) collides with this project's internal
// `enum class ResourceType` (common/include/resource_type.h, included
// transitively via node_agent.h -> device_manager.h). Every proto type is
// referenced with an explicit `rdma_resource::` qualifier, and the two
// ResourceType enums get short, unambiguous aliases.
namespace {

using InternalResourceType = ::ResourceType;
using GrpcResourceType = rdma_resource::ResourceType;

InternalResourceType to_internal(GrpcResourceType t) {
    switch (t) {
        case rdma_resource::RESOURCE_MEMORY:
            return InternalResourceType::MEMORY;
        case rdma_resource::RESOURCE_GPU:
            return InternalResourceType::GPU;
        case rdma_resource::RESOURCE_NPU:
            return InternalResourceType::NPU;
        case rdma_resource::RESOURCE_FPGA:
            return InternalResourceType::FPGA;
        case rdma_resource::RESOURCE_CUSTOM_ACCELERATOR:
            return InternalResourceType::CUSTOM;
        case rdma_resource::RESOURCE_NONE:
        default:
            return InternalResourceType::MEMORY;
    }
}

} // namespace

NodeAgent::NodeAgent(int node_id, const std::string& host_ip, int host_grpc_port, int node_grpc_port, int rdma_listen_port,
                      uint64_t memory_pool_bytes, int gpu_count, int npu_count, int fpga_count,
                      std::string node_ip_override, std::string node_uuid_override,
                      rdma_resource::NodeMetadata node_metadata,
                      rdma_resource::AcceleratorTopology node_topology, TlsConfig tls,
                      std::string accelerator_backend, std::string trt_python_path, std::string trt_script_path,
                      std::string pytorch_python_path, std::string pytorch_script_path,
                      bool enable_safe_reclaim, int cmd_rtt_port, size_t cmd_rtt_msg_size, int cmd_rtt_window)
    : node_id_(node_id), host_ip_(host_ip), host_grpc_port_(host_grpc_port), node_grpc_port_(node_grpc_port),
      rdma_listen_port_(rdma_listen_port), memory_pool_bytes_(memory_pool_bytes),
      gpu_count_(gpu_count), npu_count_(npu_count), fpga_count_(fpga_count),
      node_ip_override_(std::move(node_ip_override)), node_uuid_override_(std::move(node_uuid_override)),
      node_metadata_(std::move(node_metadata)), node_topology_(std::move(node_topology)), tls_(std::move(tls)),
      accelerator_backend_(std::move(accelerator_backend)), trt_python_path_(std::move(trt_python_path)),
      trt_script_path_(std::move(trt_script_path)), pytorch_python_path_(std::move(pytorch_python_path)),
      pytorch_script_path_(std::move(pytorch_script_path)), enable_safe_reclaim_(enable_safe_reclaim),
      cmd_rtt_port_(cmd_rtt_port), cmd_rtt_msg_size_(cmd_rtt_msg_size), cmd_rtt_window_(cmd_rtt_window) {}

NodeAgent::~NodeAgent() {
    stop();
}

void NodeAgent::detect_local_ip() {
    if (!node_ip_override_.empty()) {
        node_ip_ = node_ip_override_;
        return;
    }
    // UDP "connect" trick: no packet is actually sent, but the kernel picks
    // the local interface/address that would be used to reach host_ip_, so
    // getsockname() reveals this node's routable IP without depending on
    // any gRPC channel being established yet.
    node_ip_ = "127.0.0.1";
    int fd = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) return;

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(host_grpc_port_));
    if (inet_pton(AF_INET, host_ip_.c_str(), &addr.sin_addr) == 1 &&
        ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
        sockaddr_in local{};
        socklen_t len = sizeof(local);
        if (getsockname(fd, reinterpret_cast<sockaddr*>(&local), &len) == 0) {
            char buf[64] = {0};
            inet_ntop(AF_INET, &local.sin_addr, buf, sizeof(buf));
            node_ip_ = buf;
        }
    }
    ::close(fd);
}

bool NodeAgent::register_to_host() {
    // WBS 16.4 (docs/architecture/accelerator-session-failure-recovery.md):
    // this runs on first boot AND on every reconnect-triggered
    // re-registration (heartbeat_loop() below). A reconnect means ONE of
    // two very different things, and only the Host can tell us which:
    //   (a) the Host actually lost track of this node (it restarted, or its
    //       MonitorManager declared this node DEAD and on_node_down()
    //       already marked every one of its allocations FAILED+removed) --
    //       the Host's view is "this node owns nothing", so anything held
    //       locally is unreachable by its original owner and must be
    //       released (WBS 12.3 R3-01's original reasoning, still correct
    //       here).
    //   (b) only THIS node's heartbeat delivery hiccuped (e.g. a transient
    //       send failure) while the Host's own HEARTBEAT_TIMEOUT_MS never
    //       actually elapsed -- the Host never touched this node's
    //       allocations at all, so blanket-releasing Accelerator Sessions
    //       here (WBS 14.4 Red Team Round 2 R2-04: "매 재연결마다 모든
    //       Session을 무조건 파괴") destroys perfectly valid in-flight GPU
    //       work for no reason.
    // The registration RPC itself is how we find out which case this is
    // (HostAgent::register_node() checks whether it still considered this
    // node_uuid alive) -- so send it with the CURRENT (not yet reset) local
    // state, then act on the reply's must_release_local_allocations(),
    // rather than resetting unconditionally before we even ask.
    host_client_ = std::make_unique<GrpcHostClient>(host_ip_, host_grpc_port_, tls_);

    rdma_resource::NodeRegisterRequest req;
    req.set_node_id(node_id_);
    req.set_node_ip(node_ip_);
    req.set_node_grpc_port(node_grpc_port_);
    req.set_node_rdma_port(rdma_listen_port_);
    req.set_total_memory(memory_pool_bytes_);
    req.set_free_memory(allocator_->free_bytes());
    req.set_gpu_count(gpu_count_);
    req.set_npu_count(npu_count_);
    req.set_fpga_count(fpga_count_);
    req.set_node_uuid(node_uuid_);
    req.set_agent_proto_version(config::AGENT_PROTO_VERSION);
    *req.mutable_metadata() = node_metadata_;
    *req.mutable_topology() = node_topology_;
    // PAT-01 Round 3 R3-02 fix (docs/verification/accelerator-session-safe-reclaim/
    // round-3-rdma-failure.md): report every alloc_id this process actually,
    // currently holds (empty on a fresh process after a hard crash+restart,
    // the pre-reconnect set if this is just a heartbeat hiccup with no
    // restart) so the Host can reconcile a stale ResourceDB entry that this
    // Node no longer knows about -- see HostAgent::register_node().
    for (int id : device_mgr_->known_alloc_ids()) req.add_known_alloc_ids(id);
    for (int id : allocator_->known_alloc_ids()) req.add_known_alloc_ids(id);

    rdma_resource::NodeRegisterReply reply;
    if (!host_client_->register_node(req, reply) || reply.status() != rdma_resource::STATUS_OK) {
        LOG_ERROR("NodeAgent", "registration rejected by host: " << reply.message());
        return false;
    }

    // WBS 16.4: the Host just told us which case this was (see this
    // function's header comment). must_release_local_allocations()
    // defaults to its proto zero-value (false) for a pre-16.4 host_agent --
    // the conservative choice would be "always release", but a mismatched
    // pre-16.4 Host/post-16.4 Node pairing isn't a real deployment this
    // project ever runs (both sides are always rebuilt and redeployed
    // together, same as every other additive-field upgrade so far).
    if (reply.must_release_local_allocations()) {
        LOG_WARN("NodeAgent", "Host did not recognize this node as still alive -- releasing all "
                 "local allocations (ResourceAllocator/DeviceManager/AcceleratorSessionManager)");
        allocator_->free_all();
        device_mgr_->release_all();
        if (accel_mgr_) accel_mgr_->release_all();
    } else {
        LOG_INFO("NodeAgent", "Host still considered this node alive -- preserving local "
                 "allocations/Accelerator Sessions across this reconnect");
    }

    // Adopt the Host-confirmed alias for every subsequent call (heartbeats
    // in particular): when node_uuid_ is non-empty, ResourceDB::add_node()
    // (WBS 3.3) may hand back a *different* alias than the one this process
    // was launched with -- e.g. a never-seen uuid always gets a fresh
    // auto-assigned alias, or a known uuid gets back its original alias
    // regardless of what --node-id was passed this time. Continuing to send
    // the stale local node_id_ in heartbeats would make the Host reject them
    // as "unknown node_id" and wrongly mark this node DEAD.
    if (reply.assigned_node_id() > 0 && reply.assigned_node_id() != node_id_) {
        LOG_INFO("NodeAgent", "Host assigned node_id=" << reply.assigned_node_id()
                 << " (requested " << node_id_ << ") -- adopting it for heartbeats");
        node_id_ = reply.assigned_node_id();
    }

    LOG_INFO("NodeAgent", "NODE REGISTER SUCCESS node_id=" << node_id_ << " node_uuid=" << node_uuid_
             << " host=" << host_ip_ << ":" << host_grpc_port_
             << " assigned_node_id=" << reply.assigned_node_id() << " (" << reply.message() << ")");
    return true;
}

bool NodeAgent::start() {
    detect_local_ip();
    node_uuid_ = resolve_node_uuid(node_uuid_override_);

    data_endpoint_.rdma_init();
    // Real Mode: must bind to node_ip_ (a specific local address), not "0.0.0.0" -- an
    // ANY-bind leaves rdma_bind_addr() unable to resolve a device (no client has connected
    // yet to reveal which one), so bound_device_context() would stay null and the pre-connect
    // memory registration below would silently fail (harmless in Mock Mode, which has no real
    // device to resolve either way).
    if (!data_endpoint_.rdma_bind(node_ip_, rdma_listen_port_)) {
        LOG_ERROR("NodeAgent", "failed to bind RDMA data-plane listener on port " << rdma_listen_port_);
        stop();
        return false;
    }
    if (!shared_rdma_ctx_.init(data_endpoint_.bound_device_context())) {
        LOG_WARN("NodeAgent", "RDMA device context init failed/unavailable; continuing "
                 "(harmless in Mock Mode, would block memory registration in Real Mode)");
    }

    device_mgr_ = std::make_unique<DeviceManager>(gpu_count_, npu_count_, fpga_count_);
    allocator_ = std::make_unique<ResourceAllocator>(memory_pool_bytes_, shared_rdma_ctx_.pd());

    // WBS 14.4: backend choice is a runtime flag, not a build-time one --
    // the exact same binary works with --accelerator-backend=mock
    // everywhere (no hardware/toolkit needed) or =real on a GPU machine
    // (design doc §3.2). RealCudaBackend::init() itself logs and returns
    // false gracefully if libcudart.so/libcublas.so aren't found; that
    // failure surfaces later as SessionCreate always failing, not here.
    std::unique_ptr<AcceleratorBackend> accel_backend;
    if (accelerator_backend_ == "real") {
        accel_backend = std::make_unique<RealCudaBackend>(trt_python_path_, trt_script_path_,
                                                           pytorch_python_path_, pytorch_script_path_);
    } else {
        accel_backend = std::make_unique<MockCudaBackend>(gpu_count_ > 0 ? gpu_count_ : 1);
    }
    accel_mgr_ = std::make_unique<AcceleratorSessionManager>(*device_mgr_, std::move(accel_backend),
                                                              shared_rdma_ctx_.pd(), node_uuid_,
                                                              enable_safe_reclaim_);

    data_endpoint_.attach_shared_context(&shared_rdma_ctx_);
    if (!data_endpoint_.rdma_start_listen()) {
        LOG_ERROR("NodeAgent", "failed to start RDMA data-plane listener on port " << rdma_listen_port_);
        stop();
        return false;
    }

    // WBS CERT-01 (공인인증 성능평가, cmd-rtt test): a second, fully independent
    // RDMA listener on its own port, only when explicitly requested via
    // --cmd-rtt-port -- deliberately not sharing data_endpoint_/shared_rdma_ctx_
    // above, so this test-only path can never affect the production Tensor/
    // Memory RDMA data plane. cmd_rtt_endpoint_.rdma_init() builds its own
    // one-off RdmaContext (attach_shared_context() is never called on it).
    if (cmd_rtt_port_ > 0) {
        cmd_rtt_endpoint_.rdma_init();
        cmd_rtt_endpoint_.enable_echo_responder(cmd_rtt_msg_size_);
        cmd_rtt_endpoint_.set_echo_window(cmd_rtt_window_); // WBS CERT-02, default 1 = unchanged behavior
        if (!cmd_rtt_endpoint_.rdma_listen(node_ip_, cmd_rtt_port_)) {
            LOG_ERROR("NodeAgent", "failed to start cmd-rtt echo listener on port " << cmd_rtt_port_);
            stop();
            return false;
        }
        LOG_INFO("NodeAgent", "cmd-rtt echo responder listening on " << node_ip_ << ":" << cmd_rtt_port_
                 << " msg_size=" << cmd_rtt_msg_size_ << " window=" << cmd_rtt_window_);
    }

    node_grpc_server_ = std::make_unique<GrpcNodeServer>(*this, tls_);
    if (!node_grpc_server_->start(node_grpc_port_)) {
        LOG_ERROR("NodeAgent", "failed to start NodeControlService on port " << node_grpc_port_);
        stop();
        return false;
    }

    if (!register_to_host()) {
        stop();
        return false;
    }

    running_ = true;
    heartbeat_thread_ = std::thread(&NodeAgent::heartbeat_loop, this);

    LOG_INFO("NodeAgent", "node_id=" << node_id_ << " fully started: mem_pool=" << memory_pool_bytes_
             << " gpu=" << gpu_count_ << " npu=" << npu_count_ << " fpga=" << fpga_count_
             << " rdma_port=" << rdma_listen_port_ << " node_grpc_port=" << node_grpc_port_);
    return true;
}

void NodeAgent::stop() {
    // No `if (!running_) return;` guard here: start() can fail *after* the
    // RDMA listener and/or gRPC server already bound their ports but
    // *before* running_ is set true (e.g. register_to_host() fails). stop()
    // must still release those resources in that case, or the process
    // leaks the gRPC server thread and the RDMA/Mock listening socket and
    // never exits (see docs/known-issues -- "node_agent survives a failed
    // start()"). Every call below is independently idempotent/no-op-safe
    // (joinable() check, null-server check, rdma_cleanup()'s own guards),
    // so calling stop() unconditionally -- including more than once -- is
    // safe.
    running_ = false;
    if (heartbeat_thread_.joinable()) heartbeat_thread_.join();
    if (node_grpc_server_) node_grpc_server_->stop();
    data_endpoint_.rdma_cleanup();
    cmd_rtt_endpoint_.rdma_cleanup(); // no-op/safe if --cmd-rtt-port was never given
    LOG_INFO("NodeAgent", "stopped");
}

void NodeAgent::heartbeat_loop() {
    int consecutive_failures = 0;
    // Shared by reap_idle_sessions()'s result below and PAT-01's poll_reclaim()
    // result further down -- both represent "Node decided independently that
    // a session's owner is presumably gone," and need the exact same
    // device-slot-free + Host-notify handling.
    auto free_slot_and_report = [&](int alloc_id, const char* reason) {
        if (!device_mgr_->free_by_alloc_id(alloc_id)) {
            LOG_WARN("NodeAgent", "heartbeat_loop: device_mgr_ had no slot for alloc_id="
                     << alloc_id << " (already freed by some other path?)");
        }
        rdma_resource::AllocationFailureReport fail_req;
        fail_req.set_alloc_id(alloc_id);
        fail_req.set_node_uuid(node_uuid_);
        fail_req.set_reason(reason);
        rdma_resource::AllocationFailureAck ack;
        if (!host_client_->report_allocation_failure(fail_req, ack) ||
            ack.status() != rdma_resource::STATUS_OK) {
            LOG_WARN("NodeAgent", "ReportAllocationFailure failed for alloc_id=" << alloc_id
                     << " (Host may already know, or is unreachable this tick)");
        }
    };
    while (running_) {
        // WBS 14.4 Round 5 R5-04: reap any Accelerator Session idle longer
        // than config::ACCEL_SESSION_IDLE_TIMEOUT_MS -- piggybacks on this
        // already-running, already-periodic thread instead of starting a
        // new one (Ponytail -- reuse existing infrastructure).
        if (accel_mgr_) {
            auto reaped_alloc_ids = accel_mgr_->reap_idle_sessions(
                std::chrono::milliseconds(config::ACCEL_SESSION_IDLE_TIMEOUT_MS));
            // WBS E2E-14: reap_idle_sessions() only tears down the Session/
            // Tensor/Memory/Asset layer -- the GPU/NPU/FPGA device slot
            // underneath (DeviceManager, Node-local) and Host's ResourceDB
            // entry (which still thinks the allocation is ACTIVE) are a
            // separate layer this loop is responsible for freeing, the same
            // two places FreeOnNode's own call to device_mgr_->free_by_
            // alloc_id() releases for the normal client-initiated path.
            // PAT-01: this list is always empty when enable_safe_reclaim_ is
            // true -- in that mode the same event instead surfaces later
            // from poll_reclaim() below, once actually reclaimed.
            for (int alloc_id : reaped_alloc_ids) {
                free_slot_and_report(alloc_id, "accelerator session idle-timeout reaped (client likely crashed "
                                                "without SessionRelease/FreeResource)");
            }

            // PAT-01 (docs/patent/PAT01_STATE_MACHINE.md §3/§5, additive):
            // no-op when enable_safe_reclaim_ is false. Advances
            // lease-expiry/DRAINING->INVALIDATING state and returns the
            // alloc_id of every session that finished being reclaimed this
            // tick (idle-timeout- or lease-expiry-triggered only -- see
            // poll_reclaim()'s own comment for why an explicit
            // SessionRelease-triggered one is excluded here).
            auto reclaimed_alloc_ids = accel_mgr_->poll_reclaim();
            for (int alloc_id : reclaimed_alloc_ids) {
                free_slot_and_report(alloc_id, "accelerator session safely reclaimed via PAT-01 "
                                                "lease-expiry/idle-timeout (client likely crashed or abandoned it)");
            }
        }

        rdma_resource::HeartbeatRequest req;
        req.set_node_id(node_id_);
        req.set_node_uuid(node_uuid_);
        req.set_free_memory(allocator_->free_bytes());
        req.set_gpu_available(device_mgr_->free_count(InternalResourceType::GPU));
        req.set_npu_available(device_mgr_->free_count(InternalResourceType::NPU));
        req.set_fpga_available(device_mgr_->free_count(InternalResourceType::FPGA));
        req.set_timestamp_ms(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());

        // WBS 8.4: QP/CQ/MR are process-local (middleware), RX/TX/error/retry
        // are this node's RDMA NIC port sysfs counters, summed across any
        // discovered device (docs/architecture/rdma-counter-collector.md).
        rdma_resource::RdmaLiveCounters* rc = req.mutable_rdma_counters();
        rc->set_active_qp(RdmaCounters::active_qp_count());
        rc->set_active_cq(RdmaCounters::active_cq_count());
        rc->set_active_mr(RdmaMemoryManager::active_mr_count());
        uint64_t rx_bytes = 0, tx_bytes = 0, rx_errors = 0, tx_discards = 0, retry_count = 0;
        for (const auto& nic : hw_discovery::discover_rdma_nic_live_counters()) {
            rx_bytes += nic.rx_bytes;
            tx_bytes += nic.tx_bytes;
            rx_errors += nic.rx_errors;
            tx_discards += nic.tx_discards;
            retry_count += nic.retry_count;
        }
        rc->set_rx_bytes(rx_bytes);
        rc->set_tx_bytes(tx_bytes);
        rc->set_rx_errors(rx_errors);
        rc->set_tx_discards(tx_discards);
        rc->set_retry_count(retry_count);

        // WBS 16.2 (docs/architecture/accelerator-telemetry-integration.md):
        // GPU VRAM/utilization + cumulative Execute() latency, collected the
        // same way RdmaLiveCounters already is above.
        if (accel_mgr_) {
            auto snap = accel_mgr_->collect_telemetry();
            auto* at = req.mutable_accel_telemetry();
            at->set_execute_count(snap.execute_count);
            at->set_execute_total_micros(snap.execute_total_micros);
            at->set_session_create_count(snap.session_create_count);
            at->set_session_create_total_micros(snap.session_create_total_micros);
            at->set_asset_register_count(snap.asset_register_count);
            at->set_asset_register_total_micros(snap.asset_register_total_micros);
            for (const auto& g : snap.gpu) {
                auto* gp = at->add_gpu();
                gp->set_device_id(g.device_id);
                gp->set_available(g.telemetry.available);
                gp->set_vram_used_bytes(g.telemetry.vram_used_bytes);
                gp->set_vram_total_bytes(g.telemetry.vram_total_bytes);
                gp->set_utilization_percent(g.telemetry.utilization_percent);
            }
        }

        rdma_resource::HeartbeatReply reply;
        if (!host_client_->send_heartbeat(req, reply) || reply.status() != rdma_resource::STATUS_OK) {
            ++consecutive_failures;
            LOG_WARN("NodeAgent", "heartbeat failed/rejected by host (" << consecutive_failures
                     << "/" << config::HEARTBEAT_FAILS_BEFORE_RECONNECT << ")");
            // WBS 5.3 / ISSUE-007: after N straight failures, rebuild the Host
            // channel and re-register. RegisterNode is idempotent (node_uuid
            // recovers the same alias), so a spurious reconnect is harmless.
            if (consecutive_failures >= config::HEARTBEAT_FAILS_BEFORE_RECONNECT) {
                LOG_INFO("NodeAgent", "attempting Host reconnect + re-register...");
                if (register_to_host()) {
                    LOG_INFO("NodeAgent", "reconnected and re-registered");
                    consecutive_failures = 0;
                } else {
                    LOG_WARN("NodeAgent", "reconnect attempt failed, will retry next cycle");
                }
            }
        } else {
            if (consecutive_failures > 0) LOG_INFO("NodeAgent", "heartbeat recovered");
            consecutive_failures = 0;
            LOG_DEBUG("NodeAgent", "HEARTBEAT OK");
        }

        for (int i = 0; i < config::HEARTBEAT_INTERVAL_MS / 100 && running_; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
}

rdma_resource::NodeAllocReply NodeAgent::allocate_on_node(const rdma_resource::NodeAllocRequest& req) {
    rdma_resource::NodeAllocReply reply;
    reply.set_alloc_id(req.alloc_id());
    InternalResourceType type = to_internal(req.resource_type());

    if (type == InternalResourceType::MEMORY) {
        MemoryBlock block;
        if (allocator_->allocate(req.alloc_id(), req.size(), block)) {
            reply.set_status(rdma_resource::STATUS_OK);
            reply.set_remote_addr(block.mr_info.remote_addr);
            reply.set_rkey(block.mr_info.rkey);
            reply.set_size(block.size);
        } else {
            reply.set_status(rdma_resource::STATUS_NO_RESOURCE);
            reply.set_message("insufficient memory for alloc_id=" + std::to_string(req.alloc_id()));
            LOG_ERROR("NodeAgent", "ALLOC_REQ failed: " << reply.message());
        }
    } else {
        int device_id = -1;
        int count = req.count() > 0 ? req.count() : 1;
        if (device_mgr_->allocate(type, count, req.alloc_id(), device_id)) {
            reply.set_status(rdma_resource::STATUS_OK);
            reply.set_size(static_cast<uint64_t>(count));
        } else {
            reply.set_status(rdma_resource::STATUS_NO_RESOURCE);
            reply.set_message("no free " + std::string(resource_type_to_str(type)) + " device for alloc_id=" + std::to_string(req.alloc_id()));
            LOG_ERROR("NodeAgent", "ALLOC_REQ failed: " << reply.message());
        }
    }
    return reply;
}

rdma_resource::QueryHeldAllocationsReply NodeAgent::query_held_allocations() {
    // PAT-01 Round 4 R4-01 fix: exactly the same union register_to_host()
    // already computes for NodeRegisterRequest.known_alloc_ids (line ~147
    // above), just servable on demand instead of only at (re)registration
    // time, so HostAgent::register_node() can independently verify a
    // reconnecting node's self-reported list against this Node's own live
    // state before sweeping anything.
    rdma_resource::QueryHeldAllocationsReply reply;
    reply.set_status(rdma_resource::STATUS_OK);
    for (int id : device_mgr_->known_alloc_ids()) reply.add_alloc_id(id);
    for (int id : allocator_->known_alloc_ids()) reply.add_alloc_id(id);
    return reply;
}

rdma_resource::NodeFreeReply NodeAgent::free_on_node(const rdma_resource::NodeFreeRequest& req) {
    rdma_resource::NodeFreeReply reply;
    // NodeFreeRequest carries only alloc_id (no resource_type), so try the
    // memory allocator first, then fall back to searching every device
    // slot class -- alloc_id is unique per node regardless of type.
    bool ok = allocator_->free(req.alloc_id());
    if (!ok) {
        // PAT-01 R2-01/R2-02 fix (docs/verification/accelerator-session-safe-
        // reclaim/round-2-concurrency.md): previously this unconditionally
        // freed the DeviceManager slot FIRST, before the bound
        // AcceleratorSession's safe-reclaim drain even started -- so
        // AllocateResource could hand the same device_id to a brand-new
        // session while the old session's RDMA MR/backend memory was still
        // fully live (R2-01), and that stale session's later DRAIN_TIMEOUT_MS
        // quarantine then permanently destroyed the NEW session's slot
        // (R2-02), because quarantine_slot() uses the stale session's own
        // device_id field, never revalidated against current ownership.
        //
        // Fix: when safe-reclaim is enabled and this alloc_id still has a
        // live AcceleratorSession, start that session's drain FIRST and defer
        // the actual DeviceManager free until poll_reclaim() reports the
        // session actually reclaimed (success or DRAIN_TIMEOUT_MS
        // quarantine) -- heartbeat_loop()'s existing free_slot_and_report()
        // then frees the slot, the same mechanism idle-timeout/lease-expiry
        // revocation already use. This closes both R2-01 (slot is never
        // handed out while the old session is still live/DRAINING) and
        // R2-02 (if DRAIN_TIMEOUT_MS fires, quarantine_slot() still only ever
        // touches the device_id this same stale session owns -- no innocent
        // new session can be collaterally quarantined, because no new
        // session could have been given that device_id yet).
        //
        // When enable_safe_reclaim_ is false, or there is no live session for
        // this alloc_id at all (plain memory/NPU/FPGA free, or a GPU
        // alloc_id whose session was already fully reclaimed), behavior is
        // unchanged: free the slot immediately.
        // defer_device_free_for_alloc_id() also correctly handles the
        // ALREADY-draining case (client properly called SessionRelease just
        // before FreeResource) -- it does not restart that drain, it only
        // makes sure poll_reclaim() reports the alloc_id back once that
        // drain finishes, instead of this call freeing the slot right out
        // from under a still-in-progress drain.
        if (enable_safe_reclaim_ && accel_mgr_ && accel_mgr_->defer_device_free_for_alloc_id(req.alloc_id())) {
            LOG_WARN("NodeAgent", "free_on_node: alloc_id=" << req.alloc_id()
                     << " has a live AcceleratorSession -- deferring DeviceManager slot free until "
                        "safe-reclaim drain completes (PAT-01 R2-01/R2-02 fix)");
            reply.set_status(rdma_resource::STATUS_OK);
            return reply;
        }
        ok = device_mgr_->free_by_alloc_id(req.alloc_id());
    }
    // WBS 14.4 Round 4 R4-02 (High): this is the exact point where the Host
    // tells this node an alloc_id is gone -- if it was a GPU alloc_id with an
    // AcceleratorSession built on it, that session validated ownership only
    // once, at SessionCreate time, and never again. Without this, the
    // session kept operating (Mock: harmlessly; Real: against a device slot
    // DeviceManager may have already handed to a different client) with no
    // revalidation. Freeing is idempotent/no-op if no session referenced it.
    if (ok && accel_mgr_) accel_mgr_->release_sessions_for_alloc_id(req.alloc_id());

    reply.set_status(ok ? rdma_resource::STATUS_OK : rdma_resource::STATUS_NOT_FOUND);
    if (!ok) reply.set_message("alloc_id=" + std::to_string(req.alloc_id()) + " not found");
    return reply;
}
