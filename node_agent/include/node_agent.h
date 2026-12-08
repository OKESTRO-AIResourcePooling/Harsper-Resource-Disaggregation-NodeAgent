#pragma once
#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include "resource_control.pb.h"
#include "rdma_context.h"
#include "rdma_endpoint.h"
#include "resource_allocator.h"
#include "device_manager.h"
#include "accelerator_session_manager.h"
#include "config.h"
#include "tls_config.h"

class GrpcHostClient;
class GrpcNodeServer;

// Node Agent: a gRPC client of Host Agent's HostControlService (registers
// once, then sends periodic heartbeats), and simultaneously a gRPC server
// hosting NodeControlService for Host Agent to call back into
// (AllocateOnNode / FreeOnNode). The RDMA (or Mock) data-plane endpoint is
// unchanged: resource_client connects to it directly for
// rdma-write-test / rdma-read-test, bypassing Host entirely.
class NodeAgent {
public:
    NodeAgent(int node_id, const std::string& host_ip, int host_grpc_port, int node_grpc_port, int rdma_listen_port,
              uint64_t memory_pool_bytes, int gpu_count, int npu_count, int fpga_count,
              std::string node_ip_override = "", std::string node_uuid_override = "",
              rdma_resource::NodeMetadata node_metadata = {},
              rdma_resource::AcceleratorTopology node_topology = {}, TlsConfig tls = {},
              std::string accelerator_backend = "mock", std::string trt_python_path = "",
              std::string trt_script_path = "", std::string pytorch_python_path = "",
              std::string pytorch_script_path = "",
              bool enable_safe_reclaim = config::ENABLE_SAFE_RECLAIM_DEFAULT,
              int cmd_rtt_port = 0, size_t cmd_rtt_msg_size = 64, int cmd_rtt_window = 1);
    ~NodeAgent();

    bool start();
    void stop();

    rdma_resource::NodeAllocReply allocate_on_node(const rdma_resource::NodeAllocRequest& req);
    rdma_resource::NodeFreeReply free_on_node(const rdma_resource::NodeFreeRequest& req);
    // PAT-01 Round 4 R4-01 fix (docs/verification/accelerator-session-safe-reclaim/
    // round-4-security.md): lets Host independently ask this Node, live, what
    // it actually currently holds -- the same union register_to_host() already
    // reports via known_alloc_ids, exposed as its own query so Host can
    // cross-check before trusting a RegisterNode request's self-reported list.
    rdma_resource::QueryHeldAllocationsReply query_held_allocations();

    // WBS 14.4: AcceleratorControlService's RPC handlers (GrpcNodeServer)
    // delegate straight into this -- NodeAgent itself doesn't need thin
    // per-RPC wrapper methods, unlike allocate_on_node/free_on_node above
    // which predate this manager and already had their own state to guard.
    AcceleratorSessionManager& accelerator_manager() { return *accel_mgr_; }

private:
    bool register_to_host();
    void heartbeat_loop();
    void detect_local_ip();

    int node_id_;
    std::string host_ip_;
    int host_grpc_port_;
    int node_grpc_port_;
    int rdma_listen_port_;
    uint64_t memory_pool_bytes_;
    int gpu_count_, npu_count_, fpga_count_;
    std::string node_ip_override_;
    std::string node_ip_; // effective, auto-detected unless overridden
    std::string node_uuid_override_;
    std::string node_uuid_; // effective identity, resolved in start() -- see node_identity.h
    rdma_resource::NodeMetadata node_metadata_; // built in main.cpp (node_metadata.h), sent at register
    rdma_resource::AcceleratorTopology node_topology_; // built in main.cpp (accelerator_topology.h),
                                                        // sent at register. WBS 14.1 -- default-empty
                                                        // (all repeated fields) unless --auto-detect.
    TlsConfig tls_; // mTLS material for both the NodeControlService server and the Host client channel
    std::string accelerator_backend_; // "mock" (default) or "real" -- WBS 14.4, --accelerator-backend flag
    std::string trt_python_path_; // WBS 15.4 --trt-python-path; empty = TensorRT Engine Cache unavailable
    std::string trt_script_path_; // WBS 15.4 --trt-script-path (node_agent/scripts/trt_run_once.py)
    std::string pytorch_python_path_; // WBS E2E-07 --pytorch-python-path; empty = PyTorch model execution unavailable
    std::string pytorch_script_path_; // WBS E2E-07 --pytorch-script-path (node_agent/scripts/pytorch_run_once.py)
    bool enable_safe_reclaim_; // PAT-01 --enable-safe-reclaim, default config::ENABLE_SAFE_RECLAIM_DEFAULT (false)
    int cmd_rtt_port_; // WBS CERT-01 --cmd-rtt-port, 0 = disabled (default) -- see cmd_rtt_endpoint_ below
    size_t cmd_rtt_msg_size_; // WBS CERT-01 --cmd-rtt-msg-size, payload bytes for the echo ping
    int cmd_rtt_window_; // WBS CERT-02 --cmd-rtt-window, RECV WRs service_peer_echo() keeps pre-posted (default 1)

    std::atomic<bool> running_{false};
    std::thread heartbeat_thread_;

    RdmaContext shared_rdma_ctx_;
    RdmaEndpoint data_endpoint_;
    // WBS CERT-01 (공인인증 성능평가, cmd-rtt test): a second, independent RDMA
    // listener used only for the cmd-rtt echo responder (RdmaEndpoint::
    // enable_echo_responder()) -- deliberately its own RdmaContext/port,
    // never the shared_rdma_ctx_/data_endpoint_ above, so this test path can
    // never interfere with the production Tensor/Memory RDMA data plane.
    // Only bound/started when cmd_rtt_port_ > 0 (see start()).
    RdmaEndpoint cmd_rtt_endpoint_;
    std::unique_ptr<ResourceAllocator> allocator_;
    std::unique_ptr<DeviceManager> device_mgr_;
    std::unique_ptr<AcceleratorSessionManager> accel_mgr_;

    std::unique_ptr<GrpcHostClient> host_client_;
    std::unique_ptr<GrpcNodeServer> node_grpc_server_;
};
