#pragma once
#include <memory>
#include <string>
#include "resource_control.grpc.pb.h"
#include "tls_config.h"

// gRPC client used by Node Agent to reach Host Agent's HostControlService
// (RegisterNode / SendHeartbeat). One instance per Node Agent process,
// created once at startup and reused for every heartbeat.
class GrpcHostClient {
public:
    GrpcHostClient(const std::string& host_ip, int host_grpc_port, const TlsConfig& tls = {});
    ~GrpcHostClient();

    bool register_node(const rdma_resource::NodeRegisterRequest& req,
                        rdma_resource::NodeRegisterReply& reply, int timeout_ms = 5000);
    bool send_heartbeat(const rdma_resource::HeartbeatRequest& req,
                         rdma_resource::HeartbeatReply& reply, int timeout_ms = 3000);

    // WBS 7.3 (docs/architecture/node-allocation-failure-reporting.md): not
    // retried -- unlike Register/Heartbeat this is not idempotent against a
    // transient duplicate (a second report for an already-removed alloc_id
    // correctly comes back NOT_FOUND, which callers should treat as "already
    // handled", not as a reason to retry).
    bool report_allocation_failure(const rdma_resource::AllocationFailureReport& req,
                                    rdma_resource::AllocationFailureAck& reply, int timeout_ms = 5000);

private:
    std::shared_ptr<grpc::Channel> channel_;
    std::unique_ptr<rdma_resource::HostControlService::Stub> stub_;
};
