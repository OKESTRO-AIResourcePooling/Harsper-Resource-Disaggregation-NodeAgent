#pragma once
#include <memory>
#include <string>
#include "resource_control.grpc.pb.h"
#include "tls_config.h"

// gRPC client used by Host Agent to reach one specific Node Agent's
// NodeControlService (AllocateOnNode / FreeOnNode). SessionManager owns one
// instance per registered node, keyed by node_id.
class GrpcNodeClient {
public:
    GrpcNodeClient(const std::string& node_ip, int node_grpc_port, const TlsConfig& tls = {});
    ~GrpcNodeClient();

    bool allocate_on_node(const rdma_resource::NodeAllocRequest& req,
                          rdma_resource::NodeAllocReply& reply, int timeout_ms = 5000);
    bool free_on_node(const rdma_resource::NodeFreeRequest& req,
                      rdma_resource::NodeFreeReply& reply, int timeout_ms = 5000);
    // PAT-01 Round 4 R4-01 fix -- see grpc_node_client.cpp for why this must
    // always use this instance's own, already-established channel target.
    bool query_held_allocations(rdma_resource::QueryHeldAllocationsReply& reply, int timeout_ms = 3000);

private:
    std::shared_ptr<grpc::Channel> channel_;
    std::unique_ptr<rdma_resource::NodeControlService::Stub> stub_;
};
