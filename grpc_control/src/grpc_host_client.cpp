#include "grpc_host_client.h"
#include "tls_util.h"
#include "retry.h"
#include "log.h"
#include <grpcpp/grpcpp.h>
#include <chrono>

// NOTE: no `using namespace rdma_resource;` -- proto's `enum ResourceType`
// collides with this project's internal `enum class ResourceType` wherever
// both are visible in the same translation unit. All proto types below are
// referenced with an explicit `rdma_resource::` qualifier.

GrpcHostClient::GrpcHostClient(const std::string& host_ip, int host_grpc_port, const TlsConfig& tls) {
    std::string target = host_ip + ":" + std::to_string(host_grpc_port);
    channel_ = grpc::CreateChannel(target, tls_util::channel_creds(tls));
    stub_ = rdma_resource::HostControlService::NewStub(channel_);
    LOG_DEBUG("GrpcHostClient", "channel created to " << target << (tls.enabled() ? " (mTLS)" : " (insecure)"));
}

GrpcHostClient::~GrpcHostClient() = default;

bool GrpcHostClient::register_node(const rdma_resource::NodeRegisterRequest& req,
                                    rdma_resource::NodeRegisterReply& reply, int timeout_ms) {
    // RegisterNode is idempotent (node_uuid -> same alias), safe to retry.
    grpc::Status status = grpc_retry::call_with_retry([&] {
        grpc::ClientContext ctx;
        ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(timeout_ms));
        return stub_->RegisterNode(&ctx, req, &reply);
    });
    if (!status.ok()) {
        LOG_ERROR("GrpcHostClient", "RegisterNode RPC failed: " << status.error_message());
        return false;
    }
    return true;
}

bool GrpcHostClient::send_heartbeat(const rdma_resource::HeartbeatRequest& req,
                                     rdma_resource::HeartbeatReply& reply, int timeout_ms) {
    // SendHeartbeat is idempotent, safe to retry.
    grpc::Status status = grpc_retry::call_with_retry([&] {
        grpc::ClientContext ctx;
        ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(timeout_ms));
        return stub_->SendHeartbeat(&ctx, req, &reply);
    });
    if (!status.ok()) {
        LOG_WARN("GrpcHostClient", "SendHeartbeat RPC failed: " << status.error_message());
        return false;
    }
    return true;
}

bool GrpcHostClient::report_allocation_failure(const rdma_resource::AllocationFailureReport& req,
                                                rdma_resource::AllocationFailureAck& reply, int timeout_ms) {
    grpc::ClientContext ctx;
    ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(timeout_ms));
    grpc::Status status = stub_->ReportAllocationFailure(&ctx, req, &reply);
    if (!status.ok()) {
        LOG_ERROR("GrpcHostClient", "ReportAllocationFailure RPC failed: " << status.error_message());
        return false;
    }
    return true;
}
