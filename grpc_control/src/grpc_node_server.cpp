#include "grpc_node_server.h"
#include "node_agent.h"
#include "tls_util.h"
#include "peer_identity.h"
#include "resource_control.grpc.pb.h"
#include "accelerator_control.grpc.pb.h"
#include "log.h"
#include <grpcpp/grpcpp.h>

// NOTE: no `using namespace rdma_resource;` -- see host_agent.cpp for why
// (collides with the internal `enum class ResourceType`).

namespace {
constexpr const char* kDenied = "unauthorized: mTLS peer identity does not permit this RPC";
}

// RPC-level authorization (WBS 11.1/11.2, docs/architecture/
// grpc-authorization.md §3.3): only Host (CN=rdma-host) may call into
// NodeControlService. No-op when mTLS is disabled.
//
// WBS 14.4/14.5/14.6: AcceleratorControlService is registered on this same
// server/port (design doc §5) and authorized for "rdma-client" -- the same
// cert a caller already used to get accelerator_alloc_id from
// HostControlService.AllocateResource(GPU). Handlers are thin: all real
// logic lives in AcceleratorSessionManager (accessed via
// NodeAgent::accelerator_manager()).
struct GrpcNodeServer::Impl : public rdma_resource::NodeControlService::Service,
                               public rdma_resource::accel::AcceleratorControlService::Service {
    NodeAgent& agent;
    TlsConfig tls;
    std::unique_ptr<grpc::Server> server;

    Impl(NodeAgent& a, const TlsConfig& t) : agent(a), tls(t) {}

    grpc::Status AllocateOnNode(grpc::ServerContext* ctx, const rdma_resource::NodeAllocRequest* req,
                                 rdma_resource::NodeAllocReply* reply) override {
        if (!peer_identity::authorize(ctx, tls.enabled(), "rdma-host", "AllocateOnNode", "GrpcNodeServer"))
            return grpc::Status(grpc::StatusCode::PERMISSION_DENIED, kDenied);
        *reply = agent.allocate_on_node(*req);
        return grpc::Status::OK;
    }

    grpc::Status FreeOnNode(grpc::ServerContext* ctx, const rdma_resource::NodeFreeRequest* req,
                             rdma_resource::NodeFreeReply* reply) override {
        if (!peer_identity::authorize(ctx, tls.enabled(), "rdma-host", "FreeOnNode", "GrpcNodeServer"))
            return grpc::Status(grpc::StatusCode::PERMISSION_DENIED, kDenied);
        *reply = agent.free_on_node(*req);
        return grpc::Status::OK;
    }

    // PAT-01 Round 4 R4-01 fix (docs/verification/accelerator-session-safe-
    // reclaim/round-4-security.md): Host-only, same authorization as
    // AllocateOnNode/FreeOnNode above.
    grpc::Status QueryHeldAllocations(grpc::ServerContext* ctx,
                                       const rdma_resource::QueryHeldAllocationsRequest* req,
                                       rdma_resource::QueryHeldAllocationsReply* reply) override {
        if (!peer_identity::authorize(ctx, tls.enabled(), "rdma-host", "QueryHeldAllocations", "GrpcNodeServer"))
            return grpc::Status(grpc::StatusCode::PERMISSION_DENIED, kDenied);
        (void)req;
        *reply = agent.query_held_allocations();
        return grpc::Status::OK;
    }

#define ACCEL_RPC(Name, ReqType, ReplyType) \
    grpc::Status Name(grpc::ServerContext* ctx, const rdma_resource::accel::ReqType* req, \
                       rdma_resource::accel::ReplyType* reply) override { \
        if (!peer_identity::authorize(ctx, tls.enabled(), "rdma-client", #Name, "GrpcNodeServer")) \
            return grpc::Status(grpc::StatusCode::PERMISSION_DENIED, kDenied); \
        *reply = agent.accelerator_manager().Name(*req); \
        return grpc::Status::OK; \
    }
    ACCEL_RPC(SessionCreate, SessionCreateRequest, SessionCreateReply)
    ACCEL_RPC(SessionRelease, SessionReleaseRequest, SessionReleaseReply)
    ACCEL_RPC(GetSessionStatus, SessionStatusRequest, SessionStatusReply)
    ACCEL_RPC(MemoryAlloc, MemoryAllocRequest, MemoryAllocReply)
    ACCEL_RPC(MemoryFree, MemoryFreeRequest, MemoryFreeReply)
    ACCEL_RPC(TensorCreate, TensorCreateRequest, TensorCreateReply)
    ACCEL_RPC(TensorRelease, TensorReleaseRequest, TensorReleaseReply)
    ACCEL_RPC(TensorRdmaBind, TensorRdmaBindRequest, TensorRdmaBindReply)
    ACCEL_RPC(TensorCommitH2D, TensorCommitH2DRequest, TensorCommitH2DReply)
    ACCEL_RPC(TensorFetchD2H, TensorFetchD2HRequest, TensorFetchD2HReply)
    ACCEL_RPC(Execute, ExecuteRequest, ExecuteReply)
    ACCEL_RPC(Synchronize, SynchronizeRequest, SynchronizeReply)
    ACCEL_RPC(AssetRegister, AssetRegisterRequest, AssetRegisterReply)
    ACCEL_RPC(AssetRelease, AssetReleaseRequest, AssetReleaseReply)
    // PAT-01, additive (docs/patent/PAT01_STATE_MACHINE.md §3.2/§4.3, PROPOSED).
    ACCEL_RPC(SessionRenewLease, SessionRenewLeaseRequest, SessionRenewLeaseReply)
    ACCEL_RPC(TensorReadComplete, TensorReadCompleteRequest, TensorReadCompleteReply)
#undef ACCEL_RPC

    // WBS 17/MON-05: unlike every RPC above, the Web Monitoring Plane's
    // read-only "rdma-monitor" cert must also be able to call this one (it
    // has no session_token for any session and never will) -- same
    // authorize_any() pattern GetResourceStatus/QueryAllocation already use
    // on the Host side (grpc_host_server.cpp), not the single-CN authorize()
    // every other ACCEL_RPC here uses.
    grpc::Status ListSessions(grpc::ServerContext* ctx, const rdma_resource::accel::ListSessionsRequest* req,
                               rdma_resource::accel::ListSessionsReply* reply) override {
        if (!peer_identity::authorize_any(ctx, tls.enabled(), {"rdma-client", "rdma-monitor"},
                                           "ListSessions", "GrpcNodeServer"))
            return grpc::Status(grpc::StatusCode::PERMISSION_DENIED, kDenied);
        *reply = agent.accelerator_manager().ListSessions(*req);
        return grpc::Status::OK;
    }
};

GrpcNodeServer::GrpcNodeServer(NodeAgent& agent, const TlsConfig& tls)
    : impl_(std::make_unique<Impl>(agent, tls)) {}

GrpcNodeServer::~GrpcNodeServer() {
    stop();
}

bool GrpcNodeServer::start(int port) {
    std::string addr = "0.0.0.0:" + std::to_string(port);
    grpc::ServerBuilder builder;
    // WBS E2E-07 (docs/tests/CAT_DOG_E2E_GAP_ANALYSIS.md): gRPC's compiled-in
    // default (4MB) silently rejected a real PyTorch model upload (AssetRegister's
    // `blob`, tens of MB for even a small CNN) long before AcceleratorSessionManager
    // ever saw it -- discovered live via RESOURCE_EXHAUSTED on a 44MB ResNet18.
    // AssetRegister's own 2GiB cap (accelerator_session_manager.cpp,
    // kMaxEngineBlobBytes, WBS 15.4 Round 2 R2-02) is already the real size
    // limit for this RPC; -1 here just stops the transport layer from being a
    // second, undocumented, much smaller one.
    builder.SetMaxReceiveMessageSize(-1);
    builder.SetMaxSendMessageSize(-1);
    try {
        builder.AddListeningPort(addr, tls_util::server_creds(impl_->tls));
    } catch (const std::exception& e) {
        LOG_ERROR("GrpcNodeServer", "TLS setup failed: " << e.what());
        return false;
    }
    builder.RegisterService(static_cast<rdma_resource::NodeControlService::Service*>(impl_.get()));
    builder.RegisterService(static_cast<rdma_resource::accel::AcceleratorControlService::Service*>(impl_.get()));

    impl_->server = builder.BuildAndStart();
    if (!impl_->server) {
        LOG_ERROR("GrpcNodeServer", "failed to start NodeControlService on " << addr);
        return false;
    }
    LOG_INFO("GrpcNodeServer", "NodeControlService + AcceleratorControlService listening on " << addr
             << (impl_->tls.enabled() ? " (mTLS)" : " (INSECURE)"));
    return true;
}

void GrpcNodeServer::stop() {
    if (impl_ && impl_->server) {
        impl_->server->Shutdown();
        impl_->server.reset();
    }
}
