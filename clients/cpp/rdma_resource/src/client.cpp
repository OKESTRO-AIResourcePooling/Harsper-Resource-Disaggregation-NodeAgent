// Implementation of rdma_resource_sdk::{Client,Allocation,Session} --
// every call below is a thin wrapper over the exact RPC sequence
// app/resource_client.cpp / app/accel_test_client.cpp already use and have
// verified end-to-end (see docs/release/SDK_API_DESIGN.md §3). No new RDMA
// or gRPC logic is introduced here.
#include "rdma_resource/client.hpp"

#include <chrono>
#include <cstring>
#include <iostream>
#include <utility>

#include <grpcpp/grpcpp.h>
#include "resource_control.grpc.pb.h"
#include "accelerator_control.grpc.pb.h"
#include "tls_util.h"
#include "rdma_endpoint.h"

namespace rdma_resource_sdk {

namespace {

void set_deadline(grpc::ClientContext& ctx, int timeout_ms) {
    ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(timeout_ms));
}

Status from_grpc_status(const grpc::Status& st, const std::string& what) {
    if (st.ok()) return Status();
    StatusCode code = StatusCode::kInternal;
    switch (st.error_code()) {
        case grpc::StatusCode::UNAVAILABLE:
            code = StatusCode::kConnectionFailed; break;
        case grpc::StatusCode::DEADLINE_EXCEEDED:
            code = StatusCode::kTimeout; break;
        case grpc::StatusCode::INVALID_ARGUMENT:
            code = StatusCode::kInvalidArgument; break;
        case grpc::StatusCode::PERMISSION_DENIED:
        case grpc::StatusCode::UNAUTHENTICATED:
            code = StatusCode::kPermissionDenied; break;
        default:
            code = StatusCode::kInternal; break;
    }
    return Status(code, what + " failed: " + st.error_message());
}

std::shared_ptr<grpc::ChannelCredentials> creds_from(const TlsOptions& tls) {
    TlsConfig cfg;
    cfg.ca_path = tls.ca_path;
    cfg.cert_path = tls.cert_path;
    cfg.key_path = tls.key_path;
    return tls_util::channel_creds(cfg);
}

grpc::ChannelArguments unlimited_message_args() {
    grpc::ChannelArguments args;
    args.SetMaxReceiveMessageSize(-1);
    args.SetMaxSendMessageSize(-1);
    return args;
}

}  // namespace

// ---------------------------------------------------------------- Session --

struct Session::Impl {
    std::shared_ptr<grpc::Channel> node_channel;
    std::unique_ptr<rdma_resource::accel::AcceleratorControlService::Stub> stub;
    std::shared_ptr<grpc::Channel> host_channel;  // for check_gpu_memory()'s GetResourceStatus
    std::string node_uuid;
    std::string session_id;
    std::string session_token;
    std::string node_ip;
    int node_rdma_port = 0;
    int32_t gpu_id = -1;
    bool closed = true;
};

Session::Session() : impl_(std::make_unique<Impl>()) {}
Session::Session(Session&&) noexcept = default;
Session& Session::operator=(Session&&) noexcept = default;

Session::~Session() {
    if (impl_ && !impl_->closed) {
        Status st = close();
        if (!st.ok()) {
            std::cerr << "[rdma_resource_sdk] WARNING: Session destructor's implicit close() failed: "
                      << st.message() << "\n";
        }
    }
}

bool Session::valid() const { return impl_ && !impl_->session_id.empty(); }
const std::string& Session::session_id() const { return impl_->session_id; }
int32_t Session::gpu_id() const { return impl_ ? impl_->gpu_id : -1; }

Status Session::check_gpu_memory(int64_t requested_gpu_memory_mb, int timeout_ms) const {
    if (requested_gpu_memory_mb <= 0) return Status();  // nothing requested, nothing to check
    if (!impl_ || impl_->gpu_id < 0) {
        return Status(StatusCode::kInternal, "check_gpu_memory: gpu_id unknown (no session?)");
    }

    // Reuse HostControlService.GetResourceStatus (the exact RPC
    // Client::discover_nodes already calls) -- no new RPC. Mirrors the
    // Python rdma_resource SDK's _fetch_gpu_telemetry() (DEC-042): find this
    // session's node by node_uuid, then its GpuDeviceTelemetry by gpu_id.
    auto stub = rdma_resource::HostControlService::NewStub(impl_->host_channel);
    rdma_resource::ResourceStatusRequest req;
    rdma_resource::ResourceStatusReply reply;
    grpc::ClientContext ctx; set_deadline(ctx, timeout_ms);
    grpc::Status st = stub->GetResourceStatus(&ctx, req, &reply);
    if (!st.ok()) {
        return Status(StatusCode::kInternal, "check_gpu_memory: could not be checked (GetResourceStatus failed: "
                                              + st.error_message() + ")");
    }

    for (const auto& node : reply.nodes()) {
        if (node.node_uuid() != impl_->node_uuid) continue;
        for (const auto& gpu : node.accel_telemetry().gpu()) {
            if (gpu.device_id() != impl_->gpu_id || !gpu.available()) continue;
            if (gpu.vram_total_bytes() == 0) {
                return Status(StatusCode::kInternal,
                               "check_gpu_memory: could not be checked against real telemetry for device_id="
                               + std::to_string(impl_->gpu_id) + " (backend reports vram_total_bytes=0, e.g. Mock)");
            }
            const uint64_t requested_bytes = static_cast<uint64_t>(requested_gpu_memory_mb) * 1024 * 1024;
            if (gpu.vram_total_bytes() < requested_bytes) {
                return Status(StatusCode::kAllocationFailed,
                               "check_gpu_memory: WARNING device_id=" + std::to_string(impl_->gpu_id) + " has "
                               + std::to_string(gpu.vram_total_bytes() / (1024 * 1024)) + "MB VRAM, requested "
                               + std::to_string(requested_gpu_memory_mb) + "MB");
            }
            return Status();  // sufficient, confirmed by real telemetry
        }
    }
    return Status(StatusCode::kInternal,
                   "check_gpu_memory: could not be checked (no telemetry entry for device_id="
                   + std::to_string(impl_->gpu_id) + " on node_uuid=" + impl_->node_uuid + ")");
}

Status Session::alloc_tensor(const std::string& dtype, int64_t element_count, TensorHandle* out, int timeout_ms) {
    if (dtype != "float32") {
        return Status(StatusCode::kInvalidArgument, "alloc_tensor: only dtype=\"float32\" is supported in SDK 1.0");
    }
    const uint64_t bytes = static_cast<uint64_t>(element_count) * sizeof(float);

    rdma_resource::accel::MemoryAllocRequest ma_req;
    ma_req.set_session_id(impl_->session_id);
    ma_req.set_bytes(bytes);
    ma_req.set_session_token(impl_->session_token);
    rdma_resource::accel::MemoryAllocReply ma_reply;
    {
        grpc::ClientContext ctx; set_deadline(ctx, timeout_ms);
        grpc::Status st = impl_->stub->MemoryAlloc(&ctx, ma_req, &ma_reply);
        Status mapped = from_grpc_status(st, "MemoryAlloc");
        if (!mapped.ok()) return mapped;
        if (ma_reply.status() != rdma_resource::STATUS_OK) {
            return Status(StatusCode::kSessionFailed, "MemoryAlloc: " + ma_reply.message());
        }
    }

    rdma_resource::accel::TensorCreateRequest tc_req;
    tc_req.set_session_id(impl_->session_id);
    tc_req.set_memory_handle(ma_reply.memory_handle());
    tc_req.set_dtype("float32");
    tc_req.add_shape(element_count);
    tc_req.set_session_token(impl_->session_token);
    rdma_resource::accel::TensorCreateReply tc_reply;
    {
        grpc::ClientContext ctx; set_deadline(ctx, timeout_ms);
        grpc::Status st = impl_->stub->TensorCreate(&ctx, tc_req, &tc_reply);
        Status mapped = from_grpc_status(st, "TensorCreate");
        if (!mapped.ok()) return mapped;
        if (tc_reply.status() != rdma_resource::STATUS_OK) {
            return Status(StatusCode::kSessionFailed, "TensorCreate: " + tc_reply.message());
        }
    }

    rdma_resource::accel::TensorRdmaBindRequest rb_req;
    rb_req.set_session_id(impl_->session_id);
    rb_req.set_tensor_id(tc_reply.tensor_id());
    rb_req.set_session_token(impl_->session_token);
    rdma_resource::accel::TensorRdmaBindReply rb_reply;
    {
        grpc::ClientContext ctx; set_deadline(ctx, timeout_ms);
        grpc::Status st = impl_->stub->TensorRdmaBind(&ctx, rb_req, &rb_reply);
        Status mapped = from_grpc_status(st, "TensorRdmaBind");
        if (!mapped.ok()) return mapped;
        if (rb_reply.status() != rdma_resource::STATUS_OK) {
            return Status(StatusCode::kSessionFailed, "TensorRdmaBind: " + rb_reply.message());
        }
    }

    out->tensor_id_ = tc_reply.tensor_id();
    out->memory_handle_ = ma_reply.memory_handle();
    out->remote_addr_ = rb_reply.remote_addr();
    out->rkey_ = rb_reply.rkey();
    out->bytes_ = bytes;
    return Status();
}

Status Session::write(const TensorHandle& tensor, const void* local_data, uint64_t bytes, int timeout_ms) {
    if (bytes != tensor.bytes_) {
        return Status(StatusCode::kInvalidArgument, "write: bytes does not match the tensor's allocated size");
    }
    RdmaEndpoint ep;
    if (!ep.rdma_init() || !ep.rdma_connect(impl_->node_ip, impl_->node_rdma_port)) {
        return Status(StatusCode::kConnectionFailed, "write: RDMA connect to node data plane failed");
    }
    bool ok = ep.rdma_write(const_cast<void*>(local_data), tensor.remote_addr_, tensor.rkey_, bytes);
    ep.rdma_cleanup();
    if (!ok) return Status(StatusCode::kInternal, "write: RDMA WRITE failed");

    rdma_resource::accel::TensorCommitH2DRequest c_req;
    c_req.set_session_id(impl_->session_id);
    c_req.set_tensor_id(tensor.tensor_id_);
    c_req.set_session_token(impl_->session_token);
    rdma_resource::accel::TensorCommitH2DReply c_reply;
    grpc::ClientContext ctx; set_deadline(ctx, timeout_ms);
    grpc::Status st = impl_->stub->TensorCommitH2D(&ctx, c_req, &c_reply);
    Status mapped = from_grpc_status(st, "TensorCommitH2D");
    if (!mapped.ok()) return mapped;
    if (c_reply.status() != rdma_resource::STATUS_OK) {
        return Status(StatusCode::kSessionFailed, "TensorCommitH2D: " + c_reply.message());
    }
    return Status();
}

Status Session::read(const TensorHandle& tensor, void* local_data, uint64_t bytes, int timeout_ms) {
    if (bytes != tensor.bytes_) {
        return Status(StatusCode::kInvalidArgument, "read: bytes does not match the tensor's allocated size");
    }
    rdma_resource::accel::TensorFetchD2HRequest f_req;
    f_req.set_session_id(impl_->session_id);
    f_req.set_tensor_id(tensor.tensor_id_);
    f_req.set_session_token(impl_->session_token);
    rdma_resource::accel::TensorFetchD2HReply f_reply;
    {
        grpc::ClientContext ctx; set_deadline(ctx, timeout_ms);
        grpc::Status st = impl_->stub->TensorFetchD2H(&ctx, f_req, &f_reply);
        Status mapped = from_grpc_status(st, "TensorFetchD2H");
        if (!mapped.ok()) return mapped;
        if (f_reply.status() != rdma_resource::STATUS_OK) {
            return Status(StatusCode::kSessionFailed, "TensorFetchD2H: " + f_reply.message());
        }
    }

    RdmaEndpoint ep;
    if (!ep.rdma_init() || !ep.rdma_connect(impl_->node_ip, impl_->node_rdma_port)) {
        return Status(StatusCode::kConnectionFailed, "read: RDMA connect to node data plane failed");
    }
    bool ok = ep.rdma_read(local_data, tensor.remote_addr_, tensor.rkey_, bytes);
    ep.rdma_cleanup();
    if (!ok) return Status(StatusCode::kInternal, "read: RDMA READ failed");
    return Status();
}

Status Session::vector_add(const TensorHandle& a, const TensorHandle& b, const TensorHandle& out, int timeout_ms) {
    rdma_resource::accel::ExecuteRequest ex_req;
    ex_req.set_session_id(impl_->session_id);
    ex_req.set_session_token(impl_->session_token);
    const int32_t opcode = 1;  // OP_VECTOR_ADD, see accelerator_backend.h
    const uint64_t n = a.bytes_ / sizeof(float);
    std::string descriptor(12, '\0');
    std::memcpy(&descriptor[0], &opcode, 4);
    std::memcpy(&descriptor[4], &n, 8);
    ex_req.set_opaque_descriptor(descriptor);
    ex_req.add_input_tensor_ids(a.tensor_id_);
    ex_req.add_input_tensor_ids(b.tensor_id_);
    ex_req.add_output_tensor_ids(out.tensor_id_);

    rdma_resource::accel::ExecuteReply ex_reply;
    {
        grpc::ClientContext ctx; set_deadline(ctx, timeout_ms);
        grpc::Status st = impl_->stub->Execute(&ctx, ex_req, &ex_reply);
        Status mapped = from_grpc_status(st, "Execute");
        if (!mapped.ok()) return mapped;
        if (ex_reply.status() != rdma_resource::STATUS_OK) {
            return Status(StatusCode::kSessionFailed, "Execute: " + ex_reply.message());
        }
    }

    rdma_resource::accel::SynchronizeRequest sy_req;
    sy_req.set_session_id(impl_->session_id);
    sy_req.set_session_token(impl_->session_token);
    rdma_resource::accel::SynchronizeReply sy_reply;
    grpc::ClientContext ctx2; set_deadline(ctx2, timeout_ms);
    grpc::Status st2 = impl_->stub->Synchronize(&ctx2, sy_req, &sy_reply);
    Status mapped2 = from_grpc_status(st2, "Synchronize");
    if (!mapped2.ok()) return mapped2;
    if (sy_reply.status() != rdma_resource::STATUS_OK) {
        return Status(StatusCode::kSessionFailed, "Synchronize: " + sy_reply.message());
    }
    return Status();
}

Status Session::release_tensor(const TensorHandle& tensor, int timeout_ms) {
    rdma_resource::accel::TensorReleaseRequest tr_req;
    tr_req.set_session_id(impl_->session_id);
    tr_req.set_tensor_id(tensor.tensor_id_);
    tr_req.set_session_token(impl_->session_token);
    rdma_resource::accel::TensorReleaseReply tr_reply;
    grpc::ClientContext ctx; set_deadline(ctx, timeout_ms);
    grpc::Status st = impl_->stub->TensorRelease(&ctx, tr_req, &tr_reply);
    Status mapped = from_grpc_status(st, "TensorRelease");
    if (!mapped.ok()) return mapped;
    if (tr_reply.status() != rdma_resource::STATUS_OK) {
        return Status(StatusCode::kSessionFailed, "TensorRelease: " + tr_reply.message());
    }
    return Status();
}

Status Session::close(int timeout_ms) {
    if (!impl_ || impl_->closed) return Status();
    rdma_resource::accel::SessionReleaseRequest sr_req;
    sr_req.set_session_id(impl_->session_id);
    sr_req.set_session_token(impl_->session_token);
    rdma_resource::accel::SessionReleaseReply sr_reply;
    grpc::ClientContext ctx; set_deadline(ctx, timeout_ms);
    grpc::Status st = impl_->stub->SessionRelease(&ctx, sr_req, &sr_reply);
    impl_->closed = true;  // mark closed regardless -- do not retry an already-attempted release
    Status mapped = from_grpc_status(st, "SessionRelease");
    if (!mapped.ok()) return mapped;
    if (sr_reply.status() != rdma_resource::STATUS_OK) {
        return Status(StatusCode::kSessionFailed, "SessionRelease: " + sr_reply.message());
    }
    return Status();
}

// ------------------------------------------------------------- Allocation --

struct Allocation::Impl {
    std::shared_ptr<grpc::ChannelCredentials> node_creds;
    std::unique_ptr<rdma_resource::HostControlService::Stub> host_stub;
    std::shared_ptr<grpc::Channel> host_channel;
    int32_t alloc_id = -1;
    int32_t node_id = -1;
    std::string node_uuid;
    std::string node_ip;
    int node_grpc_port = 0;
    int node_rdma_port = 0;
    std::string ownership_key;
    bool released = true;
};

Allocation::Allocation() : impl_(std::make_unique<Impl>()) {}
Allocation::Allocation(Allocation&&) noexcept = default;
Allocation& Allocation::operator=(Allocation&&) noexcept = default;

Allocation::~Allocation() {
    if (impl_ && !impl_->released && impl_->alloc_id >= 0) {
        Status st = release();
        if (!st.ok()) {
            std::cerr << "[rdma_resource_sdk] WARNING: Allocation destructor's implicit release() failed: "
                      << st.message() << "\n";
        }
    }
}

bool Allocation::valid() const { return impl_ && impl_->alloc_id >= 0; }
int32_t Allocation::alloc_id() const { return impl_->alloc_id; }
int32_t Allocation::node_id() const { return impl_->node_id; }
const std::string& Allocation::node_ip() const { return impl_->node_ip; }

Status Allocation::create_session(const std::string& backend, Session* out, int timeout_ms) {
    rdma_resource::accel::BackendType backend_type = rdma_resource::accel::BACKEND_CUDA;
    if (backend != "cuda") {
        return Status(StatusCode::kInvalidArgument, "create_session: only backend=\"cuda\" is supported in SDK 1.0");
    }

    auto node_channel = grpc::CreateCustomChannel(
        impl_->node_ip + ":" + std::to_string(impl_->node_grpc_port),
        impl_->node_creds, unlimited_message_args());
    auto stub = rdma_resource::accel::AcceleratorControlService::NewStub(node_channel);

    rdma_resource::accel::SessionCreateRequest sc_req;
    sc_req.set_client_id("rdma_resource_sdk-cpp");
    sc_req.set_accelerator_alloc_id(impl_->alloc_id);
    sc_req.set_backend_type(backend_type);
    rdma_resource::accel::SessionCreateReply sc_reply;
    grpc::ClientContext ctx; set_deadline(ctx, timeout_ms);
    grpc::Status st = stub->SessionCreate(&ctx, sc_req, &sc_reply);
    Status mapped = from_grpc_status(st, "SessionCreate");
    if (!mapped.ok()) return mapped;
    if (sc_reply.status() != rdma_resource::STATUS_OK) {
        return Status(StatusCode::kSessionFailed, "SessionCreate: " + sc_reply.message());
    }

    out->impl_->node_channel = node_channel;
    out->impl_->stub = std::move(stub);
    out->impl_->host_channel = impl_->host_channel;
    out->impl_->node_uuid = impl_->node_uuid;
    out->impl_->session_id = sc_reply.session().session_id();
    out->impl_->session_token = sc_reply.session_token();
    out->impl_->node_ip = impl_->node_ip;
    out->impl_->node_rdma_port = impl_->node_rdma_port;
    out->impl_->gpu_id = sc_reply.session().device_id();  // additive field, DEC-042
    out->impl_->closed = false;
    return Status();
}

Status Allocation::release(int timeout_ms) {
    if (!impl_ || impl_->released || impl_->alloc_id < 0) return Status();
    rdma_resource::ResourceFreeRequest req;
    req.set_alloc_id(impl_->alloc_id);
    req.set_ownership_key(impl_->ownership_key);
    rdma_resource::ResourceFreeReply reply;
    grpc::ClientContext ctx; set_deadline(ctx, timeout_ms);
    grpc::Status st = impl_->host_stub->FreeResource(&ctx, req, &reply);
    impl_->released = true;  // mark released regardless -- do not retry an already-attempted free
    Status mapped = from_grpc_status(st, "FreeResource");
    if (!mapped.ok()) return mapped;
    if (reply.status() != rdma_resource::STATUS_OK) {
        return Status(StatusCode::kAllocationFailed, "FreeResource: " + reply.message());
    }
    return Status();
}

// ------------------------------------------------------------------ Client --

struct Client::Impl {
    std::shared_ptr<grpc::Channel> host_channel;
    std::shared_ptr<grpc::ChannelCredentials> node_creds;  // reused for every Allocation's node channel
    std::unique_ptr<rdma_resource::HostControlService::Stub> stub;
};

Client::Client() : impl_(std::make_unique<Impl>()) {}
Client::~Client() = default;
Client::Client(Client&&) noexcept = default;
Client& Client::operator=(Client&&) noexcept = default;

Status Client::connect(const std::string& host, uint16_t port, int timeout_ms, const TlsOptions& tls) {
    auto creds = creds_from(tls);
    impl_->node_creds = creds;
    impl_->host_channel = grpc::CreateCustomChannel(host + ":" + std::to_string(port), creds,
                                                     unlimited_message_args());
    impl_->stub = rdma_resource::HostControlService::NewStub(impl_->host_channel);

    // Probe the connection with the existing GetResourceStatus RPC -- no new RPC introduced.
    rdma_resource::ResourceStatusRequest req;
    rdma_resource::ResourceStatusReply reply;
    grpc::ClientContext ctx; set_deadline(ctx, timeout_ms);
    grpc::Status st = impl_->stub->GetResourceStatus(&ctx, req, &reply);
    return from_grpc_status(st, "connect");
}

Status Client::discover_nodes(std::vector<NodeInfo>* out, int timeout_ms) {
    rdma_resource::ResourceStatusRequest req;
    rdma_resource::ResourceStatusReply reply;
    grpc::ClientContext ctx; set_deadline(ctx, timeout_ms);
    grpc::Status st = impl_->stub->GetResourceStatus(&ctx, req, &reply);
    Status mapped = from_grpc_status(st, "discover_nodes");
    if (!mapped.ok()) return mapped;

    out->clear();
    out->reserve(reply.nodes_size());
    for (const auto& n : reply.nodes()) {
        NodeInfo info;
        info.node_uuid = n.node_uuid();
        info.hostname = n.metadata().hostname();
        info.node_ip = n.node_ip();
        info.alive = n.alive();
        out->push_back(std::move(info));
    }
    return Status();
}

Status Client::allocate(const ResourceRequest& req, Allocation* out, int timeout_ms) {
    rdma_resource::ResourceAllocRequest alloc_req;
    alloc_req.set_resource_type(rdma_resource::RESOURCE_GPU);
    alloc_req.set_count(req.gpu_count);
    // No idempotency_key by default -- a single allocate() call is not a
    // retry. See docs/release/SDK_API_DESIGN.md §7 for the safe-retry path.

    rdma_resource::ResourceAllocReply reply;
    grpc::ClientContext ctx; set_deadline(ctx, timeout_ms);
    grpc::Status st = impl_->stub->AllocateResource(&ctx, alloc_req, &reply);
    Status mapped = from_grpc_status(st, "allocate");
    if (!mapped.ok()) return mapped;
    if (reply.status() != rdma_resource::STATUS_OK) {
        return Status(StatusCode::kAllocationFailed, "allocate: " + reply.message());
    }

    out->impl_->node_creds = impl_->node_creds;
    out->impl_->host_stub = rdma_resource::HostControlService::NewStub(impl_->host_channel);
    out->impl_->host_channel = impl_->host_channel;
    out->impl_->alloc_id = reply.alloc_id();
    out->impl_->node_id = reply.node_id();
    out->impl_->node_uuid = reply.node_uuid();
    out->impl_->node_ip = reply.node_ip();
    out->impl_->node_grpc_port = reply.node_grpc_port();
    out->impl_->node_rdma_port = reply.node_rdma_port();
    out->impl_->ownership_key = reply.ownership_key();
    out->impl_->released = false;
    return Status();
}

}  // namespace rdma_resource_sdk
