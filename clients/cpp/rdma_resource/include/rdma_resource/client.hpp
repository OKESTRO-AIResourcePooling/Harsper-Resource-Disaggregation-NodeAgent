// rdma_resource_sdk -- ergonomic C++ Public API over this project's RDMA
// Remote GPU Resource Distribution System (WBS SDK-02/SDK-03). Every method
// below is a thin wrapper over existing gRPC RPCs already implemented and
// verified by app/resource_client.cpp / app/accel_test_client.cpp -- no new
// RDMA/gRPC logic is introduced here (docs/release/SDK_API_DESIGN.md).
//
// Namespace note: the generated protobuf code for proto/resource_control.proto
// already occupies the `rdma_resource` C++ namespace (`package rdma_resource;`,
// e.g. `rdma_resource::StatusCode`/`rdma_resource::HostControlService`). This
// SDK therefore lives in the sibling namespace `rdma_resource_sdk` to avoid a
// real symbol collision (discovered while implementing SDK-03, not guessed --
// see SDK_API_DESIGN.md §3). Internal gRPC/protobuf types are never exposed in
// this header; implementation details live behind a pimpl in client.cpp.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rdma_resource_sdk {

enum class StatusCode {
    kOk = 0,
    kConnectionFailed,   // could not reach Host/Node
    kTimeout,            // timeout_ms exceeded
    kInvalidArgument,
    kAllocationFailed,   // Host rejected AllocateResource (capacity/scheduler)
    kSessionFailed,      // Accelerator Session create/execute failed
    kPermissionDenied,   // mTLS/authorize_any rejected the call
    kInternal,
};

// Never throws; every fallible call returns one of these instead of an
// exception (matches this codebase's existing grpc::Status-return style).
class Status {
public:
    Status() : code_(StatusCode::kOk) {}
    Status(StatusCode code, std::string message) : code_(code), message_(std::move(message)) {}

    bool ok() const { return code_ == StatusCode::kOk; }
    StatusCode code() const { return code_; }
    const std::string& message() const { return message_; }

private:
    StatusCode code_;
    std::string message_;
};

// Optional mTLS material (empty = insecure channel, the existing default --
// see grpc_control/include/tls_config.h, reused as-is, not reimplemented).
struct TlsOptions {
    std::string ca_path;
    std::string cert_path;
    std::string key_path;
};

struct ResourceRequest {
    int32_t gpu_count = 0;
    // Best-effort only -- HostControlService.AllocateResource is count-based
    // for GPU (ISSUE-032), so this is never enforced server-side. SDK-03
    // honesty policy (matches the Python SDK, DEC-042): pass this value to
    // Session::check_gpu_memory() once a Session exists (gpu_id is only
    // known then) to get one of three honest outcomes instead of silently
    // assuming the request was honored.
    int64_t gpu_memory_mb = 0;
    bool rdma_required = false;
};

struct NodeInfo {
    std::string node_uuid;
    std::string hostname;
    std::string node_ip;
    bool alive = false;
};

// One GPU buffer allocated + RDMA-bound inside an Accelerator Session.
// remote_addr/rkey (needed to WRITE/READ it) are kept private -- callers
// never see RDMA internals, only Session::write()/read().
class TensorHandle {
public:
    TensorHandle() = default;
    bool valid() const { return !tensor_id_.empty(); }
    uint64_t bytes() const { return bytes_; }

private:
    friend class Session;
    std::string tensor_id_;
    std::string memory_handle_;
    uint64_t remote_addr_ = 0;
    uint32_t rkey_ = 0;
    uint64_t bytes_ = 0;
};

// One Accelerator Session opened on a GPU already allocated via
// Client::allocate(). Not thread-safe (docs/release/SDK_API_DESIGN.md §6) --
// one Session must not be used from multiple threads concurrently without
// external synchronization.
class Session {
public:
    Session();
    Session(Session&&) noexcept;
    Session& operator=(Session&&) noexcept;
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    ~Session();  // calls close() if not already closed; never throws

    bool valid() const;
    const std::string& session_id() const;

    // The backend's own runtime device ordinal this session is bound to
    // (accelerator_control.proto's AcceleratorSession.device_id, additive
    // field -- added in DEC-042/entry 44, same enumeration domain as
    // GpuDeviceTelemetry.device_id, NOT a PCI topology index). -1 if unknown.
    int32_t gpu_id() const;

    // Client-side VRAM-sufficiency check against real telemetry, run once
    // gpu_id() is known (only after this Session exists -- see DEC-042/
    // Python rdma_resource for why this can't happen any earlier). Honesty
    // policy for ResourceRequest::gpu_memory_mb (never enforced server-side,
    // ISSUE-032): returns ok() with an empty message if gpu_memory_mb was 0
    // or telemetry confirmed sufficient VRAM; returns a non-ok Status with a
    // human-readable warning if VRAM is insufficient OR telemetry could not
    // be read -- never silently claims success without evidence.
    Status check_gpu_memory(int64_t requested_gpu_memory_mb, int timeout_ms = 5000) const;

    // Allocates a GPU buffer and RDMA-binds a tensor over it (collapses
    // accel_test_client.cpp's MemoryAlloc+TensorCreate+TensorRdmaBind).
    // dtype is currently only "float32" -- the one dtype the backend's
    // OP_VECTOR_ADD understands (ISSUE-031-style honest limitation, not
    // generalized until a second dtype is actually needed).
    Status alloc_tensor(const std::string& dtype, int64_t element_count, TensorHandle* out, int timeout_ms = 5000);

    // RDMA WRITEs local_data into the tensor's bound buffer, then commits
    // it H2D (collapses the RDMA WRITE + TensorCommitH2D pair).
    Status write(const TensorHandle& tensor, const void* local_data, uint64_t bytes, int timeout_ms = 5000);

    // Fetches the tensor D2H, then RDMA READs it into local_data (collapses
    // TensorFetchD2H + RDMA READ).
    Status read(const TensorHandle& tensor, void* local_data, uint64_t bytes, int timeout_ms = 5000);

    // Runs the one opcode the Mock/Real backend implements generically today
    // (OP_VECTOR_ADD: out = a + b, element-wise float32) and waits for
    // completion (collapses Execute + Synchronize). Arbitrary PyTorch/
    // TensorFlow/TensorRT workloads go through the Python
    // clients/python/rdma_resource SDK's Allocation.infer() instead -- this
    // C++ path intentionally does not re-expose the asset-register/
    // framework-execute machinery (no second real C++ use case yet,
    // Ponytail "do not generalize before the second real use case").
    Status vector_add(const TensorHandle& a, const TensorHandle& b, const TensorHandle& out, int timeout_ms = 10000);

    Status release_tensor(const TensorHandle& tensor, int timeout_ms = 5000);
    Status close(int timeout_ms = 5000);

private:
    friend class Allocation;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// One GPU (or other resource) reservation on the Host. Move-only -- RAII
// releases the allocation in the destructor if release() was never called
// explicitly (errors during that implicit release are logged, never thrown).
class Allocation {
public:
    Allocation();
    Allocation(Allocation&&) noexcept;
    Allocation& operator=(Allocation&&) noexcept;
    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;
    ~Allocation();

    bool valid() const;
    int32_t alloc_id() const;
    int32_t node_id() const;
    const std::string& node_ip() const;

    Status create_session(const std::string& backend, Session* out, int timeout_ms = 5000);
    Status release(int timeout_ms = 5000);

private:
    friend class Client;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class Client {
public:
    Client();
    ~Client();
    Client(Client&&) noexcept;
    Client& operator=(Client&&) noexcept;
    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;

    // Opens the gRPC channel to Host Agent and probes it with the existing
    // GetResourceStatus RPC (no new RPC) -- returns kConnectionFailed if
    // that probe fails rather than deferring the failure to the first
    // allocate() call.
    Status connect(const std::string& host, uint16_t port = 50051, int timeout_ms = 5000,
                    const TlsOptions& tls = {});

    Status discover_nodes(std::vector<NodeInfo>* out, int timeout_ms = 5000);
    Status allocate(const ResourceRequest& req, Allocation* out, int timeout_ms = 10000);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rdma_resource_sdk
