// accel_test_client: end-to-end smoke test for WBS 14.4/14.5/14.6
// (AcceleratorControlService) -- goes through the real path a client would
// use: HostControlService.AllocateResource(GPU) on Host to reserve a GPU
// and learn the owning Node, then AcceleratorControlService directly
// against that Node (same pattern AllocateResource/rdma-write-test already
// establishes for plain memory -- see app/resource_client.cpp).
//
//   ./accel_test_client --host <host_ip> --host-port <host_grpc_port>
//       [--n <float_count>] [--backend mock|real on the node_agent side]
//
// Does: AllocateResource(GPU,1) -> SessionCreate -> MemoryAlloc x3(a,b,out)
// -> TensorCreate x3 -> TensorRdmaBind x3 -> RDMA WRITE a,b -> TensorCommitH2D
// a,b -> Execute(OP_VECTOR_ADD) -> Synchronize -> TensorFetchD2H(out) ->
// RDMA READ out -> verify out[i] == a[i]+b[i] -> TensorRelease x3 ->
// SessionRelease -> FreeResource. Exits 0 only if every step succeeds and
// the data is correct.
#include "resource_control.grpc.pb.h"
#include "accelerator_control.grpc.pb.h"
#include "tls_util.h"
#include "rdma_endpoint.h"
#include "log.h"
#include <grpcpp/grpcpp.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

namespace {

void set_deadline(grpc::ClientContext& ctx, int timeout_ms = 5000) {
    ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(timeout_ms));
}

#define CHECK_STATUS(expr, label) do { \
        if (!(expr)) { std::cerr << "FAIL: " << label << "\n"; return 1; } \
    } while (0)

} // namespace

int main(int argc, char** argv) {
    std::string host_ip, node_ip;
    int host_port = 50051;
    uint64_t n = 1024;
    TlsConfig tls;
    std::string direct_node_ip; int direct_node_port = 0; // --direct-session-create debug mode

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--host") host_ip = next();
        else if (a == "--host-port") host_port = std::atoi(next().c_str());
        else if (a == "--n") n = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--tls-ca") tls.ca_path = next();
        else if (a == "--tls-cert") tls.cert_path = next();
        else if (a == "--tls-key") tls.key_path = next();
        else if (a == "--direct-node-ip") direct_node_ip = next();
        else if (a == "--direct-node-port") direct_node_port = std::atoi(next().c_str());
    }

    // Debug/security-test mode: call SessionCreate directly against a node's
    // AcceleratorControlService with whatever cert was given, skipping
    // AllocateResource entirely -- used to independently verify the mTLS
    // role check (design doc §9) rejects a non-"rdma-client" cert before
    // ever reaching the ownership check, regardless of accelerator_alloc_id.
    if (!direct_node_ip.empty()) {
        auto channel = grpc::CreateChannel(direct_node_ip + ":" + std::to_string(direct_node_port), tls_util::channel_creds(tls));
        auto stub = rdma_resource::accel::AcceleratorControlService::NewStub(channel);
        rdma_resource::accel::SessionCreateRequest req;
        req.set_client_id("direct-test"); req.set_accelerator_alloc_id(1); req.set_backend_type(rdma_resource::accel::BACKEND_CUDA);
        rdma_resource::accel::SessionCreateReply reply;
        grpc::ClientContext ctx; set_deadline(ctx);
        grpc::Status st = stub->SessionCreate(&ctx, req, &reply);
        std::cout << "direct SessionCreate: grpc_status=" << st.error_code() << " (" << st.error_message() << ")"
                  << " reply_status=" << reply.status() << "\n";
        return (st.error_code() == grpc::StatusCode::PERMISSION_DENIED) ? 0 : 1;
    }

    if (host_ip.empty()) {
        std::cerr << "Usage: accel_test_client --host <ip> --host-port <port> [--n <float_count>]\n";
        return 1;
    }

    auto host_channel = grpc::CreateChannel(host_ip + ":" + std::to_string(host_port), tls_util::channel_creds(tls));
    auto host_stub = rdma_resource::HostControlService::NewStub(host_channel);

    // 1. Reserve a GPU on some node.
    rdma_resource::ResourceAllocRequest alloc_req;
    alloc_req.set_resource_type(rdma_resource::RESOURCE_GPU);
    alloc_req.set_count(1);
    rdma_resource::ResourceAllocReply alloc_reply;
    grpc::ClientContext ctx1; set_deadline(ctx1);
    grpc::Status st1 = host_stub->AllocateResource(&ctx1, alloc_req, &alloc_reply);
    CHECK_STATUS(st1.ok() && alloc_reply.status() == rdma_resource::STATUS_OK, "AllocateResource(GPU): " << alloc_reply.message());
    int alloc_id = alloc_reply.alloc_id();
    node_ip = alloc_reply.node_ip();
    int node_grpc_port = alloc_reply.node_grpc_port();
    int node_rdma_port = alloc_reply.node_rdma_port();
    std::string ownership_key = alloc_reply.ownership_key();
    std::cout << "AllocateResource OK alloc_id=" << alloc_id << " node=" << node_ip << ":" << node_grpc_port
              << " rdma_port=" << node_rdma_port << "\n";

    auto node_channel = grpc::CreateChannel(node_ip + ":" + std::to_string(node_grpc_port), tls_util::channel_creds(tls));
    auto accel_stub = rdma_resource::accel::AcceleratorControlService::NewStub(node_channel);

    // 2. Open an Accelerator Session on that GPU.
    rdma_resource::accel::SessionCreateRequest sc_req;
    sc_req.set_client_id("accel_test_client");
    sc_req.set_accelerator_alloc_id(alloc_id);
    sc_req.set_backend_type(rdma_resource::accel::BACKEND_CUDA);
    rdma_resource::accel::SessionCreateReply sc_reply;
    grpc::ClientContext ctx2; set_deadline(ctx2);
    grpc::Status st2 = accel_stub->SessionCreate(&ctx2, sc_req, &sc_reply);
    CHECK_STATUS(st2.ok() && sc_reply.status() == rdma_resource::STATUS_OK, "SessionCreate: " << sc_reply.message());
    std::string session_id = sc_reply.session().session_id();
    std::string session_token = sc_reply.session_token();
    std::cout << "SessionCreate OK session_id=" << session_id << "\n";

    // 3. Allocate 3 GPU buffers (a, b, out), each n float32 elements.
    uint64_t bytes = n * sizeof(float);
    std::string mem[3], tensor[3];
    const char* names[3] = {"a", "b", "out"};
    for (int i = 0; i < 3; ++i) {
        rdma_resource::accel::MemoryAllocRequest ma_req;
        ma_req.set_session_id(session_id);
        ma_req.set_bytes(bytes);
        ma_req.set_session_token(session_token);
        rdma_resource::accel::MemoryAllocReply ma_reply;
        grpc::ClientContext ctx; set_deadline(ctx);
        grpc::Status st = accel_stub->MemoryAlloc(&ctx, ma_req, &ma_reply);
        CHECK_STATUS(st.ok() && ma_reply.status() == rdma_resource::STATUS_OK, "MemoryAlloc[" << names[i] << "]: " << ma_reply.message());
        mem[i] = ma_reply.memory_handle();

        rdma_resource::accel::TensorCreateRequest tc_req;
        tc_req.set_session_id(session_id);
        tc_req.set_memory_handle(mem[i]);
        tc_req.set_dtype("float32");
        tc_req.add_shape(static_cast<int64_t>(n));
        tc_req.set_session_token(session_token);
        rdma_resource::accel::TensorCreateReply tc_reply;
        grpc::ClientContext ctx3; set_deadline(ctx3);
        grpc::Status st3 = accel_stub->TensorCreate(&ctx3, tc_req, &tc_reply);
        CHECK_STATUS(st3.ok() && tc_reply.status() == rdma_resource::STATUS_OK, "TensorCreate[" << names[i] << "]: " << tc_reply.message());
        tensor[i] = tc_reply.tensor_id();
    }
    std::cout << "MemoryAlloc+TensorCreate OK (a/b/out)\n";

    // 4. Bind RDMA descriptors for all three tensors.
    uint64_t remote_addr[3]; uint32_t rkey[3];
    for (int i = 0; i < 3; ++i) {
        rdma_resource::accel::TensorRdmaBindRequest rb_req;
        rb_req.set_session_id(session_id);
        rb_req.set_tensor_id(tensor[i]);
        rb_req.set_session_token(session_token);
        rdma_resource::accel::TensorRdmaBindReply rb_reply;
        grpc::ClientContext ctx; set_deadline(ctx);
        grpc::Status st = accel_stub->TensorRdmaBind(&ctx, rb_req, &rb_reply);
        CHECK_STATUS(st.ok() && rb_reply.status() == rdma_resource::STATUS_OK, "TensorRdmaBind[" << names[i] << "]: " << rb_reply.message());
        remote_addr[i] = rb_reply.remote_addr();
        rkey[i] = rb_reply.rkey();
    }
    std::cout << "TensorRdmaBind OK\n";

    // 5. RDMA WRITE a and b into their bounce buffers.
    RdmaEndpoint ep;
    ep.rdma_init();
    CHECK_STATUS(ep.rdma_connect(node_ip, node_rdma_port), "RDMA connect to node data plane");

    std::vector<float> va(n), vb(n), vexpected(n);
    for (uint64_t i = 0; i < n; ++i) { va[i] = static_cast<float>(i); vb[i] = static_cast<float>(2 * i + 1); vexpected[i] = va[i] + vb[i]; }
    CHECK_STATUS(ep.rdma_write(va.data(), remote_addr[0], rkey[0], bytes), "RDMA WRITE a");
    CHECK_STATUS(ep.rdma_write(vb.data(), remote_addr[1], rkey[1], bytes), "RDMA WRITE b");
    std::cout << "RDMA WRITE a,b OK\n";

    // 6. Commit H2D for a and b.
    for (int i = 0; i < 2; ++i) {
        rdma_resource::accel::TensorCommitH2DRequest c_req;
        c_req.set_session_id(session_id);
        c_req.set_tensor_id(tensor[i]);
        c_req.set_session_token(session_token);
        rdma_resource::accel::TensorCommitH2DReply c_reply;
        grpc::ClientContext ctx; set_deadline(ctx);
        grpc::Status st = accel_stub->TensorCommitH2D(&ctx, c_req, &c_reply);
        CHECK_STATUS(st.ok() && c_reply.status() == rdma_resource::STATUS_OK, "TensorCommitH2D[" << names[i] << "]: " << c_reply.message());
    }
    std::cout << "TensorCommitH2D OK\n";

    // 7. Execute OP_VECTOR_ADD(a, b -> out), then Synchronize.
    rdma_resource::accel::ExecuteRequest ex_req;
    ex_req.set_session_id(session_id);
    int32_t opcode = 1; // OP_VECTOR_ADD, see accelerator_backend.h
    std::string descriptor(12, '\0');
    std::memcpy(&descriptor[0], &opcode, 4);
    std::memcpy(&descriptor[4], &n, 8);
    ex_req.set_opaque_descriptor(descriptor);
    ex_req.add_input_tensor_ids(tensor[0]);
    ex_req.add_input_tensor_ids(tensor[1]);
    ex_req.add_output_tensor_ids(tensor[2]);
    ex_req.set_session_token(session_token);
    rdma_resource::accel::ExecuteReply ex_reply;
    grpc::ClientContext ctx4; set_deadline(ctx4);
    grpc::Status st4 = accel_stub->Execute(&ctx4, ex_req, &ex_reply);
    CHECK_STATUS(st4.ok() && ex_reply.status() == rdma_resource::STATUS_OK, "Execute: " << ex_reply.message());

    rdma_resource::accel::SynchronizeRequest sy_req; sy_req.set_session_id(session_id);
    sy_req.set_session_token(session_token);
    rdma_resource::accel::SynchronizeReply sy_reply;
    grpc::ClientContext ctx5; set_deadline(ctx5);
    grpc::Status st5 = accel_stub->Synchronize(&ctx5, sy_req, &sy_reply);
    CHECK_STATUS(st5.ok() && sy_reply.status() == rdma_resource::STATUS_OK, "Synchronize: " << sy_reply.message());
    std::cout << "Execute+Synchronize OK\n";

    // 8. Fetch D2H for out, then RDMA READ it back.
    rdma_resource::accel::TensorFetchD2HRequest f_req;
    f_req.set_session_id(session_id);
    f_req.set_tensor_id(tensor[2]);
    f_req.set_session_token(session_token);
    rdma_resource::accel::TensorFetchD2HReply f_reply;
    grpc::ClientContext ctx6; set_deadline(ctx6);
    grpc::Status st6 = accel_stub->TensorFetchD2H(&ctx6, f_req, &f_reply);
    CHECK_STATUS(st6.ok() && f_reply.status() == rdma_resource::STATUS_OK, "TensorFetchD2H: " << f_reply.message());

    std::vector<float> vout(n, -1.0f);
    CHECK_STATUS(ep.rdma_read(vout.data(), remote_addr[2], rkey[2], bytes), "RDMA READ out");

    bool match = true;
    for (uint64_t i = 0; i < n; ++i) if (vout[i] != vexpected[i]) { match = false; break; }
    std::cout << "roundtrip_ok=" << (match ? "yes" : "no") << " sample out[0]=" << vout[0]
              << " expected=" << vexpected[0] << "\n";
    ep.rdma_cleanup();

    // Security check (WBS 14.4 Round 4 R4-01, Critical): session_token must
    // gate every session-scoped RPC -- a request with the right session_id
    // but a wrong/guessed token must be rejected, not just handle<->session
    // consistency (which is all that existed before the fix and was
    // trivially bypassed by enumerating the sequential session_id itself).
    bool security_ok = true;
    {
        rdma_resource::accel::SessionStatusRequest ss_req;
        ss_req.set_session_id(session_id);
        ss_req.set_session_token("0000000000000000guessed-wrong-token");
        rdma_resource::accel::SessionStatusReply ss_reply;
        grpc::ClientContext ctx; set_deadline(ctx);
        accel_stub->GetSessionStatus(&ctx, ss_req, &ss_reply);
        bool rejected = ss_reply.status() == rdma_resource::STATUS_INVALID_REQUEST;
        std::cout << "security: GetSessionStatus with wrong session_token rejected=" << (rejected ? "yes" : "no") << "\n";
        security_ok &= rejected;
    }

    // Cleanup: release tensors/session, free the GPU allocation.
    for (int i = 0; i < 3; ++i) {
        rdma_resource::accel::TensorReleaseRequest tr_req;
        tr_req.set_session_id(session_id);
        tr_req.set_tensor_id(tensor[i]);
        tr_req.set_session_token(session_token);
        rdma_resource::accel::TensorReleaseReply tr_reply;
        grpc::ClientContext ctx; set_deadline(ctx);
        accel_stub->TensorRelease(&ctx, tr_req, &tr_reply);
    }
    rdma_resource::accel::SessionReleaseRequest sr_req;
    sr_req.set_session_id(session_id);
    sr_req.set_session_token(session_token);
    rdma_resource::accel::SessionReleaseReply sr_reply;
    grpc::ClientContext ctx7; set_deadline(ctx7);
    accel_stub->SessionRelease(&ctx7, sr_req, &sr_reply);

    rdma_resource::ResourceFreeRequest free_req;
    free_req.set_alloc_id(alloc_id);
    free_req.set_ownership_key(ownership_key);
    rdma_resource::ResourceFreeReply free_reply;
    grpc::ClientContext ctx8; set_deadline(ctx8);
    host_stub->FreeResource(&ctx8, free_req, &free_reply);
    std::cout << "cleanup done\n";

    // Further security checks (WBS 14.4 design doc §9): a released session's
    // own handles must be rejected afterwards (stale credential), and a
    // SessionCreate against an alloc_id this node never granted must be
    // rejected too (ownership check) -- both before declaring success.
    {
        rdma_resource::accel::TensorRdmaBindRequest rb_req;
        rb_req.set_session_id(session_id);
        rb_req.set_tensor_id(tensor[0]);
        rb_req.set_session_token(session_token);
        rdma_resource::accel::TensorRdmaBindReply rb_reply;
        grpc::ClientContext ctx; set_deadline(ctx);
        accel_stub->TensorRdmaBind(&ctx, rb_req, &rb_reply);
        bool rejected = rb_reply.status() == rdma_resource::STATUS_NOT_FOUND;
        std::cout << "security: stale tensor_id after SessionRelease rejected=" << (rejected ? "yes" : "no") << "\n";
        security_ok &= rejected;
    }
    {
        rdma_resource::accel::SessionCreateRequest sc_req2;
        sc_req2.set_client_id("accel_test_client");
        sc_req2.set_accelerator_alloc_id(999999); // never granted on this node
        sc_req2.set_backend_type(rdma_resource::accel::BACKEND_CUDA);
        rdma_resource::accel::SessionCreateReply sc_reply2;
        grpc::ClientContext ctx; set_deadline(ctx);
        accel_stub->SessionCreate(&ctx, sc_req2, &sc_reply2);
        bool rejected = sc_reply2.status() == rdma_resource::STATUS_NOT_FOUND;
        std::cout << "security: SessionCreate with unowned accelerator_alloc_id rejected=" << (rejected ? "yes" : "no") << "\n";
        security_ok &= rejected;
    }

    return (match && security_ok) ? 0 : 1;
}
