// sdk_smoke_test -- WBS SDK-03 build+integration verification for the C++
// Public API (rdma_resource_sdk::Client/Allocation/Session). Exercises the
// same GPU vector-add round trip app/accel_test_client.cpp already verifies,
// but entirely through the SDK surface (no direct gRPC/proto/RDMA calls) --
// proves the SDK is a faithful wrapper, not a reimplementation.
//
//   ./sdk_smoke_test --host <host_ip> --port <host_grpc_port> [--n <count>]
#include "rdma_resource/client.hpp"

#include <cstdlib>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    std::string host; uint16_t port = 50051; int64_t n = 1024;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--host") host = next();
        else if (a == "--port") port = static_cast<uint16_t>(std::atoi(next().c_str()));
        else if (a == "--n") n = std::strtoll(next().c_str(), nullptr, 10);
    }
    if (host.empty()) {
        std::cerr << "Usage: sdk_smoke_test --host <ip> --port <host_grpc_port> [--n <count>]\n";
        return 1;
    }

    using namespace rdma_resource_sdk;

    Client client;
    Status st = client.connect(host, port);
    if (!st.ok()) { std::cerr << "FAIL: connect: " << st.message() << "\n"; return 1; }
    std::cout << "connect OK\n";

    std::vector<NodeInfo> nodes;
    st = client.discover_nodes(&nodes);
    if (!st.ok()) { std::cerr << "FAIL: discover_nodes: " << st.message() << "\n"; return 1; }
    std::cout << "discover_nodes OK -- " << nodes.size() << " node(s)\n";

    ResourceRequest req;
    req.gpu_count = 1;
    req.gpu_memory_mb = 1;  // tiny -- should always be satisfied, exercises the honest-check path
    Allocation alloc;
    st = client.allocate(req, &alloc);
    if (!st.ok()) { std::cerr << "FAIL: allocate: " << st.message() << "\n"; return 1; }
    std::cout << "allocate OK alloc_id=" << alloc.alloc_id() << " node_id=" << alloc.node_id()
              << " node_ip=" << alloc.node_ip() << "\n";

    Session session;
    st = alloc.create_session("cuda", &session);
    if (!st.ok()) { std::cerr << "FAIL: create_session: " << st.message() << "\n"; return 1; }
    std::cout << "create_session OK session_id=" << session.session_id() << " gpu_id=" << session.gpu_id() << "\n";

    Status mem_check = session.check_gpu_memory(req.gpu_memory_mb);
    std::cout << "check_gpu_memory: " << (mem_check.ok() ? "OK (sufficient or unchecked-by-design)"
                                                          : ("NOTE -- " + mem_check.message())) << "\n";

    TensorHandle a, b, out;
    if (!session.alloc_tensor("float32", n, &a).ok() ||
        !session.alloc_tensor("float32", n, &b).ok() ||
        !session.alloc_tensor("float32", n, &out).ok()) {
        std::cerr << "FAIL: alloc_tensor\n"; return 1;
    }
    std::cout << "alloc_tensor x3 OK\n";

    std::vector<float> va(n), vb(n), vexpected(n), vout(n, -1.0f);
    for (int64_t i = 0; i < n; ++i) { va[i] = static_cast<float>(i); vb[i] = static_cast<float>(2 * i + 1); vexpected[i] = va[i] + vb[i]; }

    if (!session.write(a, va.data(), a.bytes()).ok() || !session.write(b, vb.data(), b.bytes()).ok()) {
        std::cerr << "FAIL: write\n"; return 1;
    }
    std::cout << "write a,b OK\n";

    st = session.vector_add(a, b, out);
    if (!st.ok()) { std::cerr << "FAIL: vector_add: " << st.message() << "\n"; return 1; }
    std::cout << "vector_add OK\n";

    if (!session.read(out, vout.data(), out.bytes()).ok()) { std::cerr << "FAIL: read\n"; return 1; }

    bool match = true;
    for (int64_t i = 0; i < n; ++i) if (vout[i] != vexpected[i]) { match = false; break; }
    std::cout << "roundtrip_ok=" << (match ? "yes" : "no") << " sample out[0]=" << vout[0]
              << " expected=" << vexpected[0] << "\n";

    session.release_tensor(a);
    session.release_tensor(b);
    session.release_tensor(out);
    session.close();
    alloc.release();
    std::cout << "cleanup done\n";

    return match ? 0 : 1;
}
