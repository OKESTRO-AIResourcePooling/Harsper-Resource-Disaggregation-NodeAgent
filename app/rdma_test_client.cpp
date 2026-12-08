// rdma_test_client: standalone RDMA Middleware smoke-test tool, independent
// of the Host/Node control plane. Useful for validating the middleware
// (Mock or Real RDMA Mode) in isolation, the way ib_send_bw/ib_write_bw
// exercise libibverbs directly. Since WBS 6.2, the server accepts and
// services multiple concurrent clients -- terminal 2+3+... below can all
// run at the same time against the one server.
//
//   # terminal 1 (acts as the RDMA target, registers a buffer and prints
//   # the rkey/remote_addr a client needs to WRITE/READ against it)
//   ./rdma_test_client --server --port 6100 --size 4096
//
//   # terminal 2 (and 3, 4, ... concurrently)
//   ./rdma_test_client --client --ip 127.0.0.1 --port 6100 --mode write --size 4096
//   ./rdma_test_client --client --ip 127.0.0.1 --port 6100 --mode read  --size 4096 \
//       --remote-addr 0x<from server output> --rkey 0x<from server output>
//   ./rdma_test_client --client --ip 127.0.0.1 --port 6100 --mode send --message "hello"
#include "rdma_endpoint.h"
#include "rdma_context.h"
#include "log.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

namespace {

void print_usage() {
    std::cout <<
        "Usage:\n"
        "  rdma_test_client --server --port <port> [--ip <bind_ip>] [--size <bytes>]\n"
        "  rdma_test_client --client --ip <ip> --port <port> --mode <send|write|read> "
        "[--size <bytes>] [--remote-addr 0x..] [--rkey 0x..] [--message <text>] "
        "[--hold-ms <ms>]\n"
        "  --hold-ms   sleep this long right after connecting, before the mode's "
        "operation -- for proving two --client runs are served concurrently "
        "rather than one waiting for the other to disconnect (WBS 6.2)\n";
}

int run_server(int port, size_t size, const std::string& bind_ip) {
    std::vector<uint8_t> buf(size, 0);
    RdmaContext ctx;
    RdmaEndpoint ep;
    ep.rdma_init();
    // Bind (resolves the local device) before registering memory, so
    // rkey/remote_addr can be printed up front -- see RdmaContext::init()'s
    // doc comment for why the shared context must come from
    // bound_device_context() rather than an independent ibv_open_device().
    if (!ep.rdma_bind(bind_ip, port)) {
        std::cerr << "ERROR: rdma_bind failed\n";
        return 1;
    }
    if (!ctx.init(ep.bound_device_context())) {
        std::cerr << "WARNING: RDMA device context init failed/unavailable "
                     "(harmless in Mock Mode; in Real Mode, binding to \"0.0.0.0\" with more "
                     "than one RDMA device present cannot resolve a device until a client "
                     "connects -- pass --ip <this host's RDMA interface address> instead)\n";
    }
    ep.attach_shared_context(&ctx);
    if (!ep.rdma_register_memory(buf.data(), buf.size())) {
        std::cerr << "ERROR: memory registration failed\n";
        return 1;
    }
    std::cout << "listening on " << bind_ip << ":" << port << "\n";
    std::cout << "remote_addr=0x" << std::hex << ep.local_remote_addr() << std::dec << "\n";
    std::cout << "rkey=0x" << std::hex << ep.local_rkey() << std::dec << "\n";
    std::cout << "size=" << size << "\n";
    std::cout << "(Ctrl+C to stop)\n";

    if (!ep.rdma_start_listen()) {
        std::cerr << "ERROR: rdma_start_listen failed\n";
        return 1;
    }

    // WBS 6.2: the listener (`ep`) now stays listener-only and never becomes
    // "the" connection itself -- each accepted client is serviced
    // concurrently on its own worker thread/connection object (see
    // docs/architecture/rdma-connection-manager-parallelization.md), so
    // there is no single peer left for ep.rdma_recv() to read here. Run
    // multiple --client processes concurrently against this server (any
    // mix of write/read/send) to exercise that; accept/disconnect per
    // client is logged by the server itself.
    while (true) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
}

int run_client(const std::string& ip, int port, const std::string& mode, size_t size,
               uint64_t remote_addr, uint32_t rkey, const std::string& message, int hold_ms) {
    RdmaEndpoint ep;
    ep.rdma_init();
    if (!ep.rdma_connect(ip, port)) {
        std::cerr << "ERROR: connect to " << ip << ":" << port << " failed\n";
        return 1;
    }
    if (hold_ms > 0) {
        // WBS 6.2 concurrency testing: hold the connection open before doing
        // anything else, so a second --client run started while this one is
        // sleeping proves the server accepted both concurrently rather than
        // making the second wait for this one to disconnect first.
        std::this_thread::sleep_for(std::chrono::milliseconds(hold_ms));
    }

    if (mode == "send") {
        std::vector<uint8_t> buf(message.begin(), message.end());
        buf.push_back(0);
        bool ok = ep.rdma_send(buf.data(), buf.size());
        std::cout << (ok ? "SEND OK\n" : "SEND FAILED\n");
        ep.rdma_cleanup();
        return ok ? 0 : 1;
    }

    if (remote_addr == 0 || rkey == 0) {
        std::cerr << "ERROR: --remote-addr and --rkey are required for write/read mode\n";
        return 1;
    }

    std::vector<uint8_t> buf(size);
    bool ok;
    if (mode == "write") {
        for (size_t i = 0; i < size; ++i) buf[i] = static_cast<uint8_t>(i & 0xFF);
        ok = ep.rdma_write(buf.data(), remote_addr, rkey, size);
    } else if (mode == "read") {
        ok = ep.rdma_read(buf.data(), remote_addr, rkey, size);
        if (ok) {
            std::cout << "first_bytes=";
            for (size_t i = 0; i < std::min<size_t>(16, size); ++i) printf("%02x", buf[i]);
            std::cout << "\n";
        }
    } else {
        std::cerr << "ERROR: unknown --mode '" << mode << "'\n";
        ep.rdma_cleanup();
        return 1;
    }

    std::cout << (ok ? (mode + " OK\n") : (mode + " FAILED\n"));
    ep.rdma_cleanup();
    return ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    bool as_server = false, as_client = false;
    std::string ip, mode = "write", message = "hello-rdma";
    int port = 6100;
    size_t size = 4096;
    uint64_t remote_addr = 0;
    uint32_t rkey = 0;
    int hold_ms = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--server") as_server = true;
        else if (a == "--client") as_client = true;
        else if (a == "--ip") ip = next();
        else if (a == "--port") port = std::atoi(next().c_str());
        else if (a == "--mode") mode = next();
        else if (a == "--size") size = static_cast<size_t>(std::strtoull(next().c_str(), nullptr, 10));
        else if (a == "--remote-addr") remote_addr = std::strtoull(next().c_str(), nullptr, 16);
        else if (a == "--rkey") rkey = static_cast<uint32_t>(std::strtoul(next().c_str(), nullptr, 16));
        else if (a == "--message") message = next();
        else if (a == "--hold-ms") hold_ms = std::atoi(next().c_str());
        else if (a == "--help") { print_usage(); return 0; }
    }

    if (as_server) return run_server(port, size, ip.empty() ? "0.0.0.0" : ip);
    if (as_client) return run_client(ip, port, mode, size, remote_addr, rkey, message, hold_ms);

    print_usage();
    return 1;
}
