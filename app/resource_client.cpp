// resource_client: CLI application for the Application Layer.
//
//   ./resource_client --host <ip> --port <host_grpc_port> --alloc memory --size <bytes>
//   ./resource_client --host <ip> --port <port> --alloc gpu --count <n>
//   ./resource_client --host <ip> --port <port> --status
//   ./resource_client --host <ip> --port <port> --free <alloc_id>
//   ./resource_client --host <ip> --port <port> --rdma-write-test <alloc_id>
//   ./resource_client --host <ip> --port <port> --rdma-read-test <alloc_id>
//   ./resource_client --host <ip> --port <port> --report-alloc-failure <alloc_id>
//       --node-uuid <uuid> [--reason <text>]   (diagnostic/fault-injection, WBS 7.3)
//
// Control-plane requests (alloc/free/status) are gRPC unary calls against
// Host Agent's HostControlService. RDMA read/write tests first call
// QueryAllocation to learn the allocation's owning node + rkey/remote_addr,
// then connect directly to that Node Agent's RDMA (or Mock) data-plane
// endpoint to exercise the transfer -- the RDMA Data Plane is untouched by
// this gRPC migration.
//
// NOTE: this file never needs the internal `enum class ResourceType`
// (common/include/resource_type.h) -- it only ever talks the proto's
// `rdma_resource::ResourceType` enum, so that header is intentionally not
// included, and no `using namespace rdma_resource;` is used either (that
// would just reintroduce the same ambiguity risk elsewhere in the project).
#include "resource_control.grpc.pb.h"
#include "tls_util.h"
#include "log.h"
#include "rdma_endpoint.h"
#include <grpcpp/grpcpp.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

namespace {

using GrpcResourceType = rdma_resource::ResourceType;

std::unique_ptr<rdma_resource::HostControlService::Stub> make_stub(const std::string& host, int port,
                                                                   const TlsConfig& tls) {
    std::string target = host + ":" + std::to_string(port);
    auto channel = grpc::CreateChannel(target, tls_util::channel_creds(tls));
    return rdma_resource::HostControlService::NewStub(channel);
}

// grpc::ClientContext is move/copy-disabled, so it cannot be returned by
// value -- callers construct one on the stack and pass it here by reference.
void set_deadline(grpc::ClientContext& ctx, int timeout_ms = 5000) {
    ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(timeout_ms));
}

void print_usage() {
    std::cout <<
        "Usage:\n"
        "  resource_client --host <ip> [--port <host_grpc_port>] --alloc <memory|gpu|npu|fpga|custom> "
        "[--size <bytes>] [--count <n>] [--idempotency-key <key>]\n"
        "  resource_client --host <ip> [--port <port>] --status\n"
        "  resource_client --host <ip> [--port <port>] --free <alloc_id> --ownership-key <key>\n"
        "      --ownership-key is the value --alloc printed as ownership_key=... (WBS 7.4) -- Host\n"
        "      rejects a free whose key doesn't match, even for a valid alloc_id.\n"
        "      --idempotency-key: retrying --alloc with the same key returns the original\n"
        "      allocation's result instead of allocating again.\n"
        "  resource_client --host <ip> [--port <port>] --rdma-write-test <alloc_id>\n"
        "  resource_client --host <ip> [--port <port>] --rdma-read-test <alloc_id>\n"
        "  resource_client --host <ip> [--port <port>] --report-alloc-failure <alloc_id> "
        "--node-uuid <uuid> [--reason <text>]\n"
        "      diagnostic/fault-injection only (WBS 7.3) -- simulates a Node reporting its own\n"
        "      allocation failure. --node-uuid must be the alloc_id's actual owning node (see\n"
        "      --status); Host rejects a mismatched node_uuid.\n"
        "  resource_client --host <ip> [--port <port>] --scheduler-decisions <limit>\n"
        "      diagnostic (WBS MON-06) -- dumps recent Scheduler decisions (candidate scores/\n"
        "      reject reasons + selection). limit=0 means server default (most recent 200).\n";
}

GrpcResourceType to_grpc_type(const std::string& s) {
    if (s == "memory") return rdma_resource::RESOURCE_MEMORY;
    if (s == "gpu") return rdma_resource::RESOURCE_GPU;
    if (s == "npu") return rdma_resource::RESOURCE_NPU;
    if (s == "fpga") return rdma_resource::RESOURCE_FPGA;
    if (s == "custom") return rdma_resource::RESOURCE_CUSTOM_ACCELERATOR;
    return rdma_resource::RESOURCE_NONE;
}

int do_alloc(rdma_resource::HostControlService::Stub& stub, GrpcResourceType type, uint64_t size, int32_t count,
             const std::string& idempotency_key) {
    rdma_resource::ResourceAllocRequest req;
    req.set_resource_type(type);
    req.set_size(size);
    req.set_count(count);
    req.set_idempotency_key(idempotency_key); // WBS 7.4; empty = no dedup (default)

    rdma_resource::ResourceAllocReply reply;
    grpc::ClientContext ctx;
    set_deadline(ctx);
    grpc::Status status = stub.AllocateResource(&ctx, req, &reply);
    if (!status.ok()) {
        std::cerr << "ERROR: AllocateResource RPC failed: " << status.error_message() << "\n";
        return 1;
    }

    if (reply.status() != rdma_resource::STATUS_OK) {
        std::cout << "ALLOC FAILED\n";
        if (!reply.message().empty()) std::cout << "reason=" << reply.message() << "\n";
        return 1;
    }

    std::cout << "ALLOC SUCCESS\n";
    std::cout << "alloc_id=" << reply.alloc_id() << "\n";
    std::cout << "node_id=" << reply.node_id() << "\n";
    std::cout << "ownership_key=" << reply.ownership_key() << "\n"; // required to --free this alloc (WBS 7.4)
    if (type == rdma_resource::RESOURCE_MEMORY) {
        std::cout << "remote_addr=0x" << std::hex << reply.remote_addr() << std::dec << "\n";
        std::cout << "rkey=0x" << std::hex << reply.rkey() << std::dec << "\n";
        std::cout << "size=" << reply.size() << "\n";
    } else {
        std::cout << "count=" << reply.size() << "\n";
    }
    return 0;
}

int do_free(rdma_resource::HostControlService::Stub& stub, int alloc_id, const std::string& ownership_key) {
    rdma_resource::ResourceFreeRequest req;
    req.set_alloc_id(alloc_id);
    req.set_ownership_key(ownership_key); // required (WBS 7.4) -- from --alloc's ownership_key= output

    rdma_resource::ResourceFreeReply reply;
    grpc::ClientContext ctx;
    set_deadline(ctx);
    grpc::Status status = stub.FreeResource(&ctx, req, &reply);
    if (!status.ok()) {
        std::cerr << "ERROR: FreeResource RPC failed: " << status.error_message() << "\n";
        return 1;
    }

    if (reply.status() == rdma_resource::STATUS_OK) {
        std::cout << "FREE SUCCESS\nalloc_id=" << alloc_id << "\n";
        return 0;
    }
    std::cout << "FREE FAILED\n";
    if (!reply.message().empty()) std::cout << "reason=" << reply.message() << "\n";
    return 1;
}

// Diagnostic/fault-injection tool (WBS 7.3, docs/architecture/
// node-allocation-failure-reporting.md, .claude/skills/fault-injection):
// simulates a Node discovering on its own that alloc_id is no longer valid
// and reporting it to Host asynchronously. node_uuid must match the node
// that actually owns alloc_id -- Host rejects it otherwise (ownership
// check), so this cannot be used to force-free someone else's allocation.
int do_report_alloc_failure(rdma_resource::HostControlService::Stub& stub, int alloc_id,
                             const std::string& node_uuid, const std::string& reason) {
    rdma_resource::AllocationFailureReport req;
    req.set_alloc_id(alloc_id);
    req.set_node_uuid(node_uuid);
    req.set_reason(reason);

    rdma_resource::AllocationFailureAck ack;
    grpc::ClientContext ctx;
    set_deadline(ctx);
    grpc::Status status = stub.ReportAllocationFailure(&ctx, req, &ack);
    if (!status.ok()) {
        std::cerr << "ERROR: ReportAllocationFailure RPC failed: " << status.error_message() << "\n";
        return 1;
    }

    if (ack.status() == rdma_resource::STATUS_OK) {
        std::cout << "ALLOCATION FAILURE REPORTED\nalloc_id=" << alloc_id << "\n";
        return 0;
    }
    std::cout << "REPORT FAILED\n";
    if (!ack.message().empty()) std::cout << "reason=" << ack.message() << "\n";
    return 1;
}

int do_status(rdma_resource::HostControlService::Stub& stub) {
    rdma_resource::ResourceStatusRequest req;
    rdma_resource::ResourceStatusReply reply;
    grpc::ClientContext ctx;
    set_deadline(ctx);
    grpc::Status status = stub.GetResourceStatus(&ctx, req, &reply);
    if (!status.ok()) {
        std::cerr << "ERROR: GetResourceStatus RPC failed: " << status.error_message() << "\n";
        return 1;
    }

    std::cout << "NODE STATUS\n";
    std::cout << "node_id  ip                grpc_port  rdma_port  alive  total_mem     free_mem      gpu  npu  fpga\n";
    for (const auto& n : reply.nodes()) {
        std::cout << n.node_id() << "        " << n.node_ip() << "  " << n.node_grpc_port() << "        "
                  << n.node_rdma_port() << "       " << (n.alive() ? "yes" : "NO ") << "    "
                  << n.total_memory() << "   " << n.free_memory() << "   "
                  << n.gpu_count() << "    " << n.npu_count() << "    " << n.fpga_count() << "\n";
        // metadata sub-line (docs/architecture/node-metadata.md §3.5); all
        // fields may be empty for a pre-metadata node_agent.
        const auto& m = n.metadata();
        std::cout << "    uuid=" << n.node_uuid() << " host=" << m.hostname()
                  << " machine_id=" << m.machine_id() << " mac=" << m.primary_mac()
                  << " rack=" << m.rack() << " zone=" << m.zone()
                  << " os=\"" << m.os_release() << "\" kernel=" << m.kernel_version()
                  << " rdma_guid=" << m.rdma_device_guid() << " caps=[";
        for (int i = 0; i < m.capabilities_size(); ++i) {
            std::cout << (i ? "," : "") << m.capabilities(i);
        }
        std::cout << "]\n";

        // topology sub-line (WBS 14.1, docs/REMOTE_ACCELERATOR_ARCHITECTURE.md);
        // empty for a pre-topology node_agent or one started without --auto-detect.
        const auto& t = n.topology();
        if (t.numa_nodes_size() > 0 || t.accelerators_size() > 0 || t.rdma_nics_size() > 0) {
            std::cout << "    topology: numa=[";
            for (int i = 0; i < t.numa_nodes_size(); ++i) {
                const auto& nn = t.numa_nodes(i);
                std::cout << (i ? "," : "") << "node" << nn.node_id() << ":cpu=" << nn.cpu_list();
            }
            std::cout << "] gpu=[";
            for (int i = 0; i < t.accelerators_size(); ++i) {
                const auto& a = t.accelerators(i);
                std::cout << (i ? "," : "") << a.pci_address() << "(numa=" << a.numa_node() << ")";
            }
            std::cout << "] rdma_nic=[";
            for (int i = 0; i < t.rdma_nics_size(); ++i) {
                const auto& r = t.rdma_nics(i);
                std::cout << (i ? "," : "") << r.device_name() << "@" << r.pci_address()
                          << "(numa=" << r.numa_node() << ")";
            }
            std::cout << "]\n";
        }

        // RDMA live counters sub-line (WBS 8.1/8.2/8.4/8.5, docs/architecture/
        // rdma-counter-collector.md); snapshot from the most recent Heartbeat --
        // all-zero for a pre-8.x node_agent or one that hasn't heartbeat yet.
        const auto& rc = n.rdma_counters();
        std::cout << "    rdma_counters: active_qp=" << rc.active_qp()
                  << " active_cq=" << rc.active_cq() << " active_mr=" << rc.active_mr()
                  << " rx_bytes=" << rc.rx_bytes() << " tx_bytes=" << rc.tx_bytes()
                  << " rx_errors=" << rc.rx_errors() << " tx_discards=" << rc.tx_discards()
                  << " retry_count=" << rc.retry_count() << "\n";

        // WBS 16.2 (docs/architecture/accelerator-telemetry-integration.md):
        // same snapshot-from-last-Heartbeat caveat as rdma_counters above --
        // the literal point of this sub-line is "GPU/RDMA/Framework metrics
        // queryable together" (WBS 16.2's own 완료/검수조건).
        const auto& at = n.accel_telemetry();
        double avg_latency_ms = at.execute_count() > 0
            ? (static_cast<double>(at.execute_total_micros()) / at.execute_count()) / 1000.0 : 0.0;
        std::cout << "    accel_telemetry: execute_count=" << at.execute_count()
                  << " avg_execute_latency_ms=" << avg_latency_ms << " gpu=[";
        for (int i = 0; i < at.gpu_size(); ++i) {
            const auto& g = at.gpu(i);
            std::cout << (i ? "," : "") << "dev" << g.device_id() << "(available=" << g.available()
                      << ",vram_used=" << g.vram_used_bytes() << ",vram_total=" << g.vram_total_bytes()
                      << ",util%=" << g.utilization_percent() << ")";
        }
        std::cout << "]\n";
    }
    return 0;
}

// WBS MON-06 diagnostic: dump recent Scheduler decisions (candidate scores/
// reject reasons + selection) for manual comparison against the host_agent
// log lines LOG_INFO("Scheduler", ...) already prints at decision time.
int do_scheduler_decisions(rdma_resource::HostControlService::Stub& stub, int limit) {
    rdma_resource::GetSchedulerDecisionsRequest req;
    req.set_limit(limit);
    rdma_resource::GetSchedulerDecisionsReply reply;
    grpc::ClientContext ctx;
    set_deadline(ctx);
    grpc::Status status = stub.GetSchedulerDecisions(&ctx, req, &reply);
    if (!status.ok()) {
        std::cerr << "ERROR: GetSchedulerDecisions RPC failed: " << status.error_message() << "\n";
        return 1;
    }

    std::cout << "SCHEDULER DECISIONS (most recent first, " << reply.decisions_size() << " shown)\n";
    for (const auto& d : reply.decisions()) {
        std::cout << "decision_id=" << d.decision_id() << " ts_ms=" << d.timestamp_ms()
                   << " type=" << d.requested_type() << " amount=" << d.requested_amount()
                   << " selected_node_id=" << d.selected_node_id() << "\n";
        for (const auto& c : d.candidates()) {
            if (c.rejected()) {
                std::cout << "    node_id=" << c.node_id() << " REJECT " << c.reject_reason() << "\n";
            } else {
                std::cout << "    node_id=" << c.node_id() << " capacity_score=" << c.capacity_score()
                           << " topology_score=" << c.topology_score() << " score=" << c.score()
                           << (c.node_id() == d.selected_node_id() ? " <- SELECTED" : "") << "\n";
            }
        }
    }
    return 0;
}

bool query_alloc_info(rdma_resource::HostControlService::Stub& stub, int alloc_id, rdma_resource::AllocationQueryReply& out) {
    rdma_resource::AllocationQueryRequest req;
    req.set_alloc_id(alloc_id);
    grpc::ClientContext ctx;
    set_deadline(ctx);
    grpc::Status status = stub.QueryAllocation(&ctx, req, &out);
    if (!status.ok()) {
        std::cerr << "ERROR: QueryAllocation RPC failed: " << status.error_message() << "\n";
        return false;
    }
    return out.status() == rdma_resource::STATUS_OK;
}

int do_rdma_test(rdma_resource::HostControlService::Stub& stub, int alloc_id, bool is_write) {
    rdma_resource::AllocationQueryReply info;
    if (!query_alloc_info(stub, alloc_id, info)) {
        std::cerr << "ERROR: alloc_id=" << alloc_id << " not found\n";
        return 1;
    }

    std::string node_ip = info.node_ip();
    int node_port = info.node_rdma_port();
    uint64_t remote_addr = info.remote_addr();
    uint32_t rkey = info.rkey();
    size_t size = static_cast<size_t>(info.size());
    if (size == 0) size = 4096;

    std::vector<uint8_t> buf(size);
    if (is_write) {
        for (size_t i = 0; i < size; ++i) buf[i] = static_cast<uint8_t>((i + alloc_id) & 0xFF);
    }

    RdmaEndpoint ep;
    ep.rdma_init();
    if (!ep.rdma_connect(node_ip, node_port)) {
        std::cerr << "ERROR: failed to connect to node RDMA endpoint " << node_ip << ":" << node_port << "\n";
        return 1;
    }

    bool ok = is_write ? ep.rdma_write(buf.data(), remote_addr, rkey, size)
                        : ep.rdma_read(buf.data(), remote_addr, rkey, size);
    ep.rdma_cleanup();

    if (!ok) {
        std::cout << (is_write ? "RDMA WRITE TEST FAILED\n" : "RDMA READ TEST FAILED\n");
        return 1;
    }

    std::cout << (is_write ? "RDMA WRITE TEST SUCCESS\n" : "RDMA READ TEST SUCCESS\n");
    std::cout << "alloc_id=" << alloc_id << "\n";
    std::cout << "node=" << node_ip << ":" << node_port << "\n";
    std::cout << "remote_addr=0x" << std::hex << remote_addr << std::dec << "\n";
    std::cout << "rkey=0x" << std::hex << rkey << std::dec << "\n";
    std::cout << "size=" << size << "\n";
    if (!is_write) {
        std::cout << "first_bytes=";
        for (size_t i = 0; i < std::min<size_t>(16, size); ++i) printf("%02x", buf[i]);
        std::cout << "\n";
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string host;
    int port = 5000;
    std::string alloc_type;
    uint64_t size = 0;
    int32_t count = 0;
    int free_id = -1;
    std::string free_ownership_key;
    std::string idempotency_key;
    int write_test_id = -1;
    int read_test_id = -1;
    int report_failure_id = -1;
    std::string report_node_uuid;
    std::string report_reason = "manual fault-injection (resource_client --report-alloc-failure)";
    bool want_status = false;
    int scheduler_decisions_limit = -1; // -1 = flag not given
    TlsConfig tls;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--host") host = next();
        else if (a == "--port") port = std::atoi(next().c_str());
        else if (a == "--tls-ca") tls.ca_path = next();
        else if (a == "--tls-cert") tls.cert_path = next();
        else if (a == "--tls-key") tls.key_path = next();
        else if (a == "--alloc") alloc_type = next();
        else if (a == "--size") size = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--count") count = std::atoi(next().c_str());
        else if (a == "--status") want_status = true;
        else if (a == "--scheduler-decisions") scheduler_decisions_limit = std::atoi(next().c_str());
        else if (a == "--free") free_id = std::atoi(next().c_str());
        else if (a == "--ownership-key") free_ownership_key = next();
        else if (a == "--idempotency-key") idempotency_key = next();
        else if (a == "--rdma-write-test") write_test_id = std::atoi(next().c_str());
        else if (a == "--rdma-read-test") read_test_id = std::atoi(next().c_str());
        else if (a == "--report-alloc-failure") report_failure_id = std::atoi(next().c_str());
        else if (a == "--node-uuid") report_node_uuid = next();
        else if (a == "--reason") report_reason = next();
        else if (a == "--help") { print_usage(); return 0; }
    }

    if (host.empty()) { print_usage(); return 1; }
    if (tls.partial()) {
        std::cerr << "ERROR: --tls-ca/--tls-cert/--tls-key must be given together (or none)\n";
        return 1;
    }

    auto stub = make_stub(host, port, tls);

    if (!alloc_type.empty()) {
        GrpcResourceType type = to_grpc_type(alloc_type);
        if (type == rdma_resource::RESOURCE_NONE) {
            std::cerr << "ERROR: unknown resource type '" << alloc_type << "'\n";
            return 1;
        }
        if (type == rdma_resource::RESOURCE_MEMORY) {
            if (size == 0) size = 1048576;
        } else if (count == 0) {
            count = 1;
        }
        return do_alloc(*stub, type, size, count, idempotency_key);
    }
    if (want_status) return do_status(*stub);
    if (scheduler_decisions_limit >= 0) return do_scheduler_decisions(*stub, scheduler_decisions_limit);
    if (free_id >= 0) return do_free(*stub, free_id, free_ownership_key);
    if (write_test_id >= 0) return do_rdma_test(*stub, write_test_id, true);
    if (read_test_id >= 0) return do_rdma_test(*stub, read_test_id, false);
    if (report_failure_id >= 0) {
        if (report_node_uuid.empty()) {
            std::cerr << "ERROR: --report-alloc-failure requires --node-uuid\n";
            return 1;
        }
        return do_report_alloc_failure(*stub, report_failure_id, report_node_uuid, report_reason);
    }

    print_usage();
    return 1;
}
