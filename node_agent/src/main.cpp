#include "node_agent.h"
#include "accelerator_topology.h"
#include "hardware_discovery.h"
#include "node_metadata.h"
#include "tls_config.h"
#include "log.h"
#include "config.h"
#include <atomic>
#include <csignal>
#include <cstring>
#include <cstdlib>
#include <chrono>
#include <iostream>
#include <thread>
#include <vector>

namespace {
// The signal handler must stay async-signal-safe: no logging, no gRPC
// shutdown, no std::exit() (its atexit handlers aren't signal-safe either).
// It only stores to this flag; the main thread polls it and does the actual
// stop()/logging itself (see ERR-017 -- calling stop() directly from the
// handler could interrupt another thread mid-mutex-lock, observed as an
// abseil "illegal recursion into Mutex" abort on shutdown).
std::atomic<bool> g_shutdown_requested{false};

void signal_handler(int) {
    g_shutdown_requested.store(true, std::memory_order_relaxed);
}

void print_usage() {
    std::cout <<
        "Usage: node_agent --node-id <id> --host-ip <ip> [--host-grpc-port <port>] "
        "--node-grpc-port <port> --rdma-port <rdma_port> [--node-ip <ip>] "
        "[--node-uuid <uuid>] "
        "[--mem-size <bytes>] [--gpu <n>] [--npu <n>] [--fpga <n>] [--auto-detect]\n"
        "[--rack <s>] [--zone <s>] [--capability <s> ...]\n"
        "[--tls-ca <ca.crt> --tls-cert <node.crt> --tls-key <node.key>]\n"
        "[--accelerator-backend mock|real] [--trt-python-path <python3>]\n"
        "  --accelerator-backend\n"
        "                 WBS 14.4 AcceleratorControlService backend. 'mock' (default) needs\n"
        "                 no GPU/CUDA toolkit. 'real' dlopen()s libcudart.so/libcublas.so at\n"
        "                 startup -- if either is missing this just logs an error and leaves\n"
        "                 every SessionCreate failing, it never aborts node_agent (docs/\n"
        "                 architecture/remote-gpu-memory-and-data-path.md §3.2).\n"
        "  --trt-python-path\n"
        "                 WBS 15.4 TensorRT Engine Cache (--accelerator-backend=real only):\n"
        "                 path to a python3 interpreter with `tensorrt`+`torch` installed\n"
        "                 (e.g. ~/ml_venv/bin/python3). TensorRT's pip wheels ship no C++\n"
        "                 headers, so engine register/execute shells out to this interpreter\n"
        "                 (node_agent/scripts/trt_run_once.py) instead of dlopen+vtable calls\n"
        "                 (docs/architecture/framework-adapters-and-engine-cache.md §3.3).\n"
        "                 Omitted/empty = AssetRegister always fails on this node.\n"
        "  --trt-script-path\n"
        "                 Path to node_agent/scripts/trt_run_once.py. Required together with\n"
        "                 --trt-python-path.\n"
        "  --pytorch-python-path\n"
        "                 WBS E2E-07 PyTorch Remote Model Execution (--accelerator-backend=real\n"
        "                 only): path to a python3 interpreter with `torch` installed (e.g.\n"
        "                 ~/ml_venv/bin/python3). Same shelling-out shape as --trt-python-path,\n"
        "                 independent flag so either framework can be disabled without the\n"
        "                 other. Omitted/empty = AssetRegister always fails for a \"pytorch\"\n"
        "                 framework asset on this node.\n"
        "  --pytorch-script-path\n"
        "                 Path to node_agent/scripts/pytorch_run_once.py. Required together\n"
        "                 with --pytorch-python-path.\n"
        "  --node-uuid    override the auto-derived stable identity (docs/architecture/\n"
        "                 node-identity-uuid.md) -- mainly for tests / multiple node_agent\n"
        "                 instances on one host. Default: derived from /etc/machine-id.\n"
        "  --auto-detect  discover real memory/GPU from this host instead of the CLI\n"
        "                 defaults (.claude/skills/resource-discovery). Any of --mem-size/\n"
        "                 --gpu explicitly given still wins over discovery for that value.\n"
        "                 NPU/FPGA have no standard discovery interface and are always\n"
        "                 CLI/default-driven regardless of this flag. Also collects\n"
        "                 GPU/RNIC/NUMA topology inventory (WBS 14.1) sent at register.\n"
        "  --rack/--zone  operator-supplied placement metadata (docs/architecture/\n"
        "                 node-metadata.md). Optional; empty if not given.\n"
        "  --capability   extra capability label, repeatable. node_agent always reports\n"
        "                 mock-rdma or real-rdma on top of these.\n"
        "  --enable-safe-reclaim\n"
        "                 PAT-01 (docs/patent/PAT01_STATE_MACHINE.md) two-phase safe Session/\n"
        "                 Tensor/MR reclaim (REVOKING/DRAINING/INVALIDATING/QUARANTINED).\n"
        "                 Default OFF -- omitting this flag leaves AcceleratorSessionManager's\n"
        "                 behavior byte-for-byte identical to before PAT-01. Has not yet\n"
        "                 completed Red/Blue 5-Round verification -- do not enable in\n"
        "                 production without reading that document first.\n"
        "  --print-live-telemetry\n"
        "                 WBS 8.3/8.2 diagnostic: sample CPU utilization (2 reads, 1s apart),\n"
        "                 per-NUMA-node free memory, and per-RDMA-NIC port counters, print\n"
        "                 them, then exit -- does not start the agent (so QP/CQ/MR counts,\n"
        "                 which are process-local to a running agent, are not printed here).\n"
        "                 For comparing against mpstat/numastat/sysfs directly.\n"
        "  --cmd-rtt-port WBS CERT-01 (공인인증 성능평가): starts a second, independent RDMA\n"
        "                 listener on this port running an active two-sided echo responder\n"
        "                 (RdmaEndpoint::enable_echo_responder()) for the cmd-rtt round-trip\n"
        "                 latency test (see app/cmd_rtt_client.cpp, cmd-rtt-test.sh). Omitted/0\n"
        "                 (default) = disabled; the production Tensor/Memory RDMA port is\n"
        "                 never affected either way.\n"
        "  --cmd-rtt-msg-size\n"
        "                 Echo payload size in bytes for --cmd-rtt-port (default 64).\n"
        "  --cmd-rtt-window\n"
        "                 WBS CERT-02 (논문 Async-with-Outstanding-Request 검증): number of\n"
        "                 RECV WRs the echo responder keeps pre-posted, i.e. how many pipelined\n"
        "                 requests a client (cmd_rtt_client --pipeline-window) may have\n"
        "                 outstanding at once without hitting a fatal RNR (default 1 == the\n"
        "                 original CERT-01 one-at-a-time behavior).\n";
}
} // namespace

int main(int argc, char** argv) {
    int node_id = 1;
    std::string host_ip;
    int host_grpc_port = config::DEFAULT_HOST_GRPC_PORT;
    int node_grpc_port = config::DEFAULT_NODE_GRPC_PORT;
    int rdma_port = config::DEFAULT_NODE_RDMA_PORT;
    std::string node_ip;
    std::string node_uuid;
    uint64_t mem_size = config::DEFAULT_NODE_MEMORY_POOL_BYTES;
    int gpu = config::DEFAULT_GPU_COUNT;
    int npu = config::DEFAULT_NPU_COUNT;
    int fpga = config::DEFAULT_FPGA_COUNT;
    bool auto_detect = false;
    bool print_live_telemetry = false;
    bool mem_size_explicit = false;
    bool gpu_explicit = false;
    std::string rack, zone;
    std::vector<std::string> capabilities;
    TlsConfig tls;
    std::string accelerator_backend = "mock";
    std::string trt_python_path;
    std::string trt_script_path;
    std::string pytorch_python_path;
    std::string pytorch_script_path;
    bool enable_safe_reclaim = config::ENABLE_SAFE_RECLAIM_DEFAULT;
    int cmd_rtt_port = 0;
    size_t cmd_rtt_msg_size = 64;
    int cmd_rtt_window = 1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--node-id") node_id = std::atoi(next().c_str());
        else if (a == "--host-ip") host_ip = next();
        else if (a == "--host-grpc-port") host_grpc_port = std::atoi(next().c_str());
        else if (a == "--node-grpc-port") node_grpc_port = std::atoi(next().c_str());
        else if (a == "--rdma-port") rdma_port = std::atoi(next().c_str());
        else if (a == "--node-ip") node_ip = next();
        else if (a == "--node-uuid") node_uuid = next();
        else if (a == "--mem-size") { mem_size = std::strtoull(next().c_str(), nullptr, 10); mem_size_explicit = true; }
        else if (a == "--gpu") { gpu = std::atoi(next().c_str()); gpu_explicit = true; }
        else if (a == "--npu") npu = std::atoi(next().c_str());
        else if (a == "--fpga") fpga = std::atoi(next().c_str());
        else if (a == "--auto-detect") auto_detect = true;
        else if (a == "--print-live-telemetry") print_live_telemetry = true;
        else if (a == "--rack") rack = next();
        else if (a == "--zone") zone = next();
        else if (a == "--capability") capabilities.push_back(next());
        else if (a == "--tls-ca") tls.ca_path = next();
        else if (a == "--tls-cert") tls.cert_path = next();
        else if (a == "--tls-key") tls.key_path = next();
        else if (a == "--accelerator-backend") accelerator_backend = next();
        else if (a == "--trt-python-path") trt_python_path = next();
        else if (a == "--trt-script-path") trt_script_path = next();
        else if (a == "--pytorch-python-path") pytorch_python_path = next();
        else if (a == "--pytorch-script-path") pytorch_script_path = next();
        else if (a == "--enable-safe-reclaim") enable_safe_reclaim = true;
        else if (a == "--cmd-rtt-port") cmd_rtt_port = std::atoi(next().c_str());
        else if (a == "--cmd-rtt-msg-size") cmd_rtt_msg_size = static_cast<size_t>(std::strtoull(next().c_str(), nullptr, 10));
        else if (a == "--cmd-rtt-window") cmd_rtt_window = std::atoi(next().c_str());
        else if (a == "--help") { print_usage(); return 0; }
    }

    if (accelerator_backend != "mock" && accelerator_backend != "real") {
        LOG_ERROR("main", "--accelerator-backend must be 'mock' or 'real', got '" << accelerator_backend << "'");
        return 1;
    }

    // WBS 8.3 diagnostic: no host/agent machinery needed, just hw_discovery
    // reads -- allowed to run without --host-ip (unlike normal operation).
    if (print_live_telemetry) {
        hw_discovery::CpuUtilizationSampler cpu_sampler;
        cpu_sampler.sample(); // first call has no baseline, discarded by design
        std::this_thread::sleep_for(std::chrono::seconds(1));
        auto cpu_pct = cpu_sampler.sample();
        if (cpu_pct) {
            std::cout << "[live-telemetry] cpu_utilization_percent=" << *cpu_pct << "\n";
        } else {
            std::cout << "[live-telemetry] cpu_utilization_percent=unavailable (non-Linux or /proc/stat unreadable)\n";
        }

        auto numa_live = hw_discovery::discover_numa_live_memory();
        if (numa_live.empty()) {
            std::cout << "[live-telemetry] numa_live_memory=unavailable (/sys/devices/system/node unreadable)\n";
        }
        for (const auto& n : numa_live) {
            std::cout << "[live-telemetry] numa_node=" << n.node_id
                       << " free_bytes=" << n.free_bytes << "\n";
        }

        auto rdma_live = hw_discovery::discover_rdma_nic_live_counters();
        if (rdma_live.empty()) {
            std::cout << "[live-telemetry] rdma_nic_counters=unavailable (/sys/class/infiniband unreadable)\n";
        }
        for (const auto& c : rdma_live) {
            std::cout << "[live-telemetry] rdma_device=" << c.device_name
                       << " rx_bytes=" << c.rx_bytes << " tx_bytes=" << c.tx_bytes
                       << " rx_errors=" << c.rx_errors << " tx_discards=" << c.tx_discards
                       << " retry_count=" << c.retry_count << "\n";
        }
        return 0;
    }

    if (host_ip.empty()) {
        print_usage();
        return 1;
    }

    if (tls.partial()) {
        LOG_ERROR("main", "--tls-ca/--tls-cert/--tls-key must be given together (or none)");
        return 1;
    }
    if (!tls.enabled()) {
        LOG_WARN("main", "gRPC running in INSECURE mode -- no --tls-* given "
                 "(docs/architecture/grpc-security-and-resilience.md)");
    }

    // WBS 3.5 hardware discovery: opt-in via --auto-detect so no existing
    // script/test changes behavior by default (.claude/skills/resource-discovery
    // "즉시 전면 자동화하지 않고 점진적 전환"). An explicit --mem-size/--gpu
    // always wins over what's discovered here.
    if (auto_detect) {
        LOG_INFO("main", "[hw-discovery] cpu_count=" << hw_discovery::discover_cpu_count()
                 << " rdma_device_present=" << (hw_discovery::has_rdma_device() ? "yes" : "no")
                 << " (informational; no proto field carries these yet)");

        if (!mem_size_explicit) {
            if (auto detected = hw_discovery::discover_total_memory_bytes()) {
                LOG_INFO("main", "[hw-discovery] using real total memory " << *detected
                         << " bytes (was default " << mem_size << ")");
                mem_size = *detected;
            } else {
                LOG_WARN("main", "[hw-discovery] /proc/meminfo unreadable, keeping mem_size=" << mem_size);
            }
        }

        if (!gpu_explicit) {
            int detected_gpu = hw_discovery::discover_nvidia_gpu_count();
            LOG_INFO("main", "[hw-discovery] using real NVIDIA GPU count " << detected_gpu
                     << " (was default " << gpu << ")");
            gpu = detected_gpu;
        }

        LOG_INFO("main", "[hw-discovery] npu/fpga have no standard discovery interface -- "
                 "using " << (npu) << "/" << (fpga) << " from CLI/default, unaffected by --auto-detect");
    }

    // WBS 14.1 GPU/RNIC/NUMA Topology Inventory -- same --auto-detect opt-in as
    // above (read-only /sys inspection, never required for normal operation).
    rdma_resource::AcceleratorTopology topology;
    if (auto_detect) {
        topology = collect_accelerator_topology();
    }

    LOG_INFO("main", "starting node_agent node_id=" << node_id << " host=" << host_ip << ":" << host_grpc_port
             << " node_grpc_port=" << node_grpc_port << " rdma_port=" << rdma_port << " mem_size=" << mem_size
             << " gpu=" << gpu << " npu=" << npu << " fpga=" << fpga << " ("
             <<
#ifdef ENABLE_MOCK_RDMA
             "Mock RDMA Mode"
#else
             "Real RDMA Mode"
#endif
             << ")");

    rdma_resource::NodeMetadata metadata = collect_node_metadata(host_ip, rack, zone, capabilities);

    NodeAgent agent(node_id, host_ip, host_grpc_port, node_grpc_port, rdma_port, mem_size, gpu, npu, fpga,
                    node_ip, node_uuid, metadata, topology, tls, accelerator_backend, trt_python_path,
                    trt_script_path, pytorch_python_path, pytorch_script_path, enable_safe_reclaim,
                    cmd_rtt_port, cmd_rtt_msg_size, cmd_rtt_window);
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    if (!agent.start()) {
        LOG_ERROR("main", "failed to start node_agent");
        return 1;
    }
    while (!g_shutdown_requested.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    LOG_INFO("main", "signal received, shutting down node_agent...");
    agent.stop();
    return 0;
}
