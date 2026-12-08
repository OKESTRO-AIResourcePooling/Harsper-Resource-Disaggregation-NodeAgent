#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// Best-effort real hardware discovery (WBS 3.5 / 14.1,
// docs/architecture-gap-analysis.md §3 "Hardware Discovery (자동 탐지) | MISSING").
//
// Every function here reports what it can actually observe on this host and
// nothing more -- there is no vendor-agnostic standard interface for NPU/FPGA
// presence, so this module does not pretend to detect them (see
// .claude/skills/resource-discovery: "탐지 실패 시 0을... 그대로 보고하지 말 것").
// Callers combine these with explicit CLI overrides (--mem-size/--gpu/etc.);
// an explicit override always wins over auto-detection.
namespace hw_discovery {

// Number of online logical CPUs. Informational only (NodeRegisterRequest has
// no cpu_count field yet) -- logged so real hardware is visible in evidence,
// per WBS 3.5's "실 장비 정보와 agent inventory가 일치" completion criterion.
int discover_cpu_count();

// Total physical memory in bytes, from /proc/meminfo's MemTotal line.
// Returns nullopt if unreadable/unparsable (non-Linux, restricted container)
// -- callers must keep their own default in that case, never treat nullopt
// as "0 bytes of memory".
std::optional<uint64_t> discover_total_memory_bytes();

// Best-effort NVIDIA GPU count via /proc/driver/nvidia/gpus/ (populated only
// when the proprietary NVIDIA driver is loaded). 0 covers both "driver not
// loaded" and "loaded but no GPUs" -- both are a legitimate, non-error
// "no GPU found" on this host, not a failure sentinel.
int discover_nvidia_gpu_count();

// Whether at least one RDMA-capable device is exposed to the kernel
// (/sys/class/infiniband non-empty). Informational only: Mock RDMA Mode
// intentionally does not require this to be true.
bool has_rdma_device();

// --- WBS 14.1: GPU/RNIC/NUMA Topology Inventory ---------------------------
// Added for the Remote Accelerator track (docs/REMOTE_ACCELERATOR_ARCHITECTURE.md
// §NUMA/PCIe Topology). Same honesty rule as above: an empty vector means
// "none found/not readable", never a fabricated placeholder entry. All of
// this is read-only /sys inspection -- no device is opened or modified.

// One NUMA node as reported by the kernel: id, its raw cpulist string
// (e.g. "0-7,16-23", exactly as sysfs prints it -- callers that need a
// parsed set of CPU ids parse this themselves) and total memory if the
// per-node meminfo file is readable.
struct NumaNodeTopology {
    int node_id = -1;
    std::string cpu_list;
    std::optional<uint64_t> memory_bytes;
};
std::vector<NumaNodeTopology> discover_numa_topology();

// One PCI device in display-controller class (0x03xxxx) from a known
// discrete-GPU vendor. Class 0x03xxxx alone is not enough: it also matches
// a server's BMC/iLO/iDRAC remote-management video chip (confirmed on
// harsper-host: a Matrox MGA G200EH at 0000:01:00.1, vendor 0x102b) which is
// never a compute accelerator, so known BMC-video vendor ids are excluded.
// On a host with no real GPU this is correctly empty (see ERR-008/ISSUE-005
// history: never report a GPU that isn't there).
struct PciAcceleratorInfo {
    std::string pci_address;  // e.g. "0000:08:00.0"
    std::string vendor_id;    // e.g. "0x10de" (NVIDIA), "0x1002" (AMD)
    std::string device_id;
    std::string pci_class;    // e.g. "0x030200"
    int numa_node = -1;       // -1 = unknown (sysfs absent or reports -1)
};
std::vector<PciAcceleratorInfo> discover_pci_accelerators();

// One RDMA NIC's PCI identity and NUMA affinity, resolved from
// /sys/class/infiniband/<dev>/device (works even while the link is DOWN --
// this is PCI enumeration, not link state; see ERR-008).
struct RdmaNicTopology {
    std::string device_name;  // e.g. "rocep8s0f0"
    std::string pci_address;
    int numa_node = -1;
};
std::vector<RdmaNicTopology> discover_rdma_nic_topology();

// --- WBS 8.3: CPU/Memory/NUMA Collector (live, not just registration-time) --
// Distinct from the topology functions above (1-shot, read at registration):
// these are meant to be called repeatedly while the process runs. RDMA/GPU
// independent -- see docs/architecture/cpu-memory-numa-collector.md.

// Live total-system CPU utilization (0.0..100.0), from /proc/stat deltas.
// Stateful: the first call has no prior sample to diff against and returns
// nullopt -- never fabricates a 0% baseline. Call again (any time after,
// not necessarily exactly 1s) to get a real value. One instance per process
// is enough; not thread-safe by design (node_agent samples from one place).
class CpuUtilizationSampler {
public:
    std::optional<double> sample();

private:
    bool has_prev_ = false;
    uint64_t prev_idle_ = 0;
    uint64_t prev_total_ = 0;
};

// One NUMA node's current free memory, as reported right now by
// /sys/devices/system/node/node<N>/meminfo's "MemFree:" line -- unlike
// NumaNodeTopology.memory_bytes (total, read once at registration), this is
// meant to be re-read on every call.
struct NumaNodeLiveMemory {
    int node_id = -1;
    uint64_t free_bytes = 0;
};
std::vector<NumaNodeLiveMemory> discover_numa_live_memory();

// --- WBS 8.2: RDMA Counter Collector (live port counters) -----------------
// Distinct from RdmaNicTopology above (1-shot, device/pci/numa identity):
// this is the "right now" traffic/error view of each RDMA NIC port, meant to
// be re-read on every call -- see docs/architecture/rdma-counter-collector.md.
// QP/CQ/MR counts are NOT here: those are process-local object counts, not
// NIC-port hardware counters, and live in middleware instead
// (RdmaCounters::active_qp_count()/active_cq_count(),
// RdmaMemoryManager::active_mr_count()).
struct RdmaNicLiveCounters {
    std::string device_name;
    uint64_t rx_bytes = 0;     // counters/port_rcv_data, raw sysfs value * 4 -- empirically
                                // calibrated on this mlx5/RoCEv2 hardware via a controlled
                                // single RDMA WRITE (see design doc §설계결정 4), not assumed
                                // from the IB spec's "4-byte units" claim alone.
    uint64_t tx_bytes = 0;     // counters/port_xmit_data, same *4 scaling.
    uint64_t rx_errors = 0;    // counters/port_rcv_errors.
    uint64_t tx_discards = 0;  // counters/port_xmit_discards.
    uint64_t retry_count = 0;  // hw_counters/{local_ack_timeout_err,packet_seq_err,
                                // out_of_sequence,rnr_nak_retry_err} summed.
};
std::vector<RdmaNicLiveCounters> discover_rdma_nic_live_counters();

} // namespace hw_discovery
