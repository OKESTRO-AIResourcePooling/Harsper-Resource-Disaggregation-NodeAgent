#include "hardware_discovery.h"
#include <algorithm>
#include <cctype>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <sstream>
#include <unistd.h>

namespace {

// Counts directory entries excluding "." and "..". Returns -1 if the
// directory does not exist/is not readable, so callers can tell "absent"
// apart from "present but empty".
int count_dir_entries(const char* path) {
    DIR* d = ::opendir(path);
    if (!d) return -1;
    int count = 0;
    struct dirent* entry;
    while ((entry = ::readdir(d)) != nullptr) {
        if (std::strcmp(entry->d_name, ".") == 0 || std::strcmp(entry->d_name, "..") == 0) continue;
        ++count;
    }
    ::closedir(d);
    return count;
}

// Reads a single-line sysfs/procfs file and trims the trailing newline.
// Returns "" if the file is absent/unreadable -- matches the rest of this
// module's "absent means empty, not an error" convention.
std::string read_file_trim(const std::string& path) {
    std::ifstream f(path);
    if (!f) return "";
    std::string s;
    std::getline(f, s);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}

// Reads "<dir>/numa_node". -1 (unknown) if absent, unreadable, or the
// kernel itself reports -1 (device not NUMA-affine, e.g. some virtual buses).
int read_numa_node_file(const std::string& dir) {
    std::string s = read_file_trim(dir + "/numa_node");
    if (s.empty()) return -1;
    try {
        return std::stoi(s);
    } catch (...) {
        return -1;
    }
}

// ERR-013 (known-issues ISSUE-011): Intel's integrated graphics is always
// enumerated at PCI bus 0, device 2, function 0 on modern platforms (a slot
// reserved by the chipset for it) -- confirmed on harsper-server (first
// machine in this project with both a real discrete GPU and onboard
// graphics): UHD Graphics 630 at 0000:00:02.0 alongside 4 real NVIDIA
// RTX 3070s elsewhere on the bus. Checking vendor alone (like the BMC-video
// exclusion above) would risk excluding Intel's own discrete GPUs (Arc
// series) if one ever shows up here -- those are never placed in this
// chipset-reserved slot, so gating on vendor+address together stays
// precise without that risk.
bool is_intel_integrated_graphics(const std::string& vendor, const std::string& pci_address) {
    if (vendor != "0x8086") return false;
    const std::string suffix = "00:02.0";
    return pci_address.size() >= suffix.size() &&
           pci_address.compare(pci_address.size() - suffix.size(), suffix.size(), suffix) == 0;
}

} // namespace

namespace hw_discovery {

int discover_cpu_count() {
    long n = ::sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 0) ? static_cast<int>(n) : 1;
}

std::optional<uint64_t> discover_total_memory_bytes() {
    std::ifstream f("/proc/meminfo");
    if (!f) return std::nullopt;
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemTotal:", 0) != 0) continue;
        std::istringstream iss(line.substr(9));
        uint64_t kb;
        if (!(iss >> kb)) return std::nullopt;
        return kb * 1024ULL;
    }
    return std::nullopt;
}

int discover_nvidia_gpu_count() {
    int n = count_dir_entries("/proc/driver/nvidia/gpus");
    return n < 0 ? 0 : n; // driver not loaded (-1) is "no GPU", not an error
}

bool has_rdma_device() {
    return count_dir_entries("/sys/class/infiniband") > 0;
}

std::vector<NumaNodeTopology> discover_numa_topology() {
    std::vector<NumaNodeTopology> out;
    DIR* d = ::opendir("/sys/devices/system/node");
    if (!d) return out;
    struct dirent* entry;
    while ((entry = ::readdir(d)) != nullptr) {
        std::string name(entry->d_name);
        if (name.size() < 5 || name.compare(0, 4, "node") != 0) continue;
        bool all_digits = std::all_of(name.begin() + 4, name.end(),
                                       [](unsigned char c) { return std::isdigit(c); });
        if (!all_digits) continue;

        NumaNodeTopology n;
        n.node_id = std::stoi(name.substr(4));
        const std::string base = "/sys/devices/system/node/" + name;
        n.cpu_list = read_file_trim(base + "/cpulist");

        std::ifstream mf(base + "/meminfo");
        std::string line;
        while (mf && std::getline(mf, line)) {
            auto pos = line.find("MemTotal:");
            if (pos == std::string::npos) continue;
            std::istringstream iss(line.substr(pos + 9));
            uint64_t kb;
            if (iss >> kb) n.memory_bytes = kb * 1024ULL;
            break;
        }
        out.push_back(std::move(n));
    }
    ::closedir(d);
    std::sort(out.begin(), out.end(),
              [](const NumaNodeTopology& a, const NumaNodeTopology& b) { return a.node_id < b.node_id; });
    return out;
}

std::vector<PciAcceleratorInfo> discover_pci_accelerators() {
    std::vector<PciAcceleratorInfo> out;
    DIR* d = ::opendir("/sys/bus/pci/devices");
    if (!d) return out;
    struct dirent* entry;
    while ((entry = ::readdir(d)) != nullptr) {
        std::string name(entry->d_name);
        if (name == "." || name == "..") continue;
        const std::string base = "/sys/bus/pci/devices/" + name;
        std::string cls = read_file_trim(base + "/class"); // e.g. "0x030200"
        if (cls.size() < 4 || cls.compare(0, 4, "0x03") != 0) continue; // PCI display-controller class only

        std::string vendor = read_file_trim(base + "/vendor");
        // PCI class 0x03xxxx also matches a server's BMC/iLO/iDRAC remote-
        // management video chip (observed on harsper-host: Matrox MGA G200EH
        // at 0000:01:00.1, vendor 0x102b) -- that is never a compute
        // accelerator, so reporting it here would fabricate a GPU that does
        // not exist (exactly what resource-discovery's "가짜 탐지 날조 안 함"
        // forbids). Keep only known discrete-GPU vendors.
        static const char* kKnownBmcVideoVendors[] = {
            "0x102b", // Matrox (HPE iLO)
            "0x1a03", // ASPEED (Dell iDRAC / Supermicro BMC)
        };
        bool is_bmc_video = false;
        for (const char* v : kKnownBmcVideoVendors) {
            if (vendor == v) { is_bmc_video = true; break; }
        }
        if (is_bmc_video) continue;
        if (is_intel_integrated_graphics(vendor, name)) continue; // ERR-013/ISSUE-011

        PciAcceleratorInfo p;
        p.pci_address = name;
        p.pci_class = cls;
        p.vendor_id = vendor;
        p.device_id = read_file_trim(base + "/device");
        p.numa_node = read_numa_node_file(base);
        out.push_back(std::move(p));
    }
    ::closedir(d);
    return out;
}

std::vector<RdmaNicTopology> discover_rdma_nic_topology() {
    std::vector<RdmaNicTopology> out;
    DIR* d = ::opendir("/sys/class/infiniband");
    if (!d) return out;
    struct dirent* entry;
    while ((entry = ::readdir(d)) != nullptr) {
        std::string name(entry->d_name);
        if (name == "." || name == "..") continue;
        const std::string link_path = "/sys/class/infiniband/" + name + "/device";

        RdmaNicTopology r;
        r.device_name = name;
        char buf[4096];
        ssize_t len = ::readlink(link_path.c_str(), buf, sizeof(buf) - 1);
        if (len > 0) {
            buf[len] = '\0';
            std::string target(buf); // e.g. "../../../0000:08:00.0"
            auto pos = target.find_last_of('/');
            r.pci_address = (pos == std::string::npos) ? target : target.substr(pos + 1);
            r.numa_node = read_numa_node_file(link_path); // open() follows the symlink transparently
        }
        out.push_back(std::move(r));
    }
    ::closedir(d);
    return out;
}

std::optional<double> CpuUtilizationSampler::sample() {
    std::ifstream f("/proc/stat");
    if (!f) return std::nullopt;
    std::string first_line;
    std::getline(f, first_line); // "cpu  <user> <nice> <system> <idle> <iowait> <irq> <softirq> <steal> ..."
    std::istringstream iss(first_line);
    std::string cpu_label;
    uint64_t user, nice, system_, idle, iowait, irq, softirq, steal;
    iss >> cpu_label >> user >> nice >> system_ >> idle >> iowait >> irq >> softirq >> steal;
    if (!iss || cpu_label != "cpu") return std::nullopt; // unexpected/truncated format

    uint64_t idle_now = idle + iowait;
    uint64_t total_now = user + nice + system_ + idle + iowait + irq + softirq + steal;

    if (!has_prev_) {
        prev_idle_ = idle_now;
        prev_total_ = total_now;
        has_prev_ = true;
        return std::nullopt; // no baseline yet
    }

    uint64_t idle_delta = (idle_now >= prev_idle_) ? idle_now - prev_idle_ : 0;
    uint64_t total_delta = (total_now >= prev_total_) ? total_now - prev_total_ : 0;
    prev_idle_ = idle_now;
    prev_total_ = total_now;

    if (total_delta == 0) return std::nullopt; // two samples too close together to mean anything
    double busy_ratio = 1.0 - (static_cast<double>(idle_delta) / static_cast<double>(total_delta));
    if (busy_ratio < 0.0) busy_ratio = 0.0;
    if (busy_ratio > 1.0) busy_ratio = 1.0;
    return busy_ratio * 100.0;
}

std::vector<NumaNodeLiveMemory> discover_numa_live_memory() {
    std::vector<NumaNodeLiveMemory> out;
    DIR* d = ::opendir("/sys/devices/system/node");
    if (!d) return out;
    struct dirent* entry;
    while ((entry = ::readdir(d)) != nullptr) {
        std::string name(entry->d_name);
        if (name.size() < 5 || name.compare(0, 4, "node") != 0) continue;
        bool all_digits = std::all_of(name.begin() + 4, name.end(),
                                       [](unsigned char c) { return std::isdigit(c); });
        if (!all_digits) continue;

        std::ifstream mf("/sys/devices/system/node/" + name + "/meminfo");
        std::string line;
        while (mf && std::getline(mf, line)) {
            auto pos = line.find("MemFree:");
            if (pos == std::string::npos) continue;
            std::istringstream iss(line.substr(pos + 8));
            uint64_t kb;
            if (iss >> kb) {
                NumaNodeLiveMemory n;
                n.node_id = std::stoi(name.substr(4));
                n.free_bytes = kb * 1024ULL;
                out.push_back(n);
            }
            break;
        }
    }
    ::closedir(d);
    std::sort(out.begin(), out.end(),
              [](const NumaNodeLiveMemory& a, const NumaNodeLiveMemory& b) { return a.node_id < b.node_id; });
    return out;
}

std::vector<RdmaNicLiveCounters> discover_rdma_nic_live_counters() {
    std::vector<RdmaNicLiveCounters> out;
    DIR* d = ::opendir("/sys/class/infiniband");
    if (!d) return out;
    struct dirent* entry;
    while ((entry = ::readdir(d)) != nullptr) {
        std::string name(entry->d_name);
        if (name == "." || name == "..") continue;
        const std::string port1 = "/sys/class/infiniband/" + name + "/ports/1";

        auto read_u64 = [](const std::string& path) -> uint64_t {
            std::ifstream f(path);
            uint64_t v = 0;
            if (f) f >> v; // missing/unreadable file (e.g. not an mlx5 hw_counter) -> 0
            return v;
        };

        RdmaNicLiveCounters c;
        c.device_name = name;
        c.rx_bytes = read_u64(port1 + "/counters/port_rcv_data") * 4;
        c.tx_bytes = read_u64(port1 + "/counters/port_xmit_data") * 4;
        c.rx_errors = read_u64(port1 + "/counters/port_rcv_errors");
        c.tx_discards = read_u64(port1 + "/counters/port_xmit_discards");
        c.retry_count = read_u64(port1 + "/hw_counters/local_ack_timeout_err")
                      + read_u64(port1 + "/hw_counters/packet_seq_err")
                      + read_u64(port1 + "/hw_counters/out_of_sequence")
                      + read_u64(port1 + "/hw_counters/rnr_nak_retry_err");
        out.push_back(std::move(c));
    }
    ::closedir(d);
    std::sort(out.begin(), out.end(),
              [](const RdmaNicLiveCounters& a, const RdmaNicLiveCounters& b) { return a.device_name < b.device_name; });
    return out;
}

} // namespace hw_discovery
