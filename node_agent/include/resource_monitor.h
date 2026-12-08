#pragma once
#include <cstdint>
#include <mutex>

// Snapshot of this node's local resource state, reported to Host Agent on
// registration and on every heartbeat.
struct LocalResource {
    uint64_t total_memory = 0;
    uint64_t free_memory = 0;
    int gpu_count = 0;
    int npu_count = 0;
    int fpga_count = 0;
};

// Resource Monitor: tracks the node's memory pool budget. Device (GPU/NPU/
// FPGA) in-use/free counts are owned by DeviceManager; NodeAgent combines
// both when building a LocalResource snapshot.
class ResourceMonitor {
public:
    ResourceMonitor(uint64_t total_memory);

    bool reserve_memory(uint64_t size);  // false if insufficient free memory
    void release_memory(uint64_t size);

    uint64_t total_memory() const { return total_memory_; }
    uint64_t free_memory();

private:
    std::mutex mutex_;
    uint64_t total_memory_;
    uint64_t free_memory_;
};
