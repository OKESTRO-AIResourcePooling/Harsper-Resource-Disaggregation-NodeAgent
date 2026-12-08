#pragma once
#include <cstdint>
#include <cstddef>
#include <map>
#include <mutex>

// Describes one registered memory region, real or mock.
struct MemoryRegionInfo {
    void*    addr        = nullptr;
    size_t   size        = 0;
    uint32_t rkey         = 0;
    uint64_t remote_addr = 0;   // value to hand to a remote peer for RDMA read/write
    void*    mr_handle   = nullptr; // ibv_mr* in Real Mode, nullptr in Mock Mode
};

// Registers local memory for remote RDMA access.
//
// Real Mode: calls ibv_reg_mr() against the supplied protection domain with
// LOCAL_WRITE | REMOTE_READ | REMOTE_WRITE access flags.
//
// Mock Mode: generates a synthetic rkey and records {rkey -> (addr,size)} in
// a process-wide registry, so the Mock RDMA transport (plain TCP + memcpy)
// can resolve an incoming rkey to a local buffer when a peer issues a
// mock RDMA read/write.
class RdmaMemoryManager {
public:
    // pd: ibv_pd* in Real Mode; ignored in Mock Mode.
    static MemoryRegionInfo register_region(void* pd, void* buffer, size_t size, bool enable_write = true);
    // PAT-01 (additive): returns false if ibv_dereg_mr() itself reported failure
    // (Real Mode only; Mock Mode always succeeds). Internal bookkeeping (registry
    // erase, info.rkey/mr_handle reset) is unconditional either way -- this return
    // value exists only so a caller MAY act on the failure (e.g. PAT-01's
    // Quarantine path); every pre-existing caller still compiles unchanged and
    // keeps its old behavior by simply not reading it.
    static bool deregister_region(MemoryRegionInfo& info);

    // Mock-Mode-only: resolve rkey -> local pointer/size. Returns false if unknown.
    static bool mock_lookup(uint32_t rkey, void** out_addr, size_t* out_size);

    // WBS 8.2: number of currently-registered regions (Real and Mock Mode
    // both maintain `registry_`, so this doubles as the live MR count --
    // no separate counter needed, see docs/architecture/rdma-counter-collector.md.
    static size_t active_mr_count();

private:
    static std::mutex registry_mutex_;
    static std::map<uint32_t, MemoryRegionInfo> registry_;
    static uint32_t next_rkey_;
};
