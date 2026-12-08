#pragma once
#include <cstdint>
#include <map>
#include <mutex>
#include <vector>
#include "rdma_memory.h"
#include "resource_monitor.h"

// One outstanding memory allocation: a heap buffer registered as an RDMA
// memory region so a remote peer can target it with RDMA WRITE/READ using
// (remote_addr, rkey). mr_info holds the functional equivalent of an
// ibv_mr* (rkey/remote_addr/mr_handle) without leaking libibverbs types into
// this header.
struct MemoryBlock {
    void* addr = nullptr;
    uint64_t size = 0;
    MemoryRegionInfo mr_info;
    bool used = false;
};

// Resource Allocator: node-local memory pool. Enforces a total budget via
// ResourceMonitor and hands out RDMA-registered buffers keyed by the
// Host-assigned alloc_id, one malloc'd buffer per allocation (simple
// bump/track accounting rather than a full arena sub-allocator -- adequate
// for a reference implementation; see README for scaling notes).
class ResourceAllocator {
public:
    ResourceAllocator(uint64_t pool_size, void* pd_for_registration);
    ~ResourceAllocator();

    bool allocate(int alloc_id, uint64_t size, MemoryBlock& out);
    bool free(int alloc_id);

    // Frees every currently-held block, regardless of alloc_id (WBS 12.3
    // Red Team R3-01: called on (re-)registration with the Host -- a
    // reconnecting node whose heartbeat the Host had to reject because it
    // was already declared DEAD has, by construction, had every one of its
    // ACTIVE allocations marked FAILED and discarded on the Host side
    // already (HostAgent::on_node_down()); this node's own copies of those
    // allocations are now permanently unreachable by their original owner
    // (the Host no longer has the alloc_id/ownership_key to free them) --
    // without this, that memory and its RDMA MR would stay registered
    // forever. First-boot registration calls this too, but it is a no-op
    // then (nothing allocated yet).
    void free_all();

    uint64_t total_bytes() const { return monitor_.total_memory(); }
    uint64_t free_bytes() { return monitor_.free_memory(); }

    // PAT-01 Round 3 R3-02 fix (docs/verification/accelerator-session-safe-reclaim/
    // round-3-rdma-failure.md): every alloc_id currently held in blocks_ --
    // see DeviceManager::known_alloc_ids() for why/how this is used.
    std::vector<int> known_alloc_ids();

private:
    void* pd_;
    ResourceMonitor monitor_;
    std::mutex mutex_;
    std::map<int, MemoryBlock> blocks_;
};
