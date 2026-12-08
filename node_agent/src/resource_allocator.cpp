#include "resource_allocator.h"
#include "log.h"
#include <cstdlib>

ResourceAllocator::ResourceAllocator(uint64_t pool_size, void* pd_for_registration)
    : pd_(pd_for_registration), monitor_(pool_size) {}

ResourceAllocator::~ResourceAllocator() {
    std::lock_guard<std::mutex> lk(mutex_);
    for (auto& kv : blocks_) {
        // PAT-01 (Gap Analysis Q10): log-only, behavior unchanged -- this
        // scope (plain memory allocation, not the Accelerator Session/Tensor
        // path) does not implement Quarantine; see docs/patent/PAT01_STATE_MACHINE.md §10.
        if (!RdmaMemoryManager::deregister_region(kv.second.mr_info)) {
            LOG_ERROR("ResourceAllocator", "~ResourceAllocator: deregister_region failed for alloc_id="
                      << kv.first << " (process exiting, proceeding with free() regardless)");
        }
        std::free(kv.second.addr);
    }
    blocks_.clear();
}

bool ResourceAllocator::allocate(int alloc_id, uint64_t size, MemoryBlock& out) {
    if (!monitor_.reserve_memory(size)) return false;

    // calloc(1, size), not malloc()+memset(): for a fresh allocation large
    // enough that glibc backs it with a new anonymous mmap (the common case
    // for the sizes this pool hands out), the kernel already guarantees
    // those pages are zero on first fault -- calloc knows this and skips the
    // redundant memset, while malloc()+memset() cannot (malloc doesn't tell
    // the caller whether the memory is fresh-from-OS or a recycled,
    // possibly-dirty free-list chunk, so it always needs an explicit zero).
    // Zeroing itself is still required here, not optional: a remote peer
    // gets this region's rkey and can RDMA READ it, so leftover bytes from
    // a previous, unrelated allocation must never be exposed (WBS 13.2/13.3
    // perf investigation; measured ~26ms saved per 100MB, ~250ms per 1GB on
    // this hardware -- see docs/architecture/performance-baseline-and-optimization.md).
    void* buf = std::calloc(1, size);
    if (!buf) {
        LOG_ERROR("ResourceAllocator", "calloc(" << size << ") failed");
        monitor_.release_memory(size);
        return false;
    }

    MemoryRegionInfo mr = RdmaMemoryManager::register_region(pd_, buf, size, true);
    if (mr.rkey == 0) {
        LOG_ERROR("ResourceAllocator", "RDMA memory registration failed for alloc_id=" << alloc_id);
        std::free(buf);
        monitor_.release_memory(size);
        return false;
    }

    MemoryBlock block;
    block.addr = buf;
    block.size = size;
    block.mr_info = mr;
    block.used = true;

    {
        std::lock_guard<std::mutex> lk(mutex_);
        blocks_[alloc_id] = block;
    }
    out = block;
    LOG_INFO("ResourceAllocator", "allocated alloc_id=" << alloc_id << " size=" << size
             << " rkey=0x" << std::hex << mr.rkey << std::dec);
    return true;
}

void ResourceAllocator::free_all() {
    std::lock_guard<std::mutex> lk(mutex_);
    for (auto& kv : blocks_) {
        // PAT-01 (Gap Analysis Q10): log-only, behavior unchanged -- see ~ResourceAllocator() above.
        if (!RdmaMemoryManager::deregister_region(kv.second.mr_info)) {
            LOG_ERROR("ResourceAllocator", "free_all: deregister_region failed for alloc_id=" << kv.first);
        }
        std::free(kv.second.addr);
        monitor_.release_memory(kv.second.size);
        LOG_INFO("ResourceAllocator", "free_all: released orphaned alloc_id=" << kv.first
                 << " size=" << kv.second.size);
    }
    blocks_.clear();
}

bool ResourceAllocator::free(int alloc_id) {
    MemoryBlock block;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        auto it = blocks_.find(alloc_id);
        if (it == blocks_.end()) return false;
        block = it->second;
        blocks_.erase(it);
    }
    // PAT-01 (Gap Analysis Q10): log-only, behavior unchanged -- see ~ResourceAllocator() above.
    if (!RdmaMemoryManager::deregister_region(block.mr_info)) {
        LOG_ERROR("ResourceAllocator", "free: deregister_region failed for alloc_id=" << alloc_id);
    }
    std::free(block.addr);
    monitor_.release_memory(block.size);
    LOG_INFO("ResourceAllocator", "freed alloc_id=" << alloc_id << " size=" << block.size);
    return true;
}

std::vector<int> ResourceAllocator::known_alloc_ids() {
    std::lock_guard<std::mutex> lk(mutex_);
    std::vector<int> out;
    out.reserve(blocks_.size());
    for (auto& kv : blocks_) out.push_back(kv.first);
    return out;
}
