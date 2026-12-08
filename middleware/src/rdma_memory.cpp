#include "rdma_memory.h"
#include "log.h"
#include <atomic>
#include <cstdlib>

#ifndef ENABLE_MOCK_RDMA
#include <infiniband/verbs.h>
#endif

std::mutex RdmaMemoryManager::registry_mutex_;
std::map<uint32_t, MemoryRegionInfo> RdmaMemoryManager::registry_;
uint32_t RdmaMemoryManager::next_rkey_ = 0x10000001u;

MemoryRegionInfo RdmaMemoryManager::register_region(void* pd, void* buffer, size_t size, bool enable_write) {
    MemoryRegionInfo info;
    info.addr = buffer;
    info.size = size;

#ifdef ENABLE_MOCK_RDMA
    (void)pd;
    (void)enable_write;
    {
        std::lock_guard<std::mutex> lk(registry_mutex_);
        info.rkey = next_rkey_++;
    }
    info.remote_addr = reinterpret_cast<uint64_t>(buffer);
    info.mr_handle = nullptr;
    LOG_DEBUG("RdmaMemoryManager", "mock-registered region addr=" << buffer
              << " size=" << size << " rkey=0x" << std::hex << info.rkey << std::dec);
#else
    // Found as a drive-by during WBS 14.4/14.5 live verification (not a
    // Phase 14 regression -- this path is shared by every Real Mode caller,
    // including the pre-existing ResourceAllocator::allocate() for plain
    // memory): if the local RDMA device never resolved (e.g. bound to an
    // address with no matching RDMA interface, such as loopback -- see
    // RdmaEndpoint::rdma_bind()'s own doc comment on this exact failure
    // mode), `pd` is null here and ibv_reg_mr() segfaults dereferencing it
    // instead of returning an error. A null pd is already a documented,
    // expected "device unavailable" condition elsewhere in this codebase;
    // treat it the same way here instead of crashing the whole process.
    if (!pd) {
        LOG_ERROR("RdmaMemoryManager", "register_region() called with a null PD (RDMA device never "
                  "resolved -- e.g. bound to a non-RDMA address) -- refusing instead of crashing");
        return info; // rkey == 0 signals failure
    }
    int access = IBV_ACCESS_LOCAL_WRITE;
    if (enable_write) access |= IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    else access |= IBV_ACCESS_REMOTE_READ;

    ibv_mr* mr = ibv_reg_mr(static_cast<ibv_pd*>(pd), buffer, size, access);
    if (!mr) {
        LOG_ERROR("RdmaMemoryManager", "ibv_reg_mr failed for size=" << size);
        return info; // rkey == 0 signals failure
    }
    info.rkey = mr->rkey;
    info.remote_addr = reinterpret_cast<uint64_t>(buffer);
    info.mr_handle = mr;
    LOG_DEBUG("RdmaMemoryManager", "registered ibv_mr addr=" << buffer
              << " size=" << size << " rkey=0x" << std::hex << info.rkey << std::dec);
#endif

    {
        std::lock_guard<std::mutex> lk(registry_mutex_);
        registry_[info.rkey] = info;
    }
    return info;
}

bool RdmaMemoryManager::deregister_region(MemoryRegionInfo& info) {
    bool ok = true;
#ifndef ENABLE_MOCK_RDMA
    if (info.mr_handle) {
        int rc = ibv_dereg_mr(static_cast<ibv_mr*>(info.mr_handle));
        ok = (rc == 0);
        if (!ok) {
            // PAT-01 (Gap Analysis Q10): previously this return value was
            // discarded entirely (void signature) -- a failed ibv_dereg_mr()
            // was indistinguishable from success. Registry/handle bookkeeping
            // below stays unconditional (BASELINE behavior preserved
            // byte-for-byte); only the *return value* is new, for callers
            // that opt in to acting on it (PAT-01 Quarantine path).
            LOG_ERROR("RdmaMemoryManager", "ibv_dereg_mr failed rc=" << rc
                      << " rkey=0x" << std::hex << info.rkey << std::dec);
        }
        info.mr_handle = nullptr;
    }
#endif
    {
        std::lock_guard<std::mutex> lk(registry_mutex_);
        registry_.erase(info.rkey);
    }
    info.rkey = 0;
    return ok;
}

size_t RdmaMemoryManager::active_mr_count() {
    std::lock_guard<std::mutex> lk(registry_mutex_);
    return registry_.size();
}

bool RdmaMemoryManager::mock_lookup(uint32_t rkey, void** out_addr, size_t* out_size) {
    std::lock_guard<std::mutex> lk(registry_mutex_);
    auto it = registry_.find(rkey);
    if (it == registry_.end()) return false;
    if (out_addr) *out_addr = it->second.addr;
    if (out_size) *out_size = it->second.size;
    return true;
}
