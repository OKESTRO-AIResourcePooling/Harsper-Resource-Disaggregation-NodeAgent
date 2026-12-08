#include "resource_monitor.h"
#include "log.h"

ResourceMonitor::ResourceMonitor(uint64_t total_memory)
    : total_memory_(total_memory), free_memory_(total_memory) {}

bool ResourceMonitor::reserve_memory(uint64_t size) {
    std::lock_guard<std::mutex> lk(mutex_);
    if (size > free_memory_) {
        LOG_WARN("ResourceMonitor", "insufficient memory: requested=" << size << " free=" << free_memory_);
        return false;
    }
    free_memory_ -= size;
    return true;
}

void ResourceMonitor::release_memory(uint64_t size) {
    std::lock_guard<std::mutex> lk(mutex_);
    free_memory_ += size;
    if (free_memory_ > total_memory_) free_memory_ = total_memory_; // safety clamp
}

uint64_t ResourceMonitor::free_memory() {
    std::lock_guard<std::mutex> lk(mutex_);
    return free_memory_;
}
