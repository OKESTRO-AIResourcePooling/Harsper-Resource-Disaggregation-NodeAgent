#include "device_manager.h"
#include "npu_driver_if.h"
#include "fpga_driver_if.h"
#include "accelerator_ioctl.h"
#include "log.h"

DeviceManager::DeviceManager(int gpu_count, int npu_count, int fpga_count, int custom_count) {
    for (int i = 0; i < gpu_count; ++i) {
        DeviceSlot slot;
        slot.driver = std::make_unique<MockGpuDriver>(i);
        slot.driver->open();
        gpu_slots_.push_back(std::move(slot));
    }
    for (int i = 0; i < npu_count; ++i) {
        DeviceSlot slot;
        slot.driver = std::make_unique<MockNpuDriver>(i);
        slot.driver->open();
        npu_slots_.push_back(std::move(slot));
    }
    for (int i = 0; i < fpga_count; ++i) {
        DeviceSlot slot;
        slot.driver = std::make_unique<MockFpgaDriver>(i);
        slot.driver->open();
        fpga_slots_.push_back(std::move(slot));
    }
    for (int i = 0; i < custom_count; ++i) {
        DeviceSlot slot;
        slot.driver = std::make_unique<CustomAcceleratorIoctl>(i);
        slot.driver->open();
        custom_slots_.push_back(std::move(slot));
    }
    LOG_INFO("DeviceManager", "initialized gpu=" << gpu_count << " npu=" << npu_count
             << " fpga=" << fpga_count << " custom=" << custom_count);
}

std::vector<DeviceManager::DeviceSlot>& DeviceManager::slots_for(ResourceType type) {
    switch (type) {
        case ResourceType::GPU: return gpu_slots_;
        case ResourceType::NPU: return npu_slots_;
        case ResourceType::FPGA: return fpga_slots_;
        default: return custom_slots_;
    }
}

bool DeviceManager::allocate(ResourceType type, int count, int alloc_id, int& out_device_id) {
    if (type == ResourceType::MEMORY) return false; // memory handled by ResourceAllocator
    if (count < 1) return false;

    // WBS 7.1/7.2 (docs/architecture/multi-unit-device-allocation.md §3.1):
    // all-or-nothing reservation. Count free slots first so a request that
    // can't be fully satisfied never partially reserves anything.
    std::lock_guard<std::mutex> lk(mutex_);
    auto& slots = slots_for(type);
    int free_now = 0;
    // PAT-01: a quarantined slot is never counted as free, even though
    // in_use==false -- see device_manager.h quarantine_slot() comment.
    for (auto& slot : slots) if (!slot.in_use && !slot.quarantined) ++free_now;
    if (free_now < count) {
        LOG_WARN("DeviceManager", "insufficient free " << resource_type_to_str(type)
                 << " devices: need=" << count << " free=" << free_now);
        return false;
    }

    std::vector<size_t> reserved;
    reserved.reserve(static_cast<size_t>(count));
    for (size_t i = 0; i < slots.size() && reserved.size() < static_cast<size_t>(count); ++i) {
        if (slots[i].in_use || slots[i].quarantined) continue;
        if (!slots[i].driver->allocate(1)) continue; // real driver may still refuse; roll back below if short
        slots[i].in_use = true;
        slots[i].alloc_id = alloc_id;
        reserved.push_back(i);
    }

    if (reserved.size() < static_cast<size_t>(count)) {
        // A driver-level allocate() refused mid-reservation -- roll back
        // everything this call just reserved (never leave a partial grant).
        for (size_t i : reserved) {
            slots[i].driver->release();
            slots[i].in_use = false;
            slots[i].alloc_id = -1;
        }
        LOG_WARN("DeviceManager", "driver refused mid-reservation for " << resource_type_to_str(type)
                 << ", rolled back " << reserved.size() << " slot(s) for alloc_id=" << alloc_id);
        return false;
    }

    out_device_id = static_cast<int>(reserved.front());
    LOG_INFO("DeviceManager", resource_type_to_str(type) << " reserved " << count
             << " device(s) (first device_id=" << out_device_id << ") for alloc_id=" << alloc_id);
    return true;
}

bool DeviceManager::free(ResourceType type, int alloc_id) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto& slots = slots_for(type);
    bool freed_any = false;
    for (auto& slot : slots) {
        if (slot.in_use && slot.alloc_id == alloc_id) {
            slot.driver->release();
            slot.in_use = false;
            slot.alloc_id = -1;
            freed_any = true; // WBS 7.2: keep scanning -- a count>1 allocation owns multiple slots
        }
    }
    return freed_any;
}

bool DeviceManager::free_by_alloc_id(int alloc_id) {
    std::lock_guard<std::mutex> lk(mutex_);
    bool freed_any = false;
    for (auto* slots : {&gpu_slots_, &npu_slots_, &fpga_slots_, &custom_slots_}) {
        for (auto& slot : *slots) {
            if (slot.in_use && slot.alloc_id == alloc_id) {
                slot.driver->release();
                slot.in_use = false;
                slot.alloc_id = -1;
                freed_any = true; // WBS 7.2: don't stop at the first slot -- free every unit this alloc_id owns
            }
        }
    }
    return freed_any;
}

bool DeviceManager::find_device_for_alloc(ResourceType type, int alloc_id, int& out_device_id) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto& slots = slots_for(type);
    for (size_t i = 0; i < slots.size(); ++i) {
        if (slots[i].in_use && slots[i].alloc_id == alloc_id) {
            out_device_id = static_cast<int>(i);
            return true;
        }
    }
    return false;
}

void DeviceManager::release_all() {
    std::lock_guard<std::mutex> lk(mutex_);
    for (auto* slots : {&gpu_slots_, &npu_slots_, &fpga_slots_, &custom_slots_}) {
        for (auto& slot : *slots) {
            if (slot.in_use) {
                slot.driver->release();
                LOG_INFO("DeviceManager", "release_all: released orphaned alloc_id=" << slot.alloc_id);
                slot.in_use = false;
                slot.alloc_id = -1;
            }
        }
    }
}

int DeviceManager::free_count(ResourceType type) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto& slots = slots_for(type);
    int n = 0;
    for (auto& s : slots) if (!s.in_use && !s.quarantined) ++n; // PAT-01: quarantined slots are never "free"
    return n;
}

int DeviceManager::total_count(ResourceType type) {
    std::lock_guard<std::mutex> lk(mutex_);
    return static_cast<int>(slots_for(type).size());
}

bool DeviceManager::submit_job(ResourceType type, int device_id, void* in, size_t in_size, void* out, size_t out_size) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto& slots = slots_for(type);
    if (device_id < 0 || static_cast<size_t>(device_id) >= slots.size()) return false;
    return slots[device_id].driver->submit_job(in, in_size, out, out_size);
}

void DeviceManager::quarantine_slot(ResourceType type, int device_id) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto& slots = slots_for(type);
    if (device_id < 0 || static_cast<size_t>(device_id) >= slots.size()) return;
    slots[device_id].quarantined = true;
    LOG_ERROR("DeviceManager", "quarantine_slot: " << resource_type_to_str(type) << " device_id=" << device_id
              << " marked QUARANTINED -- excluded from future allocation until node_agent restart "
              << "(PAT-01, backend release reported failure; operator attention likely needed)");
}

bool DeviceManager::is_quarantined(ResourceType type, int device_id) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto& slots = slots_for(type);
    if (device_id < 0 || static_cast<size_t>(device_id) >= slots.size()) return false;
    return slots[device_id].quarantined;
}

std::vector<int> DeviceManager::known_alloc_ids() {
    std::lock_guard<std::mutex> lk(mutex_);
    std::vector<int> out;
    for (auto* slots : {&gpu_slots_, &npu_slots_, &fpga_slots_, &custom_slots_}) {
        for (auto& slot : *slots) {
            if (slot.in_use) out.push_back(slot.alloc_id);
        }
    }
    return out;
}
