#pragma once
#include <cstddef>
#include <memory>
#include <mutex>
#include <vector>
#include "resource_type.h"
#include "gpu_driver_if.h"

// Device Manager: owns one DeviceDriverInterface instance per accelerator
// unit present on the node (GPU/NPU/FPGA/Custom) and dispatches
// allocate/submit_job/release against that abstract interface, so a real
// vendor driver binding can be swapped in per-class without touching
// NodeAgent (see README "Integrating a real driver").
class DeviceManager {
public:
    DeviceManager(int gpu_count, int npu_count, int fpga_count, int custom_count = 1);

    // Reserves `count` free unit(s) of `type` for `alloc_id`, atomically:
    // either all `count` units are reserved, or none are (WBS 7.1/7.2,
    // docs/architecture/multi-unit-device-allocation.md). On success,
    // out_device_id is the first reserved unit's index -- the remaining
    // reserved indices are tracked internally only (no consumer needs the
    // full list yet; see the design doc §3.3 for when to extend this).
    bool allocate(ResourceType type, int count, int alloc_id, int& out_device_id);

    // Frees every unit of `type` currently held by alloc_id (a count>1
    // allocation owns more than one slot -- this frees all of them, not
    // just the first match).
    bool free(ResourceType type, int alloc_id);

    // Frees whichever device slot(s) (GPU/NPU/FPGA/Custom) currently hold
    // alloc_id, without needing to know its resource type up front. Used by
    // NodeControlService.FreeOnNode, whose NodeFreeRequest carries only an
    // alloc_id (see proto/resource_control.proto) -- alloc_id is unique
    // across all resource types on a node, so this search is unambiguous.
    // Frees every matching slot, not just the first (WBS 7.2).
    bool free_by_alloc_id(int alloc_id);

    // WBS 14.4 (docs/architecture/remote-gpu-memory-and-data-path.md §4):
    // finds the slot (if any) of `type` currently held by `alloc_id` and
    // returns its index as `out_device_id` -- this is how
    // AcceleratorSessionManager::SessionCreate() verifies that an
    // accelerator_alloc_id the caller presents is a real, still-live GPU
    // reservation on THIS node (never trusts the caller's alloc_id alone,
    // same principle as WBS 7.4's ownership_key check). Returns false if no
    // slot of that type currently holds alloc_id.
    bool find_device_for_alloc(ResourceType type, int alloc_id, int& out_device_id);

    // Releases every currently-held slot across all resource types,
    // regardless of alloc_id (WBS 12.3 Red Team R3-01 -- same rationale as
    // ResourceAllocator::free_all(), called alongside it on (re-)registration
    // with the Host).
    void release_all();

    int free_count(ResourceType type);
    int total_count(ResourceType type);

    // PAT-01 Round 3 R3-02 fix (docs/verification/accelerator-session-safe-reclaim/
    // round-3-rdma-failure.md): every alloc_id currently held by an in_use
    // slot, across all resource types (GPU/NPU/FPGA/Custom). Used only by
    // NodeAgent::register_to_host() to report "what this process actually
    // still has" to the Host on every (re-)registration, so the Host can
    // reconcile its own ResourceDB against a Node that lost this state in a
    // hard crash+restart (a fresh DeviceManager returns an empty list here).
    std::vector<int> known_alloc_ids();

    bool submit_job(ResourceType type, int device_id, void* in, size_t in_size, void* out, size_t out_size);

    // PAT-01 (docs/patent/PAT01_STATE_MACHINE.md §7.2, PROPOSED/additive): marks
    // a slot as unsafe to reuse -- e.g. the Accelerator Session reclaim path
    // (AcceleratorSessionManager) found backend_->free()/release_engine() to
    // report failure while tearing down a session bound to this slot. A
    // quarantined slot is excluded from allocate() even though it is formally
    // "free" (in_use=false) -- this is the only place QUARANTINED actually
    // blocks reallocation (master prompt §9: "격리 자원은 신규 Session에
    // 재할당하지 않는다"). There is no un-quarantine API: recovery requires a
    // node_agent restart (process-lifetime isolation is the accepted
    // trade-off, not a bug -- see PAT01_STATE_MACHINE.md §7.2).
    void quarantine_slot(ResourceType type, int device_id);
    bool is_quarantined(ResourceType type, int device_id);

private:
    struct DeviceSlot {
        std::unique_ptr<DeviceDriverInterface> driver;
        bool in_use = false;
        int alloc_id = -1;
        bool quarantined = false; // PAT-01, PROPOSED/additive -- see quarantine_slot() above
    };

    std::mutex mutex_;
    std::vector<DeviceSlot> gpu_slots_;
    std::vector<DeviceSlot> npu_slots_;
    std::vector<DeviceSlot> fpga_slots_;
    std::vector<DeviceSlot> custom_slots_;

    std::vector<DeviceSlot>& slots_for(ResourceType type);
};
