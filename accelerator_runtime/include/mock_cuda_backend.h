#pragma once
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>
#include "accelerator_backend.h"

// Mock Backend (WBS 14.4, design doc §3.1): no hardware/toolkit required.
// VRAM is a std::vector<uint8_t> per handle; streams/events are stateless --
// every call is already "done" by the time it returns (same philosophy as
// Mock RDMA: synchronous TCP+memcpy standing in for an async transport).
// launch() actually mutates the backing bytes (never fabricates a result) so
// data-integrity tests exercising this backend are meaningful.
class MockCudaBackend : public AcceleratorBackend {
public:
    explicit MockCudaBackend(int device_count = 1);

    bool init() override;
    int  device_count() override;

    bool alloc(int device_id, uint64_t bytes, DeviceHandle& out) override;
    void free(DeviceHandle h) override;

    bool memcpy_h2d(DeviceHandle dst, const void* src, uint64_t bytes) override;
    bool memcpy_d2h(void* dst, DeviceHandle src, uint64_t bytes) override;

    bool create_stream(int device_id, StreamHandle& out) override;
    void destroy_stream(StreamHandle s) override;
    bool synchronize_stream(StreamHandle s) override;

    bool launch(StreamHandle s, int opcode, DeviceHandle a, DeviceHandle b,
                DeviceHandle out, uint64_t n) override;

    bool record_event(StreamHandle s, EventHandle& out) override;
    bool synchronize_event(EventHandle e) override;
    void destroy_event(EventHandle e) override;

    // WBS 15.4: Mock never interprets engine bytes (no TensorRT here) --
    // register_engine just stores the blob, execute_engine does an
    // identity-copy per input/output pair (min of the two buffer sizes),
    // same "actually move the bytes, never fabricate a result" philosophy
    // as launch() above. Good enough to exercise the asset lifecycle
    // (register/execute/release) and the RDMA path around it without a
    // real TensorRT runtime.
    bool register_engine(int device_id, const std::string& framework,
                          const std::string& engine_blob, EngineHandle& out) override;
    void release_engine(EngineHandle h) override;
    bool execute_engine(StreamHandle s, EngineHandle engine,
                         const std::vector<DeviceHandle>& inputs,
                         const std::vector<DeviceHandle>& outputs,
                         std::optional<double>* out_gpu_preparation_ms = nullptr) override;

    // WBS 16.2: honest numbers, not fabricated -- vram_used_bytes is the real
    // sum of this device's vram_[] entries (what this Mock actually
    // allocated), vram_total_bytes stays 0 (Mock never modeled a VRAM
    // capacity ceiling) and utilization_percent stays -1 (Mock never
    // simulates compute load, so there's nothing honest to report besides
    // "unavailable" -- reporting 0% would wrongly imply it was measured).
    GpuTelemetry get_gpu_telemetry(int device_id) override;

private:
    int device_count_;
    std::mutex mutex_;
    std::unordered_map<DeviceHandle, std::vector<uint8_t>> vram_;
    std::unordered_map<DeviceHandle, int> vram_device_; // WBS 16.2: which device_id each vram_ entry belongs to
    std::unordered_map<StreamHandle, bool> streams_;  // value unused, presence = valid
    std::unordered_map<EventHandle, bool> events_;
    std::unordered_map<EngineHandle, std::string> engines_;
    uint64_t next_handle_ = 1; // 0 is reserved (kInvalidDeviceHandle etc.)
};
