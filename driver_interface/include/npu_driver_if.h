#pragma once
#include "gpu_driver_if.h"

// Mock NPU driver. Same simulated lifecycle as MockGpuDriver; kept as a
// distinct type so Device Manager/logging can differentiate accelerator
// classes, and so a real NPU SDK binding can replace it independently.
class MockNpuDriver : public DeviceDriverInterface {
public:
    explicit MockNpuDriver(int device_id);

    bool open() override;
    bool allocate(int count) override;
    bool submit_job(void* input, size_t input_size, void* output, size_t output_size) override;
    bool release() override;
    bool close() override;

    const char* name() const override { return "MockNpuDriver"; }
    int allocated_count() const override { return allocated_; }

private:
    int device_id_;
    bool opened_ = false;
    int allocated_ = 0;
};
