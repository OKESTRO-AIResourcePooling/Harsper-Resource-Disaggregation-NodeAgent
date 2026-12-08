#pragma once
#include "gpu_driver_if.h"

// Mock FPGA driver. Simulated lifecycle; a real binding would replace
// submit_job() with a bitstream-programmed register-map command sequence
// (see firmware_interface/fpga_register_map.h).
class MockFpgaDriver : public DeviceDriverInterface {
public:
    explicit MockFpgaDriver(int device_id);

    bool open() override;
    bool allocate(int count) override;
    bool submit_job(void* input, size_t input_size, void* output, size_t output_size) override;
    bool release() override;
    bool close() override;

    const char* name() const override { return "MockFpgaDriver"; }
    int allocated_count() const override { return allocated_; }

private:
    int device_id_;
    bool opened_ = false;
    int allocated_ = 0;
};
