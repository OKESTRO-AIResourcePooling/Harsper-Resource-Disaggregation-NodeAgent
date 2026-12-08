#pragma once
#include <cstddef>
#include <string>

// Common abstract interface implemented by every accelerator driver binding
// (GPU / NPU / FPGA / Custom). Node Agent's DeviceManager programs against
// this interface only, so a real vendor driver can be dropped in later
// without touching Node Agent code (see README "Integrating a real driver").
class DeviceDriverInterface {
public:
    virtual ~DeviceDriverInterface() = default;

    virtual bool open() = 0;
    virtual bool allocate(int count) = 0;
    virtual bool submit_job(void* input, size_t input_size, void* output, size_t output_size) = 0;
    virtual bool release() = 0;
    virtual bool close() = 0;

    virtual const char* name() const = 0;
    virtual int allocated_count() const = 0;
};

// Mock GPU driver: simulates device open/allocate/submit_job/release/close
// without requiring an actual CUDA/ROCm stack. submit_job() simply copies
// input to output (up to the smaller size) after a short simulated delay,
// standing in for a compute kernel.
class MockGpuDriver : public DeviceDriverInterface {
public:
    explicit MockGpuDriver(int device_id);

    bool open() override;
    bool allocate(int count) override;
    bool submit_job(void* input, size_t input_size, void* output, size_t output_size) override;
    bool release() override;
    bool close() override;

    const char* name() const override { return "MockGpuDriver"; }
    int allocated_count() const override { return allocated_; }

private:
    int device_id_;
    bool opened_ = false;
    int allocated_ = 0;
};
