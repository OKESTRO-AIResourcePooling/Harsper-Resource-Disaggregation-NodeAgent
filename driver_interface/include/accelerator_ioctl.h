#pragma once
#include "gpu_driver_if.h"
#include <string>

// Custom Accelerator device interface. Talks to /dev/ai_resource via ioctl()
// when the device node exists (Real Mode); otherwise transparently falls
// back to an in-process Mock Mode so the rest of the system (Node Agent,
// resource_client --alloc custom) works unmodified on a machine with no
// custom accelerator hardware.
//
// The ioctl command numbers below are placeholders for a real kernel driver
// and are only ever issued when /dev/ai_resource is actually present.
class CustomAcceleratorIoctl : public DeviceDriverInterface {
public:
    explicit CustomAcceleratorIoctl(int device_id, std::string dev_path = "/dev/ai_resource");
    ~CustomAcceleratorIoctl() override;

    bool open() override;
    bool allocate(int count) override;
    bool submit_job(void* input, size_t input_size, void* output, size_t output_size) override;
    bool release() override;
    bool close() override;

    const char* name() const override { return mock_mode_ ? "CustomAcceleratorIoctl(mock)" : "CustomAcceleratorIoctl"; }
    int allocated_count() const override { return allocated_; }
    bool is_mock_mode() const { return mock_mode_; }

private:
    int device_id_;
    std::string dev_path_;
    int fd_ = -1;
    bool mock_mode_ = true;
    bool opened_ = false;
    int allocated_ = 0;
};
