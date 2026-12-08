#include "gpu_driver_if.h"
#include "log.h"
#include <cstring>
#include <thread>
#include <chrono>

MockGpuDriver::MockGpuDriver(int device_id) : device_id_(device_id) {}

bool MockGpuDriver::open() {
    opened_ = true;
    LOG_INFO("MockGpuDriver", "device " << device_id_ << " opened");
    return true;
}

bool MockGpuDriver::allocate(int count) {
    if (!opened_) { LOG_ERROR("MockGpuDriver", "allocate() called before open()"); return false; }
    allocated_ = count;
    LOG_INFO("MockGpuDriver", "device " << device_id_ << " allocated " << count << " unit(s)");
    return true;
}

bool MockGpuDriver::submit_job(void* input, size_t input_size, void* output, size_t output_size) {
    if (!opened_) { LOG_ERROR("MockGpuDriver", "submit_job() called before open()"); return false; }
    std::this_thread::sleep_for(std::chrono::milliseconds(5)); // simulate kernel execution latency
    size_t n = input_size < output_size ? input_size : output_size;
    if (input && output && n > 0) std::memcpy(output, input, n);
    LOG_DEBUG("MockGpuDriver", "device " << device_id_ << " submit_job() processed " << n << " bytes");
    return true;
}

bool MockGpuDriver::release() {
    LOG_INFO("MockGpuDriver", "device " << device_id_ << " released " << allocated_ << " unit(s)");
    allocated_ = 0;
    return true;
}

bool MockGpuDriver::close() {
    opened_ = false;
    LOG_INFO("MockGpuDriver", "device " << device_id_ << " closed");
    return true;
}
