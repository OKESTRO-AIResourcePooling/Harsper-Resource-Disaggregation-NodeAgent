#include "npu_driver_if.h"
#include "log.h"
#include <cstring>
#include <thread>
#include <chrono>

MockNpuDriver::MockNpuDriver(int device_id) : device_id_(device_id) {}

bool MockNpuDriver::open() {
    opened_ = true;
    LOG_INFO("MockNpuDriver", "device " << device_id_ << " opened");
    return true;
}

bool MockNpuDriver::allocate(int count) {
    if (!opened_) { LOG_ERROR("MockNpuDriver", "allocate() called before open()"); return false; }
    allocated_ = count;
    LOG_INFO("MockNpuDriver", "device " << device_id_ << " allocated " << count << " unit(s)");
    return true;
}

bool MockNpuDriver::submit_job(void* input, size_t input_size, void* output, size_t output_size) {
    if (!opened_) { LOG_ERROR("MockNpuDriver", "submit_job() called before open()"); return false; }
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    size_t n = input_size < output_size ? input_size : output_size;
    if (input && output && n > 0) std::memcpy(output, input, n);
    LOG_DEBUG("MockNpuDriver", "device " << device_id_ << " submit_job() processed " << n << " bytes");
    return true;
}

bool MockNpuDriver::release() {
    LOG_INFO("MockNpuDriver", "device " << device_id_ << " released " << allocated_ << " unit(s)");
    allocated_ = 0;
    return true;
}

bool MockNpuDriver::close() {
    opened_ = false;
    LOG_INFO("MockNpuDriver", "device " << device_id_ << " closed");
    return true;
}
