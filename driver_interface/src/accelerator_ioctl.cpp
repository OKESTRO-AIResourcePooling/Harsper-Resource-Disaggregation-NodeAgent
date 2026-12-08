#include "accelerator_ioctl.h"
#include "log.h"
#include <cstring>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

// Placeholder ioctl command numbers for a real /dev/ai_resource kernel
// driver. Replace 'A' (magic) and the layout structs with the real driver's
// UAPI header when integrating actual hardware.
#define AI_RESOURCE_IOC_MAGIC 'A'
#define AI_RESOURCE_IOC_ALLOCATE   _IOW(AI_RESOURCE_IOC_MAGIC, 1, int)
#define AI_RESOURCE_IOC_SUBMIT_JOB _IOWR(AI_RESOURCE_IOC_MAGIC, 2, int)
#define AI_RESOURCE_IOC_RELEASE    _IO(AI_RESOURCE_IOC_MAGIC, 3)

CustomAcceleratorIoctl::CustomAcceleratorIoctl(int device_id, std::string dev_path)
    : device_id_(device_id), dev_path_(std::move(dev_path)) {}

CustomAcceleratorIoctl::~CustomAcceleratorIoctl() {
    close();
}

bool CustomAcceleratorIoctl::open() {
    fd_ = ::open(dev_path_.c_str(), O_RDWR);
    if (fd_ < 0) {
        mock_mode_ = true;
        LOG_WARN("CustomAcceleratorIoctl", dev_path_ << " not present -> falling back to Mock Mode for device "
                 << device_id_);
    } else {
        mock_mode_ = false;
        LOG_INFO("CustomAcceleratorIoctl", "opened " << dev_path_ << " for device " << device_id_ << " (Real Mode)");
    }
    opened_ = true;
    return true;
}

bool CustomAcceleratorIoctl::allocate(int count) {
    if (!opened_) { LOG_ERROR("CustomAcceleratorIoctl", "allocate() called before open()"); return false; }

    if (!mock_mode_) {
        if (::ioctl(fd_, AI_RESOURCE_IOC_ALLOCATE, &count) != 0) {
            LOG_ERROR("CustomAcceleratorIoctl", "ioctl ALLOCATE failed on " << dev_path_);
            return false;
        }
    }
    allocated_ = count;
    LOG_INFO("CustomAcceleratorIoctl", "device " << device_id_ << " allocated " << count
             << " unit(s) [" << (mock_mode_ ? "mock" : "real") << "]");
    return true;
}

bool CustomAcceleratorIoctl::submit_job(void* input, size_t input_size, void* output, size_t output_size) {
    if (!opened_) { LOG_ERROR("CustomAcceleratorIoctl", "submit_job() called before open()"); return false; }

    if (!mock_mode_) {
        struct { void* in; size_t in_size; void* out; size_t out_size; } job{input, input_size, output, output_size};
        if (::ioctl(fd_, AI_RESOURCE_IOC_SUBMIT_JOB, &job) != 0) {
            LOG_ERROR("CustomAcceleratorIoctl", "ioctl SUBMIT_JOB failed on " << dev_path_);
            return false;
        }
        return true;
    }

    size_t n = input_size < output_size ? input_size : output_size;
    if (input && output && n > 0) std::memcpy(output, input, n);
    LOG_DEBUG("CustomAcceleratorIoctl", "[mock] device " << device_id_ << " submit_job() processed " << n << " bytes");
    return true;
}

bool CustomAcceleratorIoctl::release() {
    if (!mock_mode_ && fd_ >= 0) {
        if (::ioctl(fd_, AI_RESOURCE_IOC_RELEASE) != 0) {
            LOG_WARN("CustomAcceleratorIoctl", "ioctl RELEASE failed on " << dev_path_);
        }
    }
    LOG_INFO("CustomAcceleratorIoctl", "device " << device_id_ << " released " << allocated_ << " unit(s)");
    allocated_ = 0;
    return true;
}

bool CustomAcceleratorIoctl::close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    opened_ = false;
    return true;
}
