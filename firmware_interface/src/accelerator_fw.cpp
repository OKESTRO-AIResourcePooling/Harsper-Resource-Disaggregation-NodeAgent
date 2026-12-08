#include "accelerator_fw.h"
#include "log.h"
#include <algorithm>
#include <chrono>

AcceleratorFirmwareQueue& AcceleratorFirmwareQueue::instance() {
    static AcceleratorFirmwareQueue inst;
    return inst;
}

AcceleratorFirmwareQueue::AcceleratorFirmwareQueue() {
    worker_ = std::thread(&AcceleratorFirmwareQueue::worker_loop, this);
}

AcceleratorFirmwareQueue::~AcceleratorFirmwareQueue() {
    running_ = false;
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

bool AcceleratorFirmwareQueue::send_command(const FirmwareCommand& cmd) {
    {
        std::lock_guard<std::mutex> lk(mutex_);
        queue_.push_back(cmd);
        pending_[cmd.cmd_id] = false;
    }
    cv_.notify_all();
    LOG_DEBUG("AcceleratorFirmwareQueue", "[mock-fw] cmd_id=" << cmd.cmd_id
              << " device_id=" << cmd.device_id << " enqueued (in_size=" << cmd.input_size
              << " out_size=" << cmd.output_size << ")");
    return true;
}

void AcceleratorFirmwareQueue::worker_loop() {
    while (running_) {
        FirmwareCommand cmd{};
        bool have_cmd = false;
        {
            std::unique_lock<std::mutex> lk(mutex_);
            cv_.wait_for(lk, std::chrono::milliseconds(50), [this] { return !queue_.empty() || !running_; });
            if (!running_) break;
            if (!queue_.empty()) {
                cmd = queue_.front();
                queue_.erase(queue_.begin());
                have_cmd = true;
            }
        }
        if (have_cmd) {
            // Simulate firmware processing latency proportional to transfer size.
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            {
                std::lock_guard<std::mutex> lk(mutex_);
                pending_[cmd.cmd_id] = true;
            }
            cv_.notify_all();
            LOG_DEBUG("AcceleratorFirmwareQueue", "[mock-fw] cmd_id=" << cmd.cmd_id << " completed");
        }
    }
}

bool AcceleratorFirmwareQueue::wait_complete(uint32_t cmd_id, int timeout_ms) {
    std::unique_lock<std::mutex> lk(mutex_);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (true) {
        auto it = pending_.find(cmd_id);
        if (it != pending_.end() && it->second) {
            pending_.erase(it);
            return true;
        }
        if (cv_.wait_until(lk, deadline) == std::cv_status::timeout) {
            LOG_WARN("AcceleratorFirmwareQueue", "wait_complete timed out for cmd_id=" << cmd_id);
            return false;
        }
    }
}

bool AcceleratorFirmwareQueue::read_error_status() {
    return error_flag_.exchange(false);
}
