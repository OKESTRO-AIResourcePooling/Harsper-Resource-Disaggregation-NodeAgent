#pragma once
#include "firmware_cmd.h"
#include <atomic>
#include <condition_variable>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

// Accelerator Firmware Command Queue: the singleton backing implementation
// for fw_send_command()/fw_wait_complete()/fw_read_error_status().
//
// Mock Firmware Mode (always active unless a real backend is compiled in):
// a background worker thread drains submitted commands and marks them
// complete after a simulated processing delay, occasionally could report
// an error via the sticky error flag (kept false by default here).
//
// This class is intentionally not exposed outside firmware_interface; other
// layers should only use the free functions declared in firmware_cmd.h.
class AcceleratorFirmwareQueue {
public:
    static AcceleratorFirmwareQueue& instance();

    bool send_command(const FirmwareCommand& cmd);
    bool wait_complete(uint32_t cmd_id, int timeout_ms);
    bool read_error_status();

    ~AcceleratorFirmwareQueue();

private:
    AcceleratorFirmwareQueue();
    void worker_loop();

    std::thread worker_;
    std::atomic<bool> running_{true};

    std::mutex mutex_;
    std::condition_variable cv_;
    std::map<uint32_t, bool> pending_;   // cmd_id -> completed
    std::vector<FirmwareCommand> queue_;
    std::atomic<bool> error_flag_{false};
};
