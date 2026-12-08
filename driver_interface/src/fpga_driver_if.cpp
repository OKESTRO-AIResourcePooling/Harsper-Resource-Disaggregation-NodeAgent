#include "fpga_driver_if.h"
#include "log.h"
#include "firmware_cmd.h"
#include "dma_descriptor.h"
#include "fpga_register_map.h"
#include <atomic>
#include <cstring>
#include <thread>
#include <chrono>

MockFpgaDriver::MockFpgaDriver(int device_id) : device_id_(device_id) {}

bool MockFpgaDriver::open() {
    opened_ = true;
    LOG_INFO("MockFpgaDriver", "device " << device_id_ << " opened (bitstream assumed pre-loaded)");
    return true;
}

bool MockFpgaDriver::allocate(int count) {
    if (!opened_) { LOG_ERROR("MockFpgaDriver", "allocate() called before open()"); return false; }
    allocated_ = count;
    LOG_INFO("MockFpgaDriver", "device " << device_id_ << " allocated " << count << " unit(s)");
    return true;
}

bool MockFpgaDriver::submit_job(void* input, size_t input_size, void* output, size_t output_size) {
    if (!opened_) { LOG_ERROR("MockFpgaDriver", "submit_job() called before open()"); return false; }

    static std::atomic<uint32_t> s_cmd_id{1};
    size_t n = input_size < output_size ? input_size : output_size;

    // Route through the Firmware Abstraction Layer: program the register
    // map, submit a DMA descriptor for the transfer, then enqueue a firmware
    // command and wait for its completion -- mirroring how a real FPGA
    // accelerator driver would sequence a job.
    uint32_t cmd_id = s_cmd_id++;
    fpga_reg::reg_write(device_id_, fpga_reg::REG_LENGTH, static_cast<uint32_t>(n));
    fpga_reg::reg_write(device_id_, fpga_reg::REG_CONTROL, fpga_reg::CTRL_START_BIT);

    if (input && output && n > 0) {
        DmaDescriptor desc{reinterpret_cast<uint64_t>(input), reinterpret_cast<uint64_t>(output),
                           static_cast<uint32_t>(n), 0};
        dma_submit_descriptor(desc);
    }

    FirmwareCommand cmd{cmd_id, static_cast<uint32_t>(device_id_),
                        reinterpret_cast<uint64_t>(input), reinterpret_cast<uint64_t>(output),
                        static_cast<uint32_t>(input_size), static_cast<uint32_t>(output_size)};
    fw_send_command(cmd);
    bool done = fw_wait_complete(cmd_id, 2000);

    uint32_t status_reg = 0;
    fpga_reg::reg_read(device_id_, fpga_reg::REG_STATUS, &status_reg);

    LOG_DEBUG("MockFpgaDriver", "device " << device_id_ << " submit_job() cmd_id=" << cmd_id
              << " processed " << n << " bytes, status_reg=0x" << std::hex << status_reg << std::dec
              << (done ? " (fw complete)" : " (fw timeout)"));
    return done;
}

bool MockFpgaDriver::release() {
    LOG_INFO("MockFpgaDriver", "device " << device_id_ << " released " << allocated_ << " unit(s)");
    allocated_ = 0;
    return true;
}

bool MockFpgaDriver::close() {
    opened_ = false;
    LOG_INFO("MockFpgaDriver", "device " << device_id_ << " closed");
    return true;
}
