#pragma once
#include <cstdint>

// Command submitted to an accelerator's firmware command queue. Mirrors the
// kind of descriptor a real NIC/accelerator firmware would expose (input/
// output DMA addresses + sizes tagged by a device and command id).
struct FirmwareCommand {
    uint32_t cmd_id;
    uint32_t device_id;
    uint64_t input_addr;
    uint64_t output_addr;
    uint32_t input_size;
    uint32_t output_size;
};

// Sends a command to the (mock or real) firmware command queue. Returns
// immediately after the command is accepted; use fw_wait_complete() to block
// until it finishes.
bool fw_send_command(const FirmwareCommand& cmd);

// Blocks until the given command id completes (or times out).
bool fw_wait_complete(uint32_t cmd_id, int timeout_ms = 5000);

// Reads and clears the sticky error status register/flag.
bool fw_read_error_status();
