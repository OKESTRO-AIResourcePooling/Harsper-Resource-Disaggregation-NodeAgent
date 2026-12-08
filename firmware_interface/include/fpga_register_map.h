#pragma once
#include <cstdint>

// FPGA Register Map Interface: abstracts MMIO register read/write for an
// FPGA accelerator. In Mock Firmware Mode this is backed by an in-memory
// array standing in for a BAR (PCIe Base Address Register) space; a real
// implementation would mmap() the device's BAR and volatile-access it here.
namespace fpga_reg {

constexpr uint32_t REG_CONTROL       = 0x00;
constexpr uint32_t REG_STATUS        = 0x04;
constexpr uint32_t REG_INPUT_ADDR_LO = 0x10;
constexpr uint32_t REG_INPUT_ADDR_HI = 0x14;
constexpr uint32_t REG_OUTPUT_ADDR_LO= 0x18;
constexpr uint32_t REG_OUTPUT_ADDR_HI= 0x1C;
constexpr uint32_t REG_LENGTH        = 0x20;
constexpr uint32_t REG_ERROR         = 0x30;

constexpr uint32_t CTRL_START_BIT = 0x1;
constexpr uint32_t STATUS_DONE_BIT = 0x1;
constexpr uint32_t STATUS_ERROR_BIT = 0x2;

bool reg_write(int device_id, uint32_t offset, uint32_t value);
bool reg_read(int device_id, uint32_t offset, uint32_t* value);

} // namespace fpga_reg
