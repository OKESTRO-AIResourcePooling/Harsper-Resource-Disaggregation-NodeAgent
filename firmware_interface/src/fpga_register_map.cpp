#include "fpga_register_map.h"
#include "log.h"
#include <array>
#include <map>
#include <mutex>

namespace fpga_reg {
namespace {
std::mutex g_mutex;
// device_id -> 4KB mock BAR register space
std::map<int, std::array<uint32_t, 1024>> g_bars;
}

bool reg_write(int device_id, uint32_t offset, uint32_t value) {
    std::lock_guard<std::mutex> lk(g_mutex);
    uint32_t idx = offset / 4;
    if (idx >= 1024) {
        LOG_ERROR("FpgaRegisterMap", "reg_write: offset 0x" << std::hex << offset << std::dec << " out of range");
        return false;
    }
    g_bars[device_id][idx] = value;
    LOG_DEBUG("FpgaRegisterMap", "[mock-bar] device=" << device_id << " write [0x"
              << std::hex << offset << "]=0x" << value << std::dec);

    // Emulate hardware behavior: writing CONTROL.START immediately marks STATUS.DONE.
    if (offset == REG_CONTROL && (value & CTRL_START_BIT)) {
        g_bars[device_id][REG_STATUS / 4] = STATUS_DONE_BIT;
    }
    return true;
}

bool reg_read(int device_id, uint32_t offset, uint32_t* value) {
    if (!value) return false;
    std::lock_guard<std::mutex> lk(g_mutex);
    uint32_t idx = offset / 4;
    if (idx >= 1024) {
        LOG_ERROR("FpgaRegisterMap", "reg_read: offset 0x" << std::hex << offset << std::dec << " out of range");
        return false;
    }
    *value = g_bars[device_id][idx];
    LOG_DEBUG("FpgaRegisterMap", "[mock-bar] device=" << device_id << " read [0x"
              << std::hex << offset << "]=0x" << *value << std::dec);
    return true;
}

} // namespace fpga_reg
