#include "firmware_cmd.h"
#include "accelerator_fw.h"

// Thin free-function API delegating to the AcceleratorFirmwareQueue
// singleton. Kept as the public entry point per the design spec so callers
// (device_manager, driver_interface) never need to know about the queue
// class itself.
bool fw_send_command(const FirmwareCommand& cmd) {
    return AcceleratorFirmwareQueue::instance().send_command(cmd);
}

bool fw_wait_complete(uint32_t cmd_id, int timeout_ms) {
    return AcceleratorFirmwareQueue::instance().wait_complete(cmd_id, timeout_ms);
}

bool fw_read_error_status() {
    return AcceleratorFirmwareQueue::instance().read_error_status();
}
