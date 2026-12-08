#include "dma_descriptor.h"
#include "log.h"
#include <cstring>
#include <thread>
#include <chrono>

// Mock DMA Engine: submitting a descriptor performs the transfer immediately
// via memcpy (when both addresses are valid process pointers) and logs it.
// A real implementation would write the descriptor into a ring buffer that
// the RNIC/accelerator DMA engine consumes asynchronously.
bool dma_submit_descriptor(const DmaDescriptor& desc) {
    if (desc.length == 0) {
        LOG_WARN("DmaDescriptor", "submit_descriptor: zero-length transfer ignored");
        return false;
    }

    std::this_thread::sleep_for(std::chrono::microseconds(100)); // simulate DMA latency

    void* src = reinterpret_cast<void*>(desc.src_addr);
    void* dst = reinterpret_cast<void*>(desc.dst_addr);
    if (src && dst) {
        std::memcpy(dst, src, desc.length);
    }

    LOG_DEBUG("DmaDescriptor", "[mock-dma] submitted src=0x" << std::hex << desc.src_addr
              << " dst=0x" << desc.dst_addr << std::dec
              << " length=" << desc.length << " control=0x" << std::hex << desc.control << std::dec);
    return true;
}
