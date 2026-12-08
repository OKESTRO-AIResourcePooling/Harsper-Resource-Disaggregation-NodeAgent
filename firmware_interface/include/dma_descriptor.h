#pragma once
#include <cstdint>

// Describes one DMA transfer, matching the shape of a typical RNIC/
// accelerator DMA engine descriptor ring entry.
struct DmaDescriptor {
    uint64_t src_addr;
    uint64_t dst_addr;
    uint32_t length;
    uint32_t control; // bitfield: bit0=interrupt-on-complete, bit1=direction, ...
};

// Submits one descriptor to the (mock or real) DMA engine.
bool dma_submit_descriptor(const DmaDescriptor& desc);
