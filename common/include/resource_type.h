#pragma once
#include <cstdint>
#include <string>

// Resource categories that can be allocated on a remote Node via RDMA.
enum class ResourceType : uint32_t {
    MEMORY = 0,
    GPU    = 1,
    NPU    = 2,
    FPGA   = 3,
    CUSTOM = 4
};

inline const char* resource_type_to_str(ResourceType t) {
    switch (t) {
        case ResourceType::MEMORY: return "memory";
        case ResourceType::GPU:    return "gpu";
        case ResourceType::NPU:    return "npu";
        case ResourceType::FPGA:   return "fpga";
        case ResourceType::CUSTOM: return "custom";
        default: return "unknown";
    }
}

inline bool resource_type_from_str(const std::string& s, ResourceType& out) {
    if (s == "memory") { out = ResourceType::MEMORY; return true; }
    if (s == "gpu")    { out = ResourceType::GPU;    return true; }
    if (s == "npu")    { out = ResourceType::NPU;    return true; }
    if (s == "fpga")   { out = ResourceType::FPGA;   return true; }
    if (s == "custom") { out = ResourceType::CUSTOM; return true; }
    return false;
}
