#pragma once
#include <cstdint>
#include <string>

// Common "registered compiled model/graph/engine" shape across Framework
// Adapters (WBS 15.1, docs/architecture/remote-tensor-framework-api.md
// §3.3). Deliberately minimal: the actual bytes (TorchScript module /
// GraphDef / serialized TensorRT engine) and framework-specific build
// parameters are NOT here -- each Adapter (WBS 15.2/15.3/15.4) defines its
// own extension for those. This struct only tracks "what asset exists, who
// owns it, which framework it belongs to, and its lifecycle state" -- the
// part that is genuinely common and that a generic cache/registry can
// manage without knowing framework internals.
namespace accel {

struct CompiledAsset {
    enum class State { REGISTERED, BUILDING, READY, RELEASED, FAILED };

    std::string asset_id;
    std::string client_id;  // models/engines are typically reused across many Sessions --
                             // owned at the client scope, not the session scope
    std::string framework;  // free-form ("pytorch"/"tensorflow"/"tensorrt"/...), not an enum --
                             // see design doc §3.4 for why
    uint64_t generation = 0;
    State state = State::REGISTERED;
};

} // namespace accel
