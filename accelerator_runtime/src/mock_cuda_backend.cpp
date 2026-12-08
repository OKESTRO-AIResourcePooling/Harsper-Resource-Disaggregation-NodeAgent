#include "mock_cuda_backend.h"
#include <algorithm>
#include <cstring>

MockCudaBackend::MockCudaBackend(int device_count) : device_count_(device_count) {}

bool MockCudaBackend::init() { return true; }
int  MockCudaBackend::device_count() { return device_count_; }

bool MockCudaBackend::alloc(int device_id, uint64_t bytes, DeviceHandle& out) {
    if (device_id < 0 || device_id >= device_count_) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    DeviceHandle h = next_handle_++;
    vram_[h] = std::vector<uint8_t>(bytes, 0); // zero-init, same guarantee as ResourceAllocator::allocate()
    vram_device_[h] = device_id; // WBS 16.2: remember for get_gpu_telemetry()'s per-device sum
    out = h;
    return true;
}

void MockCudaBackend::free(DeviceHandle h) {
    std::lock_guard<std::mutex> lk(mutex_);
    vram_.erase(h);
    vram_device_.erase(h);
}

bool MockCudaBackend::memcpy_h2d(DeviceHandle dst, const void* src, uint64_t bytes) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = vram_.find(dst);
    if (it == vram_.end() || bytes > it->second.size()) return false;
    std::memcpy(it->second.data(), src, bytes);
    return true;
}

bool MockCudaBackend::memcpy_d2h(void* dst, DeviceHandle src, uint64_t bytes) {
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = vram_.find(src);
    if (it == vram_.end() || bytes > it->second.size()) return false;
    std::memcpy(dst, it->second.data(), bytes);
    return true;
}

bool MockCudaBackend::create_stream(int device_id, StreamHandle& out) {
    (void)device_id; // no per-device state to track in Mock
    std::lock_guard<std::mutex> lk(mutex_);
    StreamHandle s = next_handle_++;
    streams_[s] = true;
    out = s;
    return true;
}

void MockCudaBackend::destroy_stream(StreamHandle s) {
    std::lock_guard<std::mutex> lk(mutex_);
    streams_.erase(s);
}

bool MockCudaBackend::synchronize_stream(StreamHandle s) {
    std::lock_guard<std::mutex> lk(mutex_);
    return streams_.count(s) > 0; // nothing to wait for -- every op already ran synchronously
}

bool MockCudaBackend::launch(StreamHandle s, int opcode, DeviceHandle a, DeviceHandle b,
                              DeviceHandle out, uint64_t n) {
    std::lock_guard<std::mutex> lk(mutex_);
    if (streams_.count(s) == 0) return false;
    if (opcode != OP_VECTOR_ADD) return false;
    auto ia = vram_.find(a), ib = vram_.find(b), iout = vram_.find(out);
    if (ia == vram_.end() || ib == vram_.end() || iout == vram_.end()) return false;
    uint64_t bytes = n * sizeof(float);
    if (ia->second.size() < bytes || ib->second.size() < bytes || iout->second.size() < bytes) return false;
    const float* fa = reinterpret_cast<const float*>(ia->second.data());
    const float* fb = reinterpret_cast<const float*>(ib->second.data());
    float* fout = reinterpret_cast<float*>(iout->second.data());
    for (uint64_t i = 0; i < n; ++i) fout[i] = fa[i] + fb[i];
    return true;
}

bool MockCudaBackend::record_event(StreamHandle s, EventHandle& out) {
    std::lock_guard<std::mutex> lk(mutex_);
    if (streams_.count(s) == 0) return false;
    EventHandle e = next_handle_++;
    events_[e] = true;
    out = e;
    return true;
}

bool MockCudaBackend::synchronize_event(EventHandle e) {
    std::lock_guard<std::mutex> lk(mutex_);
    return events_.count(e) > 0;
}

void MockCudaBackend::destroy_event(EventHandle e) {
    std::lock_guard<std::mutex> lk(mutex_);
    events_.erase(e);
}

bool MockCudaBackend::register_engine(int device_id, const std::string& /*framework*/,
                                       const std::string& engine_blob, EngineHandle& out) {
    if (device_id < 0 || device_id >= device_count_) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    EngineHandle h = next_handle_++;
    engines_[h] = engine_blob;
    out = h;
    return true;
}

void MockCudaBackend::release_engine(EngineHandle h) {
    std::lock_guard<std::mutex> lk(mutex_);
    engines_.erase(h);
}

bool MockCudaBackend::execute_engine(StreamHandle s, EngineHandle engine,
                                      const std::vector<DeviceHandle>& inputs,
                                      const std::vector<DeviceHandle>& outputs,
                                      std::optional<double>* /*out_gpu_preparation_ms*/) {
    std::lock_guard<std::mutex> lk(mutex_);
    if (streams_.count(s) == 0) return false;
    if (engines_.count(engine) == 0) return false;
    if (inputs.empty() || outputs.empty()) return false;
    // Mock never interprets engine bytes, so it has no way to know a real
    // engine's true input/output arity (e.g. TensorRT elementwise-add is
    // 2-in/1-out) -- unlike launch()'s fixed OP_VECTOR_ADD shape. Copying
    // inputs[i % inputs.size()] into every output[i] tolerates any N/M
    // combination without guessing a shape, while still moving real bytes
    // (never fabricating a result) so leak/lifecycle tests stay meaningful.
    for (size_t i = 0; i < outputs.size(); ++i) {
        auto ia = vram_.find(inputs[i % inputs.size()]);
        auto iout = vram_.find(outputs[i]);
        if (ia == vram_.end() || iout == vram_.end()) return false;
        uint64_t bytes = std::min(ia->second.size(), iout->second.size());
        std::memcpy(iout->second.data(), ia->second.data(), bytes);
    }
    return true;
}

GpuTelemetry MockCudaBackend::get_gpu_telemetry(int device_id) {
    GpuTelemetry t;
    if (device_id < 0 || device_id >= device_count_) return t; // available stays false
    std::lock_guard<std::mutex> lk(mutex_);
    t.available = true;
    for (const auto& kv : vram_device_) {
        if (kv.second != device_id) continue;
        auto it = vram_.find(kv.first);
        if (it != vram_.end()) t.vram_used_bytes += it->second.size();
    }
    // vram_total_bytes stays 0, utilization_percent stays -1 -- see header comment.
    return t;
}
