#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// Accelerator HAL (WBS 14.4, docs/architecture/remote-gpu-memory-and-data-path.md §3).
// Opaque handles -- never a real pointer crosses this interface's callers
// (AcceleratorSessionManager), let alone a gRPC message.
using DeviceHandle = uint64_t;
using StreamHandle = uint64_t;
using EventHandle  = uint64_t;
using EngineHandle = uint64_t; // WBS 15.4

constexpr DeviceHandle kInvalidDeviceHandle = 0;
constexpr StreamHandle kInvalidStreamHandle = 0;
constexpr EventHandle  kInvalidEventHandle  = 0;
constexpr EngineHandle kInvalidEngineHandle = 0;

// WBS 14.6: this PoC's minimal opaque Execute descriptor (see design doc §6)
// until a Framework Adapter (Phase 15) defines its own opaque_descriptor
// format. OP_VECTOR_ADD: out[i] = a[i] + b[i] for i in [0, n), float32
// elements, descriptor = {int32 opcode; uint64 n;} (12 bytes).
// OP_TRT_ENGINE_EXECUTE (WBS 15.4, docs/architecture/
// framework-adapters-and-engine-cache.md §3.3): runs a previously-registered
// TensorRT engine against this Execute's input/output tensors, descriptor =
// {int32 opcode; char asset_id[...]} (int32 + the asset_id string bytes,
// variable length -- deliberately different shape from OP_VECTOR_ADD's fixed
// 12 bytes so the two can never be confused by length alone).
enum AccelOpcode : int32_t { OP_VECTOR_ADD = 1, OP_TRT_ENGINE_EXECUTE = 2 };

// WBS 16.2 (docs/architecture/accelerator-telemetry-integration.md): per-device
// snapshot, not a delta -- same convention as middleware's RdmaLiveCounters.
// `available=false` means this backend has nothing meaningful to report for
// this device_id (e.g. index out of range) -- callers must check it before
// trusting the other fields, the same way a 0-valued RdmaLiveCounters field
// is ambiguous between "really zero" and "never collected".
struct GpuTelemetry {
    bool available = false;
    uint64_t vram_used_bytes = 0;
    uint64_t vram_total_bytes = 0;   // 0 = not modeled/unknown
    double utilization_percent = -1; // -1 = unavailable
};

// Failure is always a bool return; results come back through out-params --
// the same convention ResourceAllocator::allocate()/DeviceManager::allocate()
// already use everywhere else in this project (see design doc §3).
class AcceleratorBackend {
public:
    virtual ~AcceleratorBackend() = default;

    virtual bool init() = 0;
    virtual int  device_count() = 0;

    virtual bool alloc(int device_id, uint64_t bytes, DeviceHandle& out) = 0;
    virtual void free(DeviceHandle h) = 0;

    virtual bool memcpy_h2d(DeviceHandle dst, const void* src, uint64_t bytes) = 0;
    virtual bool memcpy_d2h(void* dst, DeviceHandle src, uint64_t bytes) = 0;

    // WBS 14.4 Round 5 R5-05 (CRITICAL): a stream belongs to exactly one
    // device for its whole life -- every later call that touches it (or any
    // DeviceHandle allocated against the same device_id) must restore that
    // device as CUDA's thread-local "current device" first (see
    // real_cuda_backend.cpp). The backend needs device_id here to remember
    // that association from the moment the stream is created.
    virtual bool create_stream(int device_id, StreamHandle& out) = 0;
    virtual void destroy_stream(StreamHandle s) = 0;
    virtual bool synchronize_stream(StreamHandle s) = 0;

    // a/b/out are device buffers of n float32 elements each (OP_VECTOR_ADD).
    virtual bool launch(StreamHandle s, int opcode, DeviceHandle a, DeviceHandle b,
                         DeviceHandle out, uint64_t n) = 0;

    virtual bool record_event(StreamHandle s, EventHandle& out) = 0;
    virtual bool synchronize_event(EventHandle e) = 0;
    virtual void destroy_event(EventHandle e) = 0;

    // WBS 15.4/E2E-07: register/release a compiled asset's raw bytes against
    // a specific device, and run it. `framework` (AssetRegisterRequest's own
    // field, e.g. "tensorrt"/"pytorch") tells the backend which execution
    // helper owns this asset -- Execute(OP_TRT_ENGINE_EXECUTE) itself stays
    // framework-agnostic (it only ever looks up an asset_id, WBS 15.4), the
    // backend is what actually dispatches by framework (real_cuda_backend.cpp
    // picks trt_run_once.py vs. node_agent/scripts/pytorch_run_once.py).
    // `inputs`/`outputs` are device buffers already sized to match the
    // engine's binding shapes -- AcceleratorSessionManager is responsible for
    // that size agreement (the engine itself doesn't get re-validated here,
    // same division of responsibility as launch()'s n-vs-tensor-size check
    // living in the session manager, not the backend).
    virtual bool register_engine(int device_id, const std::string& framework,
                                  const std::string& engine_blob, EngineHandle& out) = 0;
    virtual void release_engine(EngineHandle h) = 0;
    // `out_gpu_preparation_ms`(PERF-08 후속): framework="pytorch" 실행에서 model_load_ms를
    // 실제로 측정했을 때만 채운다(nullptr은 "호출자가 관심 없음", *out이 비어있으면 "측정
    // 안 됨" -- 둘 다 fabricate 금지, §11). Mock 백엔드는 이 값을 채우지 않는다(측정할 대상인
    // 실 모델 로드 자체가 없음).
    virtual bool execute_engine(StreamHandle s, EngineHandle engine,
                                 const std::vector<DeviceHandle>& inputs,
                                 const std::vector<DeviceHandle>& outputs,
                                 std::optional<double>* out_gpu_preparation_ms = nullptr) = 0;

    // WBS 16.2: best-effort telemetry for one device -- never fails the
    // caller (always returns a GpuTelemetry; `available` says whether it's
    // meaningful). device_id follows the same indexing as every other
    // method here ([0, device_count())).
    virtual GpuTelemetry get_gpu_telemetry(int device_id) = 0;
};
