#pragma once
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <sys/types.h> // pid_t (model-resident daemon process, below)
#include <unordered_map>
#include <vector>
#include "accelerator_backend.h"

// Real Backend (WBS 14.4/14.6, design doc §3.2): dlopen()s libcudart.so and
// libcublas.so at runtime -- the CUDA toolkit is NEVER required to build
// this file or node_agent. init() returns false (logged, not fatal) when
// either library is absent, so the exact same node_agent binary runs
// unchanged on a GPU-less machine (harsper-host) and a GPU machine
// (harsper-node) -- the choice of backend is a runtime flag
// (--accelerator-backend=real|mock), not a build-time one.
//
// launch(OP_VECTOR_ADD) does NOT compile a custom .cu kernel (that would
// need nvcc at build time, defeating the point above). Instead it issues a
// real device-to-device cudaMemcpyAsync() followed by a real cuBLAS
// cublasSaxpy() call -- both are genuine GPU kernel executions through a
// standard, already-compiled CUDA Toolkit component, loaded the same
// dlopen/dlsym way.
class RealCudaBackend : public AcceleratorBackend {
public:
    // WBS 15.4: trt_python_path/trt_script_path configure the TensorRT
    // Engine Cache helper (--trt-python-path/--trt-script-path, see
    // docs/architecture/framework-adapters-and-engine-cache.md §3.3 for why
    // this shells out to Python instead of dlopen+vtable -- TensorRT's pip
    // wheels ship no C++ headers). Either empty means register_engine()
    // always fails for a "tensorrt"-framework asset on this machine;
    // VectorAdd/memory/stream/event paths are completely unaffected.
    // WBS E2E-07 (docs/tests/CAT_DOG_E2E_GAP_ANALYSIS.md): pytorch_python_path/
    // pytorch_script_path are the same shape for "pytorch"-framework assets
    // (node_agent/scripts/pytorch_run_once.py) -- independent flags/paths
    // from the trt_* ones, even though in practice both point at the same
    // ml_venv interpreter, so either framework can be made unavailable on a
    // node without affecting the other.
    explicit RealCudaBackend(std::string trt_python_path = "", std::string trt_script_path = "",
                              std::string pytorch_python_path = "", std::string pytorch_script_path = "");
    ~RealCudaBackend() override;

    bool init() override;
    int  device_count() override;

    bool alloc(int device_id, uint64_t bytes, DeviceHandle& out) override;
    void free(DeviceHandle h) override;

    bool memcpy_h2d(DeviceHandle dst, const void* src, uint64_t bytes) override;
    bool memcpy_d2h(void* dst, DeviceHandle src, uint64_t bytes) override;

    bool create_stream(int device_id, StreamHandle& out) override;
    void destroy_stream(StreamHandle s) override;
    bool synchronize_stream(StreamHandle s) override;

    bool launch(StreamHandle s, int opcode, DeviceHandle a, DeviceHandle b,
                DeviceHandle out, uint64_t n) override;

    bool record_event(StreamHandle s, EventHandle& out) override;
    bool synchronize_event(EventHandle e) override;
    void destroy_event(EventHandle e) override;

    bool register_engine(int device_id, const std::string& framework,
                          const std::string& engine_blob, EngineHandle& out) override;
    void release_engine(EngineHandle h) override;
    bool execute_engine(StreamHandle s, EngineHandle engine,
                         const std::vector<DeviceHandle>& inputs,
                         const std::vector<DeviceHandle>& outputs,
                         std::optional<double>* out_gpu_preparation_ms = nullptr) override;

    // WBS 16.2: VRAM via cudaMemGetInfo (already-dlopen'd libcudart, no new
    // library dependency). Utilization needs NVML (libnvidia-ml.so, a
    // separate, best-effort dlopen -- its absence must not fail init() or
    // any other method, same "degrade gracefully" shape as --trt-python-path
    // being optional). device_id is assumed to match NVML's own device
    // index, which holds for this project since nothing here ever sets
    // CUDA_VISIBLE_DEVICES to remap indices.
    GpuTelemetry get_gpu_telemetry(int device_id) override;

private:
    bool ensure_asset_dir();
    // node_agent/scripts/pytorch_run_once.py -> node_agent/scripts/pytorch_daemon.py: derived from
    // pytorch_script_path_ (same directory, sibling script shipped together) rather than a
    // separate CLI flag -- this project's layout never puts them anywhere else, so a new flag
    // would just be unused config surface (Ponytail: avoid speculative config).
    std::string pytorch_daemon_script_path() const;

    std::string trt_python_path_;
    std::string trt_script_path_;
    std::string pytorch_python_path_;
    std::string pytorch_script_path_;
    std::string asset_dir_; // lazily mkdtemp()'d, holds registered engine blobs as files

    // `framework` records which helper execute_engine() must shell out to --
    // set once at register_engine() time from the caller-supplied framework
    // string, never re-derived from the blob's own bytes (same "don't guess"
    // posture as every other asset-identity decision in this project).
    // 2026-11-20 모델 상주(daemon) 모드: is_pytorch인 engine은 register_engine()이 딱 한 번
    // model_load를 수행하는 장기 실행 node_agent/scripts/pytorch_daemon.py 프로세스를 띄워두고
    // execute_engine()마다 그 프로세스에 요청만 보낸다(매 호출마다 새 프로세스+import+model_load를
    // 반복하던 비용, entry 63/65 실측으로 확인된 e2e의 ~85%, 제거). tensorrt engine은
    // daemon_pid<=0로 남아 기존 one-shot run_subprocess_capture() 경로를 그대로 쓴다(두 번째
    // 실사용 사례가 없는 채로 일반화하지 않음, Ponytail).
    struct AssetEntry {
        std::string file_path; int device_id; std::string framework;
        pid_t daemon_pid = -1;       // register_engine()이 fork()한 pytorch_daemon.py의 pid, 없으면 -1
        int daemon_stdin_fd = -1;    // 부모(이 프로세스)가 데몬에 요청을 쓰는 쪽
        int daemon_stdout_fd = -1;   // 부모가 데몬의 응답을 읽는 쪽
        bool daemon_alive = false;   // I/O 실패(EOF/깨진 파이프) 한 번이라도 있으면 false로 고정 -- 재시도 안 함
        double model_load_ms = 0.0;  // 데몬 기동 시 1회 측정(READY 라인) -- ExecuteReply에는 최초 1회만 실어 보냄
        bool model_load_ms_pending = false;
    };
    std::unordered_map<EngineHandle, AssetEntry> assets_;

    void* cudart_lib_ = nullptr;
    void* cublas_lib_ = nullptr;
    // WBS 14.4 Round 5 R5-05 (CRITICAL): a cuBLAS handle is bound to whatever
    // device was CUDA's "current device" at the moment cublasCreate() made
    // it -- cublasSetStream() only changes which stream it enqueues onto,
    // never which device it operates on. A single shared handle (the
    // original design) would silently run every cublasSaxpy() on just
    // whichever device happened to be current during init(), regardless of
    // which GPU the caller's tensors actually live on. One handle per
    // device, each created right after cudaSetDevice(i), is required for
    // correct multi-GPU operation.
    std::vector<void*> cublas_ctx_per_device_; // cublasHandle_t, index == device_id
    int device_count_ = 0;
    bool ready_ = false;

    // WBS 14.4 Round 5 R5-05 (CRITICAL): CUDA's "current device" is per-OS-thread
    // state, but gRPC services RPCs from a thread pool -- a call handled on a
    // thread that last touched a *different* device would silently operate
    // on the wrong GPU unless every entry point restores the right device
    // first. Every handle below remembers which device it belongs to so each
    // method can call cudaSetDevice(device_id) before its real CUDA call.
    // WBS 15.4: `bytes` is new -- execute_engine() needs to know how many
    // bytes to copy D2H/H2D for each input/output DeviceHandle, but (unlike
    // launch(), which always gets an explicit `n` from its caller)
    // AcceleratorBackend::execute_engine()'s signature only takes handles.
    // alloc() already knows the size at cudaMalloc() time, so it's cheapest
    // to remember it here rather than add a parallel size map.
    struct DevicePtr { void* ptr; int device_id; uint64_t bytes; };
    struct DeviceStream { void* stream; int device_id; };
    struct DeviceEvent { void* event; int device_id; };

    // `mutex_` protects only the bookkeeping maps below (brief critical
    // sections: map lookup/insert/erase, never a GPU call or subprocess
    // spawn). 2026-11-20 concurrency fix: it used to also be held across
    // register_engine()/execute_engine()'s multi-second subprocess calls,
    // which serialized EVERY session on the node regardless of which GPU
    // device_id they used (measured: concurrency=1/2/4 all gave the exact
    // same aggregate throughput, with RDMA WRITE/READ timestamps from two
    // concurrent clients landing in perfect lockstep in node_agent.log --
    // direct evidence the lock, not the GPU or the network, was the
    // bottleneck). `device_mutex_[device_id]` (new, below) now serializes
    // only same-device GPU/subprocess work, so two sessions on two
    // different device_ids can run their multi-second Execute calls fully
    // concurrently. AcceleratorSessionManager already unlocks its own
    // mutex_ before calling into this backend for exactly this reason (see
    // its WBS 15.4 Red Team Round 1/Round 2 R1-01/R2-01 comments) -- this
    // change extends that same fix one layer down, into the backend that
    // was still serializing everything by itself.
    std::mutex mutex_;
    std::unordered_map<DeviceHandle, DevicePtr> device_ptrs_;
    std::unordered_map<StreamHandle, DeviceStream> streams_;
    std::unordered_map<EventHandle, DeviceEvent> events_;
    uint64_t next_handle_ = 1;

    // One mutex per GPU device_id (sized to device_count_ in init(), never
    // resized after), held only around the actual device-bound work in
    // register_engine()/execute_engine() (D2H/H2D copies, the validate/
    // execute subprocess). unique_ptr indirection because std::mutex is
    // neither copyable nor movable, so the vector itself can't be grown by
    // assigning/pushing mutex values directly.
    std::vector<std::unique_ptr<std::mutex>> device_mutex_;
    std::mutex& device_lock(int device_id) { return *device_mutex_[static_cast<size_t>(device_id)]; }

    // Function pointers resolved via dlsym -- see .cpp for the exact
    // signatures (cross-checked against harsper-node's real CUDA 13.4 /
    // cuBLAS headers, 2026-10-22).
    struct Api;
    Api* api_ = nullptr;

    // WBS 16.2: optional NVML handle for utilization percent -- null means
    // "not available on this machine", not an error.
    void* nvml_lib_ = nullptr;
    struct NvmlApi;
    NvmlApi* nvml_api_ = nullptr;
};
