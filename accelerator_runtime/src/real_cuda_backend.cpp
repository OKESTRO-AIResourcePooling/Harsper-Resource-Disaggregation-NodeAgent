// WBS 15.4: mkdtemp()/rmdir() (below, TensorRT asset scratch dir) are POSIX
// extensions glibc only declares with _DEFAULT_SOURCE -- must be defined
// before any system header pulls in <features.h>, including transitively
// via real_cuda_backend.h.
#define _DEFAULT_SOURCE
#include "real_cuda_backend.h"
#include "log.h"
#include <dlfcn.h>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <unistd.h>
#include <sys/wait.h>

// Minimal CUDA Runtime / cuBLAS ABI needed here, cross-checked against the
// real headers on harsper-node (2026-10-22):
//   /usr/local/cuda-13.4/include/{driver_types.h,cuda_runtime_api.h}
//   /usr/local/cuda-13.4/include/{cublas_api.h,cublas_v2.h}
// cudaStream_t/cudaEvent_t/cublasHandle_t are all opaque pointers
// (struct CUstream_st*/struct CUevent_st*/struct cublasContext*), so `void*`
// is binary-compatible for every handle type below -- no struct layout risk
// (unlike cudaDeviceProp in cuda_compat/, which IS layout-sensitive).
namespace {
using cudaError_t = int;
constexpr cudaError_t kCudaSuccess = 0;
enum CudaMemcpyKind { kH2D = 1, kD2H = 2, kD2D = 3 };
using cublasStatus_t = int;
constexpr cublasStatus_t kCublasSuccess = 0;

using fn_cudaGetDeviceCount   = cudaError_t(*)(int*);
using fn_cudaSetDevice        = cudaError_t(*)(int);
using fn_cudaMalloc           = cudaError_t(*)(void**, size_t);
using fn_cudaFree             = cudaError_t(*)(void*);
using fn_cudaMemcpy           = cudaError_t(*)(void*, const void*, size_t, int);
using fn_cudaMemcpyAsync      = cudaError_t(*)(void*, const void*, size_t, int, void*);
using fn_cudaStreamCreate     = cudaError_t(*)(void**);
using fn_cudaStreamDestroy    = cudaError_t(*)(void*);
using fn_cudaStreamSynchronize= cudaError_t(*)(void*);
using fn_cudaEventCreate      = cudaError_t(*)(void**);
using fn_cudaEventRecord      = cudaError_t(*)(void*, void*);
using fn_cudaEventSynchronize = cudaError_t(*)(void*);
using fn_cudaEventDestroy     = cudaError_t(*)(void*);
using fn_cudaMemGetInfo       = cudaError_t(*)(size_t*, size_t*); // WBS 16.2, acts on the current device

using fn_cublasCreate    = cublasStatus_t(*)(void**);
using fn_cublasDestroy   = cublasStatus_t(*)(void*);
using fn_cublasSetStream = cublasStatus_t(*)(void*, void*);
using fn_cublasSaxpy     = cublasStatus_t(*)(void*, int, const float*, const float*, int, float*, int);
} // namespace

struct RealCudaBackend::Api {
    fn_cudaGetDeviceCount    cudaGetDeviceCount    = nullptr;
    fn_cudaSetDevice         cudaSetDevice         = nullptr;
    fn_cudaMalloc            cudaMalloc            = nullptr;
    fn_cudaFree              cudaFree              = nullptr;
    fn_cudaMemcpy            cudaMemcpy            = nullptr;
    fn_cudaMemcpyAsync       cudaMemcpyAsync       = nullptr;
    fn_cudaStreamCreate      cudaStreamCreate      = nullptr;
    fn_cudaStreamDestroy     cudaStreamDestroy     = nullptr;
    fn_cudaStreamSynchronize cudaStreamSynchronize = nullptr;
    fn_cudaEventCreate       cudaEventCreate       = nullptr;
    fn_cudaEventRecord       cudaEventRecord       = nullptr;
    fn_cudaEventSynchronize  cudaEventSynchronize  = nullptr;
    fn_cudaEventDestroy      cudaEventDestroy      = nullptr;
    fn_cudaMemGetInfo       cudaMemGetInfo        = nullptr;
    fn_cublasCreate    cublasCreate    = nullptr;
    fn_cublasDestroy   cublasDestroy   = nullptr;
    fn_cublasSetStream cublasSetStream = nullptr;
    fn_cublasSaxpy     cublasSaxpy     = nullptr;
};

// WBS 16.2: NVML (libnvidia-ml.so.1, SONAME confirmed via `ldconfig -p` on
// harsper-node) ABI for utilization percent -- optional, separate from the
// Api above which is required for everything else this backend does.
// nvmlDevice_t is an opaque pointer (struct nvmlDevice_st*), same
// binary-compatible-as-void* reasoning as cudaStream_t/cublasHandle_t above.
// nvmlReturn_t is a plain enum/int, NVML_SUCCESS == 0.
namespace {
using nvmlReturn_t = int;
constexpr nvmlReturn_t kNvmlSuccess = 0;
struct NvmlUtilization { unsigned int gpu; unsigned int memory; };

using fn_nvmlInit                     = nvmlReturn_t(*)();
using fn_nvmlShutdown                 = nvmlReturn_t(*)();
using fn_nvmlDeviceGetHandleByIndex   = nvmlReturn_t(*)(unsigned int, void**);
using fn_nvmlDeviceGetUtilizationRates= nvmlReturn_t(*)(void*, NvmlUtilization*);
} // namespace

struct RealCudaBackend::NvmlApi {
    fn_nvmlInit                      nvmlInit                      = nullptr;
    fn_nvmlShutdown                  nvmlShutdown                  = nullptr;
    fn_nvmlDeviceGetHandleByIndex    nvmlDeviceGetHandleByIndex    = nullptr;
    fn_nvmlDeviceGetUtilizationRates nvmlDeviceGetUtilizationRates = nullptr;
};

namespace {
template <typename Fn>
bool load_sym(void* lib, const char* name, Fn& out) {
    out = reinterpret_cast<Fn>(dlsym(lib, name));
    if (!out) LOG_ERROR("RealCudaBackend", "dlsym(" << name << ") failed: " << dlerror());
    return out != nullptr;
}

// WBS 15.4: runs argv[0] with argv[1:] via fork+execvp (never system()/a
// shell), capturing its stdout. No engine bytes or file paths are ever
// interpolated into a shell command line -- this is the one place this
// project spawns an external process, and it does so without any shell
// parsing step to exploit. Returns the child's exit code, or -1 if
// fork/exec itself failed.
int run_subprocess_capture(const std::vector<std::string>& argv, std::string& out_stdout) {
    int out_pipe[2];
    if (pipe(out_pipe) != 0) {
        LOG_ERROR("RealCudaBackend", "pipe() failed: " << strerror(errno));
        return -1;
    }
    pid_t pid = fork();
    if (pid < 0) {
        LOG_ERROR("RealCudaBackend", "fork() failed: " << strerror(errno));
        close(out_pipe[0]); close(out_pipe[1]);
        return -1;
    }
    if (pid == 0) {
        close(out_pipe[0]);
        dup2(out_pipe[1], STDOUT_FILENO);
        close(out_pipe[1]);
        std::vector<char*> cargv;
        cargv.reserve(argv.size() + 1);
        for (auto& s : argv) cargv.push_back(const_cast<char*>(s.c_str()));
        cargv.push_back(nullptr);
        execvp(cargv[0], cargv.data());
        _exit(127); // execvp failed (e.g. interpreter not found)
    }
    close(out_pipe[1]);
    out_stdout.clear();
    char buf[65536];
    ssize_t n;
    while ((n = read(out_pipe[0], buf, sizeof(buf))) > 0) out_stdout.append(buf, static_cast<size_t>(n));
    close(out_pipe[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status)) return -1;
    return WEXITSTATUS(status);
}

// 2026-11-20 모델 상주(daemon) 모드: run_subprocess_capture()와 달리 waitpid()하지 않고 stdin/
// stdout 파이프를 열어둔 채 리턴한다 -- register_engine()이 한 번 호출해 pytorch_daemon.py를
// 띄우고, execute_engine()이 release_engine()까지 반복해서 이 파이프로 요청/응답을 주고받는다.
// fork+exec만, run_subprocess_capture()와 동일한 이유로 shell을 거치지 않는다.
bool spawn_daemon(const std::vector<std::string>& argv, pid_t& out_pid, int& out_stdin_fd, int& out_stdout_fd) {
    int in_pipe[2], out_pipe[2];
    if (pipe(in_pipe) != 0) {
        LOG_ERROR("RealCudaBackend", "spawn_daemon: pipe() failed: " << strerror(errno));
        return false;
    }
    if (pipe(out_pipe) != 0) {
        LOG_ERROR("RealCudaBackend", "spawn_daemon: pipe() failed: " << strerror(errno));
        close(in_pipe[0]); close(in_pipe[1]);
        return false;
    }
    pid_t pid = fork();
    if (pid < 0) {
        LOG_ERROR("RealCudaBackend", "spawn_daemon: fork() failed: " << strerror(errno));
        close(in_pipe[0]); close(in_pipe[1]); close(out_pipe[0]); close(out_pipe[1]);
        return false;
    }
    if (pid == 0) {
        dup2(in_pipe[0], STDIN_FILENO);
        dup2(out_pipe[1], STDOUT_FILENO);
        close(in_pipe[0]); close(in_pipe[1]); close(out_pipe[0]); close(out_pipe[1]);
        std::vector<char*> cargv;
        cargv.reserve(argv.size() + 1);
        for (auto& s : argv) cargv.push_back(const_cast<char*>(s.c_str()));
        cargv.push_back(nullptr);
        execvp(cargv[0], cargv.data());
        _exit(127);
    }
    close(in_pipe[0]); close(out_pipe[1]);
    out_pid = pid;
    out_stdin_fd = in_pipe[1];
    out_stdout_fd = out_pipe[0];
    return true;
}

bool write_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, data + off, len - off);
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

// 한 줄(개행 제외)을 읽는다. 1바이트씩 읽는 이유: 응답 헤더 줄 바로 뒤에 개행 없는 raw 출력
// 바이트가 바로 이어붙기 때문에(pytorch_daemon.py 프로토콜), 버퍼링된 줄 읽기로 그 바이트까지
// 미리 읽어버리면 프레이밍이 깨진다 -- 응답 헤더가 짧아(수십 바이트) 성능 영향은 없다.
bool read_line(int fd, std::string& out_line) {
    out_line.clear();
    char c;
    while (true) {
        ssize_t n = read(fd, &c, 1);
        if (n <= 0) return !out_line.empty();
        if (c == '\n') return true;
        out_line.push_back(c);
    }
}

bool read_exact(int fd, std::string& out, size_t len) {
    out.resize(len);
    size_t off = 0;
    while (off < len) {
        ssize_t n = read(fd, &out[off], len - off);
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

// stdin을 닫아 데몬의 `for line in sys.stdin` 루프가 EOF로 스스로 끝내게 하고(정상 경로), 짧게
// 기다렸다가도 안 끝나면 SIGTERM으로 정리한다(비정상/멈춘 경우의 backstop). release_engine()과
// 소멸자 양쪽에서 재사용.
void kill_daemon(pid_t pid, int stdin_fd, int stdout_fd) {
    if (pid <= 0) return;
    if (stdin_fd >= 0) close(stdin_fd);
    int status;
    bool exited = false;
    for (int i = 0; i < 20 && !exited; ++i) { // 최대 ~1s 대기
        pid_t r = waitpid(pid, &status, WNOHANG);
        if (r == pid) exited = true;
        else usleep(50000);
    }
    if (!exited) {
        kill(pid, SIGTERM);
        waitpid(pid, &status, 0);
    }
    if (stdout_fd >= 0) close(stdout_fd);
}
} // namespace

RealCudaBackend::RealCudaBackend(std::string trt_python_path, std::string trt_script_path,
                                  std::string pytorch_python_path, std::string pytorch_script_path)
    : trt_python_path_(std::move(trt_python_path)), trt_script_path_(std::move(trt_script_path)),
      pytorch_python_path_(std::move(pytorch_python_path)), pytorch_script_path_(std::move(pytorch_script_path)) {}

bool RealCudaBackend::ensure_asset_dir() {
    if (!asset_dir_.empty()) return true;
    char tmpl[] = "/tmp/node_agent_trt_assets_XXXXXX";
    char* d = mkdtemp(tmpl);
    if (!d) {
        LOG_ERROR("RealCudaBackend", "mkdtemp() failed for TRT asset dir: " << strerror(errno));
        return false;
    }
    asset_dir_ = d;
    return true;
}

std::string RealCudaBackend::pytorch_daemon_script_path() const {
    std::string p = pytorch_script_path_;
    const std::string old_name = "pytorch_run_once.py";
    size_t pos = p.rfind(old_name);
    if (pos != std::string::npos) return p.substr(0, pos) + "pytorch_daemon.py";
    return p; // 예상 못 한 경로 모양 -- 더 추측하지 않고 그대로 반환해 spawn이 명확히 실패하게 함
}

RealCudaBackend::~RealCudaBackend() {
    if (api_ && api_->cublasDestroy) {
        for (size_t i = 0; i < cublas_ctx_per_device_.size(); ++i) {
            if (!cublas_ctx_per_device_[i]) continue;
            if (api_->cudaSetDevice) api_->cudaSetDevice(static_cast<int>(i));
            api_->cublasDestroy(cublas_ctx_per_device_[i]);
        }
    }
    if (cublas_lib_) dlclose(cublas_lib_);
    if (cudart_lib_) dlclose(cudart_lib_);
    delete api_;

    if (nvml_api_ && nvml_api_->nvmlShutdown) nvml_api_->nvmlShutdown();
    delete nvml_api_;
    if (nvml_lib_) dlclose(nvml_lib_);

    // 2026-11-20 모델 상주(daemon) 모드: 아직 release_engine()을 거치지 않은 asset이 있다면 그
    // pytorch_daemon.py 프로세스가 좀비로 남지 않도록 소멸자에서도 정리한다.
    for (auto& kv : assets_) {
        if (kv.second.daemon_pid > 0) kill_daemon(kv.second.daemon_pid, kv.second.daemon_stdin_fd, kv.second.daemon_stdout_fd);
    }
    if (!asset_dir_.empty()) {
        for (auto& kv : assets_) std::remove(kv.second.file_path.c_str());
        ::rmdir(asset_dir_.c_str());
    }
}

bool RealCudaBackend::init() {
    cudart_lib_ = dlopen("libcudart.so", RTLD_NOW | RTLD_GLOBAL);
    if (!cudart_lib_) {
        LOG_ERROR("RealCudaBackend", "dlopen(libcudart.so) failed: " << dlerror()
                  << " -- Real backend unavailable on this machine, use --accelerator-backend=mock");
        return false;
    }
    cublas_lib_ = dlopen("libcublas.so", RTLD_NOW | RTLD_GLOBAL);
    if (!cublas_lib_) {
        LOG_ERROR("RealCudaBackend", "dlopen(libcublas.so) failed: " << dlerror());
        dlclose(cudart_lib_); cudart_lib_ = nullptr;
        return false;
    }

    api_ = new Api();
    bool ok = true;
    ok &= load_sym(cudart_lib_, "cudaGetDeviceCount", api_->cudaGetDeviceCount);
    ok &= load_sym(cudart_lib_, "cudaSetDevice", api_->cudaSetDevice);
    ok &= load_sym(cudart_lib_, "cudaMalloc", api_->cudaMalloc);
    ok &= load_sym(cudart_lib_, "cudaFree", api_->cudaFree);
    ok &= load_sym(cudart_lib_, "cudaMemcpy", api_->cudaMemcpy);
    ok &= load_sym(cudart_lib_, "cudaMemcpyAsync", api_->cudaMemcpyAsync);
    ok &= load_sym(cudart_lib_, "cudaStreamCreate", api_->cudaStreamCreate);
    ok &= load_sym(cudart_lib_, "cudaStreamDestroy", api_->cudaStreamDestroy);
    ok &= load_sym(cudart_lib_, "cudaStreamSynchronize", api_->cudaStreamSynchronize);
    ok &= load_sym(cudart_lib_, "cudaEventCreate", api_->cudaEventCreate);
    ok &= load_sym(cudart_lib_, "cudaEventRecord", api_->cudaEventRecord);
    ok &= load_sym(cudart_lib_, "cudaEventSynchronize", api_->cudaEventSynchronize);
    ok &= load_sym(cudart_lib_, "cudaEventDestroy", api_->cudaEventDestroy);
    ok &= load_sym(cudart_lib_, "cudaMemGetInfo", api_->cudaMemGetInfo);
    ok &= load_sym(cublas_lib_, "cublasCreate_v2", api_->cublasCreate);
    ok &= load_sym(cublas_lib_, "cublasDestroy_v2", api_->cublasDestroy);
    ok &= load_sym(cublas_lib_, "cublasSetStream_v2", api_->cublasSetStream);
    ok &= load_sym(cublas_lib_, "cublasSaxpy_v2", api_->cublasSaxpy);
    if (!ok) { LOG_ERROR("RealCudaBackend", "one or more required symbols missing"); return false; }

    if (api_->cudaGetDeviceCount(&device_count_) != kCudaSuccess || device_count_ <= 0) {
        LOG_ERROR("RealCudaBackend", "cudaGetDeviceCount failed or returned 0 devices");
        return false;
    }
    // One cuBLAS handle per device, each created right after cudaSetDevice()
    // selects that device -- see header comment on cublas_ctx_per_device_
    // for why a single shared handle is wrong for multi-GPU.
    cublas_ctx_per_device_.assign(static_cast<size_t>(device_count_), nullptr);
    device_mutex_.clear();
    for (int i = 0; i < device_count_; ++i) device_mutex_.push_back(std::make_unique<std::mutex>());
    for (int i = 0; i < device_count_; ++i) {
        if (api_->cudaSetDevice(i) != kCudaSuccess) {
            LOG_ERROR("RealCudaBackend", "cudaSetDevice(" << i << ") failed during init");
            return false;
        }
        if (api_->cublasCreate(&cublas_ctx_per_device_[i]) != kCublasSuccess) {
            LOG_ERROR("RealCudaBackend", "cublasCreate failed for device " << i);
            return false;
        }
    }
    ready_ = true;
    LOG_INFO("RealCudaBackend", "initialized, device_count=" << device_count_);

    // WBS 16.2: NVML for utilization% -- best-effort only. Its absence (or
    // any symbol missing) just means get_gpu_telemetry() reports
    // utilization_percent=-1 forever on this machine; it must never fail
    // init() or touch `ready_`.
    void* nvml_lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!nvml_lib) {
        LOG_WARN("RealCudaBackend", "dlopen(libnvidia-ml.so.1) failed: " << dlerror()
                 << " -- GPU utilization% telemetry unavailable, VRAM telemetry still works");
        return true;
    }
    auto* nvml_api = new NvmlApi();
    bool nvml_ok = true;
    nvml_ok &= load_sym(nvml_lib, "nvmlInit_v2", nvml_api->nvmlInit);
    nvml_ok &= load_sym(nvml_lib, "nvmlShutdown", nvml_api->nvmlShutdown);
    nvml_ok &= load_sym(nvml_lib, "nvmlDeviceGetHandleByIndex_v2", nvml_api->nvmlDeviceGetHandleByIndex);
    nvml_ok &= load_sym(nvml_lib, "nvmlDeviceGetUtilizationRates", nvml_api->nvmlDeviceGetUtilizationRates);
    if (!nvml_ok || nvml_api->nvmlInit() != kNvmlSuccess) {
        LOG_WARN("RealCudaBackend", "NVML symbol/init failure -- GPU utilization% telemetry unavailable");
        delete nvml_api;
        dlclose(nvml_lib);
        return true;
    }
    nvml_lib_ = nvml_lib;
    nvml_api_ = nvml_api;
    LOG_INFO("RealCudaBackend", "NVML initialized -- GPU utilization% telemetry available");
    return true;
}

int RealCudaBackend::device_count() { return ready_ ? device_count_ : 0; }

bool RealCudaBackend::alloc(int device_id, uint64_t bytes, DeviceHandle& out) {
    if (!ready_ || device_id < 0 || device_id >= device_count_) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    if (api_->cudaSetDevice(device_id) != kCudaSuccess) return false;
    void* ptr = nullptr;
    if (api_->cudaMalloc(&ptr, bytes) != kCudaSuccess) return false;
    DeviceHandle h = next_handle_++;
    device_ptrs_[h] = DevicePtr{ptr, device_id, bytes};
    return out = h, true;
}

void RealCudaBackend::free(DeviceHandle h) {
    if (!ready_) return;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = device_ptrs_.find(h);
    if (it == device_ptrs_.end()) return;
    api_->cudaSetDevice(it->second.device_id);
    api_->cudaFree(it->second.ptr);
    device_ptrs_.erase(it);
}

bool RealCudaBackend::memcpy_h2d(DeviceHandle dst, const void* src, uint64_t bytes) {
    if (!ready_) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = device_ptrs_.find(dst);
    if (it == device_ptrs_.end()) return false;
    if (api_->cudaSetDevice(it->second.device_id) != kCudaSuccess) return false;
    return api_->cudaMemcpy(it->second.ptr, src, bytes, kH2D) == kCudaSuccess;
}

bool RealCudaBackend::memcpy_d2h(void* dst, DeviceHandle src, uint64_t bytes) {
    if (!ready_) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = device_ptrs_.find(src);
    if (it == device_ptrs_.end()) return false;
    if (api_->cudaSetDevice(it->second.device_id) != kCudaSuccess) return false;
    return api_->cudaMemcpy(dst, it->second.ptr, bytes, kD2H) == kCudaSuccess;
}

bool RealCudaBackend::create_stream(int device_id, StreamHandle& out) {
    // WBS 14.4 Round 3 R3-01 (CRITICAL): this was the one method with no
    // ready_ guard AND no prior map lookup to accidentally shield it --
    // calling SessionCreate() against a backend whose init() had failed
    // (e.g. no GPU/CUDA toolkit on this machine) dereferenced a null `api_`
    // and segfaulted the entire node_agent process (confirmed via kernel
    // log: "segfault at 30" -- offset 0x30 into a null vtable/struct is the
    // classic signature). Every other method below either already had this
    // guard (alloc()) or happened to be shielded by a map lookup that could
    // only ever find something if init() had succeeded -- this guard is now
    // added everywhere regardless, so safety never again depends on which
    // code path happens to run first.
    if (!ready_ || device_id < 0 || device_id >= device_count_) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    if (api_->cudaSetDevice(device_id) != kCudaSuccess) return false;
    void* s = nullptr;
    if (api_->cudaStreamCreate(&s) != kCudaSuccess) return false;
    StreamHandle h = next_handle_++;
    streams_[h] = DeviceStream{s, device_id};
    return out = h, true;
}

void RealCudaBackend::destroy_stream(StreamHandle s) {
    if (!ready_) return;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = streams_.find(s);
    if (it == streams_.end()) return;
    api_->cudaSetDevice(it->second.device_id);
    api_->cudaStreamDestroy(it->second.stream);
    streams_.erase(it);
}

bool RealCudaBackend::synchronize_stream(StreamHandle s) {
    if (!ready_) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = streams_.find(s);
    if (it == streams_.end()) return false;
    if (api_->cudaSetDevice(it->second.device_id) != kCudaSuccess) return false;
    return api_->cudaStreamSynchronize(it->second.stream) == kCudaSuccess;
}

bool RealCudaBackend::launch(StreamHandle s, int opcode, DeviceHandle a, DeviceHandle b,
                              DeviceHandle out, uint64_t n) {
    if (!ready_ || opcode != OP_VECTOR_ADD) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    auto is = streams_.find(s);
    auto ia = device_ptrs_.find(a), ib = device_ptrs_.find(b), iout = device_ptrs_.find(out);
    if (is == streams_.end() || ia == device_ptrs_.end() || ib == device_ptrs_.end() || iout == device_ptrs_.end())
        return false;
    int device_id = is->second.device_id;
    // WBS 14.4 Round 5 R5-05 (CRITICAL): all four handles must agree on which
    // device they live on -- launching with mismatched devices would again
    // silently touch the wrong GPU's memory from whichever device ends up
    // "current". AcceleratorSessionManager never mixes tensors across
    // sessions/devices today, but this backend must not just trust that.
    if (ia->second.device_id != device_id || ib->second.device_id != device_id ||
        iout->second.device_id != device_id) {
        LOG_ERROR("RealCudaBackend", "launch() refused: stream/tensor device_id mismatch");
        return false;
    }
    if (api_->cudaSetDevice(device_id) != kCudaSuccess) return false;
    void* stream = is->second.stream;
    void* cublas_ctx = cublas_ctx_per_device_[static_cast<size_t>(device_id)];
    // out = b (device-to-device copy, a real async GPU memcpy), then
    // out = 1*a + out via cuBLAS Saxpy (a real GPU kernel launch) -- see
    // header comment for why this avoids needing an nvcc-compiled kernel.
    uint64_t bytes = n * sizeof(float);
    if (api_->cudaMemcpyAsync(iout->second.ptr, ib->second.ptr, bytes, kD2D, stream) != kCudaSuccess) return false;
    if (api_->cublasSetStream(cublas_ctx, stream) != kCublasSuccess) return false;
    const float one = 1.0f;
    return api_->cublasSaxpy(cublas_ctx, static_cast<int>(n), &one,
                              reinterpret_cast<const float*>(ia->second.ptr), 1,
                              reinterpret_cast<float*>(iout->second.ptr), 1) == kCublasSuccess;
}

bool RealCudaBackend::record_event(StreamHandle s, EventHandle& out) {
    if (!ready_) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    auto is = streams_.find(s);
    if (is == streams_.end()) return false;
    int device_id = is->second.device_id;
    if (api_->cudaSetDevice(device_id) != kCudaSuccess) return false;
    void* e = nullptr;
    if (api_->cudaEventCreate(&e) != kCudaSuccess) return false;
    if (api_->cudaEventRecord(e, is->second.stream) != kCudaSuccess) { api_->cudaEventDestroy(e); return false; }
    EventHandle h = next_handle_++;
    events_[h] = DeviceEvent{e, device_id};
    return out = h, true;
}

bool RealCudaBackend::synchronize_event(EventHandle e) {
    if (!ready_) return false;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = events_.find(e);
    if (it == events_.end()) return false;
    if (api_->cudaSetDevice(it->second.device_id) != kCudaSuccess) return false;
    return api_->cudaEventSynchronize(it->second.event) == kCudaSuccess;
}

void RealCudaBackend::destroy_event(EventHandle e) {
    if (!ready_) return;
    std::lock_guard<std::mutex> lk(mutex_);
    auto it = events_.find(e);
    if (it == events_.end()) return;
    api_->cudaSetDevice(it->second.device_id);
    api_->cudaEventDestroy(it->second.event);
    events_.erase(it);
}

namespace {
// AssetEntry.framework는 "carried through unvalidated -- purely informational" 컨벤션
// (AssetRegister 코드 주석 참고) -- Object Detection & Localization 테스트(2026-11-03)에서
// "pytorch:N,C,H,W" 접미사로 확장해 Cat/Dog 분류기와 다른 입력 shape(예: 320x320)를
// pytorch_run_once.py에 전달한다. 접미사가 없으면("pytorch" 그대로) out_shape_csv를 비워두고,
// 호출자는 그걸 "기존 기본 입력 shape(1,3,224,224) 그대로 써라"로 해석한다(완전 하위호환).
bool parse_pytorch_framework(const std::string& framework, std::string* out_shape_csv) {
    const std::string prefix = "pytorch";
    if (framework.rfind(prefix, 0) != 0) return false;
    if (framework.size() > prefix.size() && framework[prefix.size()] == ':') {
        *out_shape_csv = framework.substr(prefix.size() + 1);
    } else {
        out_shape_csv->clear();
    }
    return true;
}
} // namespace

bool RealCudaBackend::register_engine(int device_id, const std::string& framework,
                                       const std::string& engine_blob, EngineHandle& out) {
    if (!ready_ || device_id < 0 || device_id >= device_count_) return false;
    // WBS E2E-07 (docs/tests/CAT_DOG_E2E_GAP_ANALYSIS.md): "pytorch"(및 "pytorch:N,C,H,W")가
    // 새 helper를 고르고; 그 외(기존 tensorrt_adapter.py가 보내는 "tensorrt" 포함, WBS 15.4)는
    // 원래 trt_* path를 그대로 쓴다 -- 이 프로젝트가 `node_id`/다른 additive 필드에서 이미 쓰는
    // 동일한 하위호환 기본값 관례(알 수 없으면 -> 기존 동작으로 폴백, 하드 에러 아님).
    std::string shape_csv;
    bool is_pytorch = parse_pytorch_framework(framework, &shape_csv);
    const std::string& python_path = is_pytorch ? pytorch_python_path_ : trt_python_path_;
    const std::string& script_path = is_pytorch ? pytorch_script_path_ : trt_script_path_;
    const char* ext = is_pytorch ? ".pt" : ".trt";
    if (python_path.empty() || script_path.empty()) {
        LOG_ERROR("RealCudaBackend", "register_engine: no execution helper configured for framework='"
                  << framework << "' on this node (see --trt-python-path/--trt-script-path or "
                  "--pytorch-python-path/--pytorch-script-path)");
        return false;
    }
    EngineHandle h;
    std::string path;
    {
        // Bookkeeping only: mkdtemp (once) + handle allocation. The file
        // write and validate-subprocess below used to run under this same
        // lock -- see the `mutex_` comment in real_cuda_backend.h for why
        // that serialized every session on the node regardless of device_id.
        std::lock_guard<std::mutex> lk(mutex_);
        if (!ensure_asset_dir()) return false;
        h = next_handle_++;
        path = asset_dir_ + "/asset_" + std::to_string(h) + ext;
    }
    {
        std::ofstream f(path, std::ios::binary);
        if (!f) {
            LOG_ERROR("RealCudaBackend", "register_engine: failed to open " << path << " for writing");
            return false;
        }
        f.write(engine_blob.data(), static_cast<std::streamsize>(engine_blob.size()));
    }

    pid_t daemon_pid = -1;
    int daemon_stdin_fd = -1, daemon_stdout_fd = -1;
    double model_load_ms = 0.0;
    bool model_load_ms_pending = false;

    if (is_pytorch) {
        // 2026-11-20 모델 상주(daemon) 모드: pytorch_run_once.py --validate 한 번 돌리고 버리던
        // 프로세스를, model_load를 한 번만 하고 release_engine()까지 계속 살아있는
        // pytorch_daemon.py로 교체 -- 그 기동 과정 자체가 기존 validate(load+dummy forward+finite
        // 체크)와 동일한 fail-fast를 수행하므로 별도 validate 단계가 더 필요 없다.
        std::vector<std::string> daemon_argv{python_path, pytorch_daemon_script_path(), path};
        if (!shape_csv.empty()) {
            daemon_argv.push_back("--input-shape");
            daemon_argv.push_back(shape_csv);
        }
        bool ok;
        pid_t pid = -1; int in_fd = -1, out_fd = -1;
        {
            std::lock_guard<std::mutex> dev_lk(device_lock(device_id));
            ok = spawn_daemon(daemon_argv, pid, in_fd, out_fd);
            if (ok) {
                std::string ready_line;
                if (!read_line(out_fd, ready_line) || ready_line.rfind("READY", 0) != 0) {
                    LOG_ERROR("RealCudaBackend", "register_engine: pytorch daemon failed to become ready ("
                              << ready_line << ") for " << path);
                    kill_daemon(pid, in_fd, out_fd);
                    ok = false;
                } else {
                    try { model_load_ms = std::stod(ready_line.substr(6)); } catch (...) { model_load_ms = 0.0; }
                }
            }
        }
        if (!ok) {
            std::remove(path.c_str());
            return false;
        }
        daemon_pid = pid; daemon_stdin_fd = in_fd; daemon_stdout_fd = out_fd;
        model_load_ms_pending = true;
    } else {
        // tensorrt: 기존 one-shot validate 경로 그대로(두 번째 실사용 사례가 생기기 전까지 daemon
        // 모드로 일반화하지 않음, Ponytail).
        std::string stdout_unused;
        std::vector<std::string> validate_argv{python_path, script_path, "--validate", path};
        int rc;
        {
            std::lock_guard<std::mutex> dev_lk(device_lock(device_id));
            rc = run_subprocess_capture(validate_argv, stdout_unused);
        }
        if (rc != 0) {
            LOG_ERROR("RealCudaBackend", "register_engine: validation failed (exit=" << rc << ") for " << path);
            std::remove(path.c_str());
            return false;
        }
    }

    {
        std::lock_guard<std::mutex> lk(mutex_);
        AssetEntry entry{path, device_id, framework};
        entry.daemon_pid = daemon_pid;
        entry.daemon_stdin_fd = daemon_stdin_fd;
        entry.daemon_stdout_fd = daemon_stdout_fd;
        entry.daemon_alive = (daemon_pid > 0);
        entry.model_load_ms = model_load_ms;
        entry.model_load_ms_pending = model_load_ms_pending;
        assets_[h] = std::move(entry);
    }
    out = h;
    return true;
}

void RealCudaBackend::release_engine(EngineHandle h) {
    if (!ready_) return;
    pid_t daemon_pid; int daemon_stdin_fd, daemon_stdout_fd; std::string file_path;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        auto it = assets_.find(h);
        if (it == assets_.end()) return;
        daemon_pid = it->second.daemon_pid;
        daemon_stdin_fd = it->second.daemon_stdin_fd;
        daemon_stdout_fd = it->second.daemon_stdout_fd;
        file_path = it->second.file_path;
        assets_.erase(it);
    }
    // 2026-11-20 모델 상주(daemon) 모드: 데몬 종료(kill_daemon의 EOF+waitpid, 최대 ~1s)는 다른
    // device_id의 execute_engine()을 막지 않는다 -- CUDA 호출이 아니라 프로세스 정리이므로
    // device_lock 밖에서 수행.
    if (daemon_pid > 0) kill_daemon(daemon_pid, daemon_stdin_fd, daemon_stdout_fd);
    std::remove(file_path.c_str());
}

bool RealCudaBackend::execute_engine(StreamHandle s, EngineHandle engine,
                                      const std::vector<DeviceHandle>& inputs,
                                      const std::vector<DeviceHandle>& outputs,
                                      std::optional<double>* out_gpu_preparation_ms) {
    if (!ready_ || inputs.empty() || outputs.empty()) return false;

    int device_id;
    void* stream_ptr;
    std::string file_path, framework;
    int daemon_stdin_fd = -1, daemon_stdout_fd = -1; bool daemon_alive = false;
    bool report_model_load_once = false; double cached_model_load_ms = 0.0;
    struct PtrInfo { void* ptr; uint64_t bytes; };
    std::vector<PtrInfo> in_info, out_info;
    {
        // Bookkeeping only (see the `mutex_` comment in real_cuda_backend.h):
        // copy out every plain value this call needs, then release the lock
        // before the slow device-bound work below. in_info/out_info hold
        // plain {ptr,bytes} copies rather than pointers into device_ptrs_,
        // so nothing here can dangle if a concurrent alloc()/free() on a
        // DIFFERENT handle touches that map while this call runs unlocked.
        std::lock_guard<std::mutex> lk(mutex_);
        auto is = streams_.find(s);
        auto ia_asset = assets_.find(engine);
        if (is == streams_.end() || ia_asset == assets_.end()) return false;
        device_id = is->second.device_id;
        if (ia_asset->second.device_id != device_id) {
            LOG_ERROR("RealCudaBackend", "execute_engine() refused: stream/asset device_id mismatch");
            return false;
        }
        stream_ptr = is->second.stream;
        file_path = ia_asset->second.file_path;
        framework = ia_asset->second.framework;
        daemon_stdin_fd = ia_asset->second.daemon_stdin_fd;
        daemon_stdout_fd = ia_asset->second.daemon_stdout_fd;
        daemon_alive = ia_asset->second.daemon_alive;
        if (ia_asset->second.model_load_ms_pending) {
            // 2026-11-20 모델 상주(daemon) 모드: register_engine() 때 1회 측정된 model_load_ms를
            // 이 asset의 "첫" Execute 호출에만 실어 보낸다(§11 "측정되지 않은 값에 0을 넣지
            // 않는다" -- 두 번째 호출부터는 실제로 model load가 일어나지 않으므로 null이 맞다).
            report_model_load_once = true;
            cached_model_load_ms = ia_asset->second.model_load_ms;
            ia_asset->second.model_load_ms_pending = false;
        }

        for (auto h : inputs) {
            auto it = device_ptrs_.find(h);
            if (it == device_ptrs_.end() || it->second.device_id != device_id) return false;
            in_info.push_back({it->second.ptr, it->second.bytes});
        }
        for (auto h : outputs) {
            auto it = device_ptrs_.find(h);
            if (it == device_ptrs_.end() || it->second.device_id != device_id) return false;
            out_info.push_back({it->second.ptr, it->second.bytes});
        }
    }

    // Everything below is serialized only against other register_engine()/
    // execute_engine() calls on this SAME device_id -- a concurrent call on
    // a different device_id runs fully in parallel (2026-11-20 concurrency
    // fix, see the `mutex_` comment in real_cuda_backend.h).
    std::lock_guard<std::mutex> dev_lk(device_lock(device_id));

    if (api_->cudaSetDevice(device_id) != kCudaSuccess) return false;
    if (api_->cudaStreamSynchronize(stream_ptr) != kCudaSuccess) return false; // drain before D2H below
    if (!ensure_asset_dir()) return false;

    std::string shape_csv;
    bool is_pytorch = parse_pytorch_framework(framework, &shape_csv);

    if (is_pytorch) {
        // 2026-11-20 모델 상주(daemon) 모드: register_engine()이 띄워둔 장기 실행
        // pytorch_daemon.py에 요청만 보낸다 -- 매 호출마다 새 프로세스+import+model_load를
        // 반복하던 비용(entry 63/65 실측: e2e의 ~85%) 제거. pytorch_run_once.py가 이미
        // 단일-입력/단일-출력만 지원하므로(그 스크립트 자체의 기존 제약) 이 프로토콜도 동일하게
        // 제한 -- 새 제약이 아니라 기존 동작을 그대로 반영.
        if (!daemon_alive) {
            LOG_ERROR("RealCudaBackend", "execute_engine: pytorch daemon for asset " << engine << " is not alive");
            return false;
        }
        if (in_info.size() != 1 || out_info.size() != 1) {
            LOG_ERROR("RealCudaBackend", "execute_engine: pytorch daemon mode requires exactly 1 input and 1 output");
            return false;
        }
        std::vector<uint8_t> host_buf(in_info[0].bytes);
        if (api_->cudaMemcpy(host_buf.data(), in_info[0].ptr, in_info[0].bytes, kD2H) != kCudaSuccess) return false;
        std::string input_path = asset_dir_ + "/exec_in_" + std::to_string(engine) + ".bin";
        {
            std::ofstream f(input_path, std::ios::binary);
            if (!f) return false;
            f.write(reinterpret_cast<const char*>(host_buf.data()), static_cast<std::streamsize>(host_buf.size()));
        }

        bool io_ok = true;
        std::string request = std::to_string(out_info[0].bytes) + "\t" + input_path + "\n";
        io_ok = write_all(daemon_stdin_fd, request.data(), request.size());
        std::string resp_line;
        if (io_ok) io_ok = read_line(daemon_stdout_fd, resp_line);
        std::remove(input_path.c_str());
        if (!io_ok) {
            LOG_ERROR("RealCudaBackend", "execute_engine: lost pytorch daemon for asset " << engine
                      << " (write/read failed -- daemon likely crashed, e.g. CUDA OOM)");
            std::lock_guard<std::mutex> lk(mutex_);
            auto it = assets_.find(engine);
            if (it != assets_.end()) it->second.daemon_alive = false; // 이후 호출은 재시도 없이 바로 실패
            return false;
        }
        if (resp_line.rfind("OK ", 0) != 0) {
            LOG_ERROR("RealCudaBackend", "execute_engine: pytorch daemon for asset " << engine
                      << " returned " << resp_line);
            return false;
        }
        double forward_ms = 0.0;
        try { forward_ms = std::stod(resp_line.substr(3)); } catch (...) {}
        LOG_INFO("RealCudaBackend", "execute_engine[pytorch-daemon] asset=" << engine
                 << " forward_ms=" << forward_ms
                 << (report_model_load_once ? (" model_load_ms=" + std::to_string(cached_model_load_ms)) : ""));

        std::string result;
        if (!read_exact(daemon_stdout_fd, result, out_info[0].bytes)) {
            LOG_ERROR("RealCudaBackend", "execute_engine: pytorch daemon for asset " << engine
                      << " OK'd but output payload read failed");
            std::lock_guard<std::mutex> lk(mutex_);
            auto it = assets_.find(engine);
            if (it != assets_.end()) it->second.daemon_alive = false;
            return false;
        }
        if (report_model_load_once && out_gpu_preparation_ms) *out_gpu_preparation_ms = cached_model_load_ms;
        if (api_->cudaMemcpy(out_info[0].ptr, result.data(), out_info[0].bytes, kH2D) != kCudaSuccess) return false;
        return true;
    }

    // --- tensorrt: 기존 one-shot run_subprocess_capture() 경로, 완전히 그대로 ---
    // D2H every input into its own file -- the helper script (trt_run_once.py)
    // reads them by path (see docs/architecture/
    // framework-adapters-and-engine-cache.md §3.3 for why this round-trips
    // through host memory/disk instead of a resident in-process engine).
    std::vector<std::string> input_files;
    std::vector<uint8_t> host_buf;
    for (size_t i = 0; i < in_info.size(); ++i) {
        host_buf.resize(in_info[i].bytes);
        if (api_->cudaMemcpy(host_buf.data(), in_info[i].ptr, in_info[i].bytes, kD2H) != kCudaSuccess) return false;
        std::string path = asset_dir_ + "/exec_in_" + std::to_string(i) + ".bin";
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        f.write(reinterpret_cast<const char*>(host_buf.data()), static_cast<std::streamsize>(host_buf.size()));
        f.close();
        input_files.push_back(path);
    }

    const std::string& python_path = trt_python_path_;
    const std::string& script_path = trt_script_path_;
    std::vector<std::string> argv{python_path, script_path, file_path};
    for (auto& op : out_info) argv.push_back(std::to_string(op.bytes));
    argv.push_back("--");
    for (auto& f : input_files) argv.push_back(f);

    std::string result;
    int rc = run_subprocess_capture(argv, result);
    for (auto& f : input_files) std::remove(f.c_str());
    if (rc != 0) {
        LOG_ERROR("RealCudaBackend", "execute_engine: helper exited " << rc << " for asset " << engine);
        return false;
    }

    uint64_t expected_total = 0;
    for (auto& op : out_info) expected_total += op.bytes;
    if (result.size() != expected_total) {
        LOG_ERROR("RealCudaBackend", "execute_engine: helper produced " << result.size()
                  << " bytes, expected " << expected_total);
        return false;
    }

    uint64_t offset = 0;
    for (auto& op : out_info) {
        if (api_->cudaMemcpy(op.ptr, result.data() + offset, op.bytes, kH2D) != kCudaSuccess) return false;
        offset += op.bytes;
    }
    return true;
}

GpuTelemetry RealCudaBackend::get_gpu_telemetry(int device_id) {
    // R5-01 (Round 5 Blue Team fix, CRITICAL CONFIRMED): deliberately does NOT
    // take mutex_ here, unlike every other method in this file. Root cause:
    // mutex_ is one global lock shared by all 4 physical GPUs AND every
    // session's register_engine()/execute_engine() calls, whose bodies
    // include a synchronous subprocess call that runs 1-3.4s wall-clock
    // (run_subprocess_capture() above). AcceleratorSessionManager::
    // collect_telemetry() calls this method once per device every
    // HEARTBEAT_INTERVAL_MS from NodeAgent's heartbeat_loop() thread -- the
    // same thread that calls poll_reclaim() (the only enforcement point for
    // DRAIN_TIMEOUT_MS) and sends the heartbeat RPC to Host, all in one
    // iteration. Taking mutex_ here queued every heartbeat tick behind
    // whatever subprocess-bound execute_engine()/register_engine() calls
    // were in flight, stalling poll_reclaim() and the heartbeat RPC send
    // together -- live-reproduced (tests/patent/pat01/
    // test_r5_backend_mutex_heartbeat_starvation.py) to cross
    // HEARTBEAT_TIMEOUT_MS and get a perfectly healthy node declared DEAD.
    // Removing the lock here is safe because this method touches no shared
    // MUTABLE state that any other method writes: api_/nvml_api_/
    // device_count_/ready_ are all set exactly once in init() before any
    // concurrent caller exists and never reassigned afterward (see
    // RealCudaBackend::init()/~RealCudaBackend() -- no other method touches
    // them either, under mutex_ or otherwise); it never reads/writes
    // device_ptrs_/streams_/assets_/events_/cublas_ctx_per_device_, the only
    // fields mutex_ actually protects. cudaSetDevice() sets a per-CALLING-
    // THREAD "current device" (CUDA Runtime API's own documented thread-
    // safety model), so it cannot race with another thread's cudaSetDevice()
    // for a different session; cudaMemGetInfo()/NVML's own calls are
    // documented thread-safe for concurrent use from multiple host threads.
    // This does NOT fix DRAIN_TIMEOUT_MS enforcement while the backend is
    // itself busy inside poll_reclaim()'s own (rare, bounded) backend calls --
    // see round-5-performance.md "Blue Team Response"/R5-01 Remaining Risk
    // for why a full per-GPU mutex_ split was judged out of this round's
    // scope.
    GpuTelemetry t;
    if (!ready_ || device_id < 0 || device_id >= device_count_) return t;
    if (api_->cudaSetDevice(device_id) != kCudaSuccess) return t;

    size_t free_bytes = 0, total_bytes = 0;
    if (api_->cudaMemGetInfo(&free_bytes, &total_bytes) != kCudaSuccess) return t;
    t.available = true;
    t.vram_total_bytes = total_bytes;
    t.vram_used_bytes = total_bytes - free_bytes;

    if (nvml_api_) {
        void* nvml_device = nullptr;
        if (nvml_api_->nvmlDeviceGetHandleByIndex(static_cast<unsigned int>(device_id), &nvml_device) == kNvmlSuccess) {
            NvmlUtilization util{};
            if (nvml_api_->nvmlDeviceGetUtilizationRates(nvml_device, &util) == kNvmlSuccess) {
                t.utilization_percent = static_cast<double>(util.gpu);
            }
        }
    }
    return t;
}
