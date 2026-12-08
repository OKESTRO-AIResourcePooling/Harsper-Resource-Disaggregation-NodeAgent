// e2e_bandwidth_client: one-shot CLI that reproduces, inside a single process,
// the full resource-distribution E2E flow requested for the Web Monitoring
// dashboard's "E2E Verification" page. The client SELECTS which node_agent
// resource(s) to allocate -- node Memory (RAM), GPU(s) (VRAM), or both --
// each tested and reported completely independently:
//
//   resource_discovery -> [allocate_memory] -> [allocate_gpu(xN) ->
//   bind_gpu_vram(xN)] -> rdma_bandwidth_write(per target, x--iterations) ->
//   rdma_bandwidth_read(per target, x--iterations) -> release(per target)
//
//   ./e2e_bandwidth_client --host <ip> --port <host_grpc_port>
//       [--test-memory --mem-size <bytes>] [--gpu-count <n> --vram-size <bytes>]
//       [--iterations <n, default 20>] [--output <path>]
//       [--tls-ca <path> --tls-cert <path> --tls-key <path>]
//
// At least one of --test-memory / --gpu-count>0 is required, each with its
// OWN buffer size (--mem-size for the plain Memory allocation, --vram-size
// for EACH GPU's VRAM independently) -- REVISION 3 (사용자 요청 "버퍼 크기의
// 맥스를 정해야... GPU와 memory 를 따로 설정 할 수 있도록") split what used to
// be one shared --mem-size into two, since Memory(RAM) and GPU VRAM capacity
// are unrelated quantities on a real node and a UI-level cap sized off one of
// them for the other would be meaningless. --mem-size/--vram-size are only
// required when the corresponding target is selected.
//
// REVISION 2 (사용자 요청 "GPU 할당과 node agent 의 메모리 할당도 선택할 수 있게 해줘"):
// REVISION 1(VRAM 지원)에서는 Memory(RAM) 테스트 경로를 완전히 제거하고 GPU VRAM만 다뤘다.
// 이번 개정은 둘 다 되돌려 "Memory만/GPU만/둘 다"를 클라이언트가 선택할 수 있게 한다. 두
// 종류를 `Target`(아래) 하나로 통일했다 -- 차이는 오직 "VRAM으로 실제로 밀어넣는 단계가
// 있는가"(Memory는 RDMA WRITE 자체가 곧 최종 저장소에 쓰는 것이고, GPU는 TensorCommitH2D/
// TensorFetchD2H로 bounce buffer<->VRAM memcpy가 추가로 필요함, REVISION 1의 파일 헤더
// 설명과 동일). steps[].detail의 `per_target`이 "memory" 1개 + "gpu" N개를 kind 필드로
// 구분해 보여준다(합쳐서 "자원 1개"처럼 보여주지 않음 -- 사용자가 지적한 혼동 방지).
//
// REVISION 1 요약(GPU VRAM 지원, 그대로 유지): AllocateResource(GPU, count=N) 한 번 호출은
// N개 디바이스 슬롯을 전부 같은 alloc_id로 예약하지만 SessionCreate는 그 alloc_id의 "첫
// 번째" 디바이스 하나만 찾고 같은 alloc_id로 두 번째 Session을 여는 것을 거부한다
// (accelerator_runtime/src/device_manager.cpp::find_device_for_alloc() 확인) -- 그래서
// 물리적으로 다른 GPU N개 각각에 Session을 열려면 count=1짜리 AllocateResource를 N번
// 호출해야 한다(app/cat_dog_rdma_client.cpp와 동일 관례).
//
// Never leaves an orphaned allocation/session reachable from this tool: any
// failure after a resource was created triggers a best-effort release of
// everything already held before the step is reported. The process always
// exits 0 (even when a stage failed) and reports success/failure only
// through each step's "status" field, so a caller (monitoring/backend) can
// parse the JSON unconditionally -- it should check steps[].status itself to
// learn what actually happened, not just the process exit code.
#include "resource_control.grpc.pb.h"
#include "accelerator_control.grpc.pb.h"
#include "tls_util.h"
#include "rdma_endpoint.h"
#include <grpcpp/grpcpp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace accel = rdma_resource::accel;
using Clock = std::chrono::steady_clock;

Clock::time_point g_program_start;

double ms_since_start(Clock::time_point tp) {
    return std::chrono::duration<double, std::milli>(tp - g_program_start).count();
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

// Same linear-interpolation algorithm as monitoring/backend/app/perf_stats.py
// percentile() / tests/perf/timing_schema.py's twin -- deliberately
// duplicated rather than shared, matching that file's own documented
// precedent (no C++/Python code sharing exists in this project; algorithm
// parity is kept by comment, not by import).
double percentile(std::vector<double> values, double pct) {
    std::sort(values.begin(), values.end());
    size_t n = values.size();
    if (n == 0) return 0.0;
    if (n == 1) return values[0];
    double k = (static_cast<double>(n) - 1) * (pct / 100.0);
    size_t f = static_cast<size_t>(std::floor(k));
    size_t c = static_cast<size_t>(std::ceil(k));
    if (f == c) return values[f];
    return values[f] + (values[c] - values[f]) * (k - f);
}

void set_deadline(grpc::ClientContext& ctx, int timeout_ms = 10000) {
    ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(timeout_ms));
}

// One step in the JSON `steps` array. `detail` is a caller-built fragment of
// already-escaped JSON object members (no surrounding braces), e.g.
// `"alloc_id":3,"size":4194304` -- kept as a plain string instead of a tiny
// JSON value class because every step's detail shape is different and this
// project's established convention (perf_stats.py's own comment) is manual
// JSON assembly over introducing a library for it.
struct Step {
    std::string stage;
    bool ok = false;
    double start_ms = 0.0;
    double end_ms = 0.0;
    std::string detail_json; // object members only, may be empty
};

std::string step_to_json(const Step& s) {
    std::ostringstream o;
    o << "{\"stage\":\"" << json_escape(s.stage) << "\",\"status\":\"" << (s.ok ? "ok" : "failed")
      << "\",\"start_ms\":" << s.start_ms << ",\"end_ms\":" << s.end_ms;
    if (!s.detail_json.empty()) o << ",\"detail\":{" << s.detail_json << "}";
    o << "}";
    return o.str();
}

std::string bandwidth_summary_json(const std::vector<double>& samples_mb_s) {
    std::ostringstream o;
    o << "{\"samples_mb_s\":[";
    for (size_t i = 0; i < samples_mb_s.size(); ++i) {
        if (i) o << ",";
        o << samples_mb_s[i];
    }
    o << "]";
    if (samples_mb_s.empty()) {
        o << ",\"p85\":null,\"p90\":null,\"p95\":null}";
    } else {
        o << ",\"p85\":" << percentile(samples_mb_s, 85) << ",\"p90\":" << percentile(samples_mb_s, 90)
          << ",\"p95\":" << percentile(samples_mb_s, 95) << "}";
    }
    return o.str();
}

// --- HostControlService: AllocateResource/FreeResource ---

struct AllocHandle {
    bool ok = false;
    int32_t alloc_id = -1;
    std::string ownership_key;
};

AllocHandle do_alloc_memory(rdma_resource::HostControlService::Stub& stub, uint64_t size,
                             std::string* out_node_ip, int* out_node_rdma_port, uint64_t* out_remote_addr,
                             uint32_t* out_rkey, std::string* out_error) {
    rdma_resource::ResourceAllocRequest req;
    req.set_resource_type(rdma_resource::RESOURCE_MEMORY);
    req.set_size(size);
    req.set_count(1);

    rdma_resource::ResourceAllocReply reply;
    grpc::ClientContext ctx;
    set_deadline(ctx);
    grpc::Status status = stub.AllocateResource(&ctx, req, &reply);
    AllocHandle h;
    if (!status.ok()) {
        *out_error = "AllocateResource RPC failed: " + status.error_message();
        return h;
    }
    if (reply.status() != rdma_resource::STATUS_OK) {
        *out_error = reply.message().empty() ? "ALLOC FAILED" : reply.message();
        return h;
    }
    h.ok = true;
    h.alloc_id = reply.alloc_id();
    h.ownership_key = reply.ownership_key();
    *out_node_ip = reply.node_ip();
    *out_node_rdma_port = reply.node_rdma_port();
    *out_remote_addr = reply.remote_addr();
    *out_rkey = reply.rkey();
    return h;
}

AllocHandle do_alloc_gpu(rdma_resource::HostControlService::Stub& stub, std::string* out_node_ip,
                          int* out_node_grpc_port, int* out_node_rdma_port, std::string* out_error) {
    // count는 항상 1 -- 파일 헤더 주석 참고(물리적으로 서로 다른 GPU에서 각자 Session을 열려면
    // 반드시 하나씩 할당해야 함, cat_dog_rdma_client.cpp와 동일 관례).
    rdma_resource::ResourceAllocRequest req;
    req.set_resource_type(rdma_resource::RESOURCE_GPU);
    req.set_count(1);

    rdma_resource::ResourceAllocReply reply;
    grpc::ClientContext ctx;
    set_deadline(ctx);
    grpc::Status status = stub.AllocateResource(&ctx, req, &reply);
    AllocHandle h;
    if (!status.ok()) {
        *out_error = "AllocateResource RPC failed: " + status.error_message();
        return h;
    }
    if (reply.status() != rdma_resource::STATUS_OK) {
        *out_error = reply.message().empty() ? "ALLOC FAILED" : reply.message();
        return h;
    }
    h.ok = true;
    h.alloc_id = reply.alloc_id();
    h.ownership_key = reply.ownership_key();
    *out_node_ip = reply.node_ip();
    *out_node_grpc_port = reply.node_grpc_port();
    *out_node_rdma_port = reply.node_rdma_port();
    return h;
}

bool do_free(rdma_resource::HostControlService::Stub& stub, const AllocHandle& h, std::string* out_error) {
    if (!h.ok) return true; // nothing was ever allocated -- not a failure to report
    rdma_resource::ResourceFreeRequest req;
    req.set_alloc_id(h.alloc_id);
    req.set_ownership_key(h.ownership_key);

    rdma_resource::ResourceFreeReply reply;
    grpc::ClientContext ctx;
    set_deadline(ctx);
    grpc::Status status = stub.FreeResource(&ctx, req, &reply);
    if (!status.ok()) {
        *out_error = "FreeResource RPC failed: " + status.error_message();
        return false;
    }
    if (reply.status() != rdma_resource::STATUS_OK) {
        *out_error = reply.message().empty() ? "FREE FAILED" : reply.message();
        return false;
    }
    return true;
}

// --- AcceleratorControlService: Session/Memory(VRAM)/Tensor/RdmaBind ---
// Call pattern copied field-for-field from app/cat_dog_rdma_client.cpp (the
// only other place in this project that already drives these RPCs).

bool accel_session_create(accel::AcceleratorControlService::Stub& stub, const std::string& client_id,
                           int32_t alloc_id, std::string* out_session_id, std::string* out_token,
                           int32_t* out_device_id, std::string* out_error) {
    accel::SessionCreateRequest req;
    req.set_client_id(client_id);
    req.set_accelerator_alloc_id(alloc_id);
    req.set_backend_type(accel::BACKEND_CUDA);
    accel::SessionCreateReply reply;
    grpc::ClientContext ctx;
    set_deadline(ctx);
    grpc::Status status = stub.SessionCreate(&ctx, req, &reply);
    if (!status.ok() || reply.status() != rdma_resource::STATUS_OK) {
        *out_error = !status.ok() ? ("SessionCreate RPC failed: " + status.error_message())
                                   : (reply.message().empty() ? "SessionCreate FAILED" : reply.message());
        return false;
    }
    *out_session_id = reply.session().session_id();
    *out_token = reply.session_token();
    *out_device_id = reply.session().device_id();
    return true;
}

bool accel_memory_alloc(accel::AcceleratorControlService::Stub& stub, const std::string& session_id,
                         const std::string& token, uint64_t bytes, std::string* out_memory_handle,
                         std::string* out_error) {
    accel::MemoryAllocRequest req;
    req.set_session_id(session_id); req.set_bytes(bytes); req.set_session_token(token);
    accel::MemoryAllocReply reply;
    grpc::ClientContext ctx;
    set_deadline(ctx);
    grpc::Status status = stub.MemoryAlloc(&ctx, req, &reply);
    if (!status.ok() || reply.status() != rdma_resource::STATUS_OK) {
        *out_error = !status.ok() ? ("MemoryAlloc RPC failed: " + status.error_message())
                                   : (reply.message().empty() ? "MemoryAlloc FAILED (VRAM)" : reply.message());
        return false;
    }
    *out_memory_handle = reply.memory_handle();
    return true;
}

bool accel_tensor_create(accel::AcceleratorControlService::Stub& stub, const std::string& session_id,
                          const std::string& token, const std::string& memory_handle, int64_t float_count,
                          std::string* out_tensor_id, std::string* out_error) {
    accel::TensorCreateRequest req;
    req.set_session_id(session_id); req.set_memory_handle(memory_handle); req.set_dtype("float32");
    req.add_shape(float_count); req.set_session_token(token);
    accel::TensorCreateReply reply;
    grpc::ClientContext ctx;
    set_deadline(ctx);
    grpc::Status status = stub.TensorCreate(&ctx, req, &reply);
    if (!status.ok() || reply.status() != rdma_resource::STATUS_OK) {
        *out_error = !status.ok() ? ("TensorCreate RPC failed: " + status.error_message())
                                   : (reply.message().empty() ? "TensorCreate FAILED" : reply.message());
        return false;
    }
    *out_tensor_id = reply.tensor_id();
    return true;
}

bool accel_tensor_rdma_bind(accel::AcceleratorControlService::Stub& stub, const std::string& session_id,
                             const std::string& token, const std::string& tensor_id, uint64_t* out_remote_addr,
                             uint32_t* out_rkey, std::string* out_error) {
    accel::TensorRdmaBindRequest req;
    req.set_session_id(session_id); req.set_tensor_id(tensor_id); req.set_session_token(token);
    accel::TensorRdmaBindReply reply;
    grpc::ClientContext ctx;
    set_deadline(ctx);
    grpc::Status status = stub.TensorRdmaBind(&ctx, req, &reply);
    if (!status.ok() || reply.status() != rdma_resource::STATUS_OK) {
        *out_error = !status.ok() ? ("TensorRdmaBind RPC failed: " + status.error_message())
                                   : (reply.message().empty() ? "TensorRdmaBind FAILED" : reply.message());
        return false;
    }
    *out_remote_addr = reply.remote_addr();
    *out_rkey = reply.rkey();
    return true;
}

bool accel_commit_h2d(accel::AcceleratorControlService::Stub& stub, const std::string& session_id,
                       const std::string& token, const std::string& tensor_id, std::string* out_error) {
    accel::TensorCommitH2DRequest req;
    req.set_session_id(session_id); req.set_tensor_id(tensor_id); req.set_session_token(token);
    accel::TensorCommitH2DReply reply;
    grpc::ClientContext ctx;
    set_deadline(ctx);
    grpc::Status status = stub.TensorCommitH2D(&ctx, req, &reply);
    if (!status.ok() || reply.status() != rdma_resource::STATUS_OK) {
        *out_error = !status.ok() ? ("TensorCommitH2D RPC failed: " + status.error_message())
                                   : (reply.message().empty() ? "TensorCommitH2D(VRAM write) FAILED" : reply.message());
        return false;
    }
    return true;
}

bool accel_fetch_d2h(accel::AcceleratorControlService::Stub& stub, const std::string& session_id,
                      const std::string& token, const std::string& tensor_id, std::string* out_error) {
    accel::TensorFetchD2HRequest req;
    req.set_session_id(session_id); req.set_tensor_id(tensor_id); req.set_session_token(token);
    accel::TensorFetchD2HReply reply;
    grpc::ClientContext ctx;
    set_deadline(ctx);
    grpc::Status status = stub.TensorFetchD2H(&ctx, req, &reply);
    if (!status.ok() || reply.status() != rdma_resource::STATUS_OK) {
        *out_error = !status.ok() ? ("TensorFetchD2H RPC failed: " + status.error_message())
                                   : (reply.message().empty() ? "TensorFetchD2H(VRAM read) FAILED" : reply.message());
        return false;
    }
    return true;
}

// Cleanup helpers are best-effort by design (file header invariant) -- they
// swallow failures rather than returning them, since release must always run
// to completion for every other target even if one RPC in the chain fails.
void accel_tensor_release_besteffort(accel::AcceleratorControlService::Stub& stub, const std::string& session_id,
                                      const std::string& token, const std::string& tensor_id) {
    accel::TensorReleaseRequest req;
    req.set_session_id(session_id); req.set_tensor_id(tensor_id); req.set_session_token(token);
    accel::TensorReleaseReply reply;
    grpc::ClientContext ctx; set_deadline(ctx);
    stub.TensorRelease(&ctx, req, &reply);
}

void accel_session_release_besteffort(accel::AcceleratorControlService::Stub& stub, const std::string& session_id,
                                       const std::string& token) {
    accel::SessionReleaseRequest req;
    req.set_session_id(session_id); req.set_session_token(token);
    accel::SessionReleaseReply reply;
    grpc::ClientContext ctx; set_deadline(ctx);
    stub.SessionRelease(&ctx, req, &reply);
}

// A single RDMA-testable target -- either the one plain node Memory (RAM)
// allocation, or one GPU's VRAM (via its own Accelerator Session). kind
// disambiguates; GPU-only fields stay default/empty for a memory target.
// Every bool field reflects exactly how far this target got -- release()
// uses these to clean up only what was actually created.
struct Target {
    std::string kind; // "memory" | "gpu"
    AllocHandle alloc;
    std::string node_ip;
    int node_rdma_port = 0;
    uint64_t remote_addr = 0;
    uint32_t rkey = 0;
    bool ready = false; // true once remote_addr/rkey are usable for RDMA

    // GPU-only:
    int node_grpc_port = 0;
    std::unique_ptr<accel::AcceleratorControlService::Stub> accel_stub;
    std::string session_id, session_token, tensor_id;
    int32_t device_id = -1;
    bool session_created = false;
    bool tensor_created = false;

    uint64_t buffer_size = 0; // this target's OWN buffer size -- mem_size for
                               // "memory", vram_size for "gpu" (REVISION 3,
                               // these are no longer the same value)
    std::vector<double> write_samples, read_samples;
    int write_failures = 0, read_failures = 0;
};

std::string target_label_json(const Target& t) {
    std::ostringstream d;
    d << "\"kind\":\"" << t.kind << "\",\"alloc_id\":" << t.alloc.alloc_id;
    if (t.kind == "gpu") d << ",\"device_id\":" << t.device_id;
    return d.str();
}

} // namespace

int main(int argc, char** argv) {
    g_program_start = Clock::now();

    std::string host;
    int port = 15000;
    uint64_t mem_size = 0;  // Memory(RAM) target's buffer size -- only used/required if --test-memory
    uint64_t vram_size = 0; // EACH GPU's VRAM buffer size -- only used/required if --gpu-count>0
    int32_t gpu_count = 0;
    bool test_memory = false;
    int iterations = 20;
    std::string output_path;
    TlsConfig tls;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--host") host = next();
        else if (a == "--port") port = std::atoi(next().c_str());
        else if (a == "--mem-size") mem_size = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--vram-size") vram_size = std::strtoull(next().c_str(), nullptr, 10);
        else if (a == "--gpu-count") gpu_count = std::atoi(next().c_str());
        else if (a == "--test-memory") test_memory = true;
        else if (a == "--iterations") iterations = std::atoi(next().c_str());
        else if (a == "--output") output_path = next();
        else if (a == "--tls-ca") tls.ca_path = next();
        else if (a == "--tls-cert") tls.cert_path = next();
        else if (a == "--tls-key") tls.key_path = next();
        else if (a == "--help") {
            std::cout << "Usage: e2e_bandwidth_client --host <ip> --port <port> "
                         "[--test-memory --mem-size <bytes>] [--gpu-count <n> --vram-size <bytes>] "
                         "[--iterations <n>] [--output <path>] [--tls-ca <p> --tls-cert <p> --tls-key <p>]\n"
                         "At least one of --test-memory / --gpu-count>0 is required.\n";
            return 0;
        }
    }

    if (host.empty() || (!test_memory && gpu_count <= 0)) {
        std::cerr << "ERROR: --host and at least one of --test-memory / --gpu-count (>0) are required\n";
        return 2;
    }
    if (test_memory && mem_size < 4) {
        std::cerr << "ERROR: --test-memory requires --mem-size (>=4 bytes)\n";
        return 2;
    }
    if (gpu_count > 0 && vram_size < 4) {
        std::cerr << "ERROR: --gpu-count>0 requires --vram-size (>=4 bytes)\n";
        return 2;
    }
    if (tls.partial()) {
        std::cerr << "ERROR: --tls-ca/--tls-cert/--tls-key must be given together (or none)\n";
        return 2;
    }
    if (iterations <= 0) iterations = 1;
    const int64_t float_count = static_cast<int64_t>(vram_size / 4); // TensorCreate shape (float32)

    std::string host_target_addr = host + ":" + std::to_string(port);
    auto host_channel = grpc::CreateChannel(host_target_addr, tls_util::channel_creds(tls));
    auto host_stub = rdma_resource::HostControlService::NewStub(host_channel);

    std::vector<Step> steps;

    // Step: resource_discovery (read-only, informational -- "client가 host
    // agent에 node agent 자원 모니터링을 요청해서 자원정보를 확보").
    {
        Step s;
        s.stage = "resource_discovery";
        s.start_ms = ms_since_start(Clock::now());
        rdma_resource::ResourceStatusRequest req;
        rdma_resource::ResourceStatusReply reply;
        grpc::ClientContext ctx;
        set_deadline(ctx);
        grpc::Status status = host_stub->GetResourceStatus(&ctx, req, &reply);
        s.end_ms = ms_since_start(Clock::now());
        if (status.ok()) {
            s.ok = true;
            int alive_nodes = 0;
            for (const auto& n : reply.nodes()) if (n.alive()) ++alive_nodes;
            std::ostringstream d;
            d << "\"node_count\":" << reply.nodes_size() << ",\"alive_node_count\":" << alive_nodes;
            s.detail_json = d.str();
        } else {
            std::ostringstream d;
            d << "\"error\":\"" << json_escape("GetResourceStatus RPC failed: " + status.error_message()) << "\"";
            s.detail_json = d.str();
        }
        steps.push_back(s);
    }

    std::vector<Target> targets;

    // Step: allocate_memory -- plain node RAM, only if --test-memory. "할당=
    // 바인딩": AllocateResource(RESOURCE_MEMORY) 응답에 이미 remote_addr/rkey가
    // 있다(RDMA MR이 할당 시점에 이미 등록됨) -- GPU VRAM과 달리 별도 bind 단계가
    // 필요 없다.
    if (test_memory) {
        Step s;
        s.stage = "allocate_memory";
        s.start_ms = ms_since_start(Clock::now());
        Target t;
        t.kind = "memory";
        t.buffer_size = mem_size;
        std::string err;
        t.alloc = do_alloc_memory(*host_stub, mem_size, &t.node_ip, &t.node_rdma_port, &t.remote_addr,
                                   &t.rkey, &err);
        t.ready = t.alloc.ok;
        s.end_ms = ms_since_start(Clock::now());
        s.ok = t.ready;
        std::ostringstream d;
        if (t.ready) {
            d << "\"alloc_id\":" << t.alloc.alloc_id << ",\"size\":" << mem_size
              << ",\"node_ip\":\"" << json_escape(t.node_ip) << "\"";
        } else {
            d << "\"error\":\"" << json_escape(err) << "\"";
        }
        s.detail_json = d.str();
        steps.push_back(s);
        targets.push_back(std::move(t));
    }

    // Step: allocate_gpu -- N independent AllocateResource(GPU, count=1)
    // calls, one physical device per call (file header explains why count=1
    // is required here, not --gpu-count directly). Only if --gpu-count>0.
    if (gpu_count > 0) {
        Step s;
        s.stage = "allocate_gpu";
        s.start_ms = ms_since_start(Clock::now());
        std::string first_error;
        int succeeded = 0;
        size_t first_gpu_index = targets.size();
        for (int i = 0; i < gpu_count; ++i) {
            Target t;
            t.kind = "gpu";
            std::string err;
            t.alloc = do_alloc_gpu(*host_stub, &t.node_ip, &t.node_grpc_port, &t.node_rdma_port, &err);
            if (!t.alloc.ok) {
                if (first_error.empty()) first_error = err;
                targets.push_back(std::move(t));
                break; // 더 시도해도 같은 이유(대부분 용량 부족)로 실패할 가능성이 높음
            }
            ++succeeded;
            targets.push_back(std::move(t));
        }
        s.end_ms = ms_since_start(Clock::now());
        s.ok = succeeded == gpu_count;
        std::ostringstream d;
        d << "\"requested\":" << gpu_count << ",\"succeeded\":" << succeeded << ",\"devices\":[";
        bool first = true;
        for (size_t i = first_gpu_index; i < targets.size(); ++i) {
            const auto& t = targets[i];
            if (!t.alloc.ok) continue;
            if (!first) { d << ","; } first = false;
            d << "{\"alloc_id\":" << t.alloc.alloc_id << ",\"node_ip\":\"" << json_escape(t.node_ip) << "\"}";
        }
        d << "]";
        if (!first_error.empty()) d << ",\"error\":\"" << json_escape(first_error) << "\"";
        s.detail_json = d.str();
        steps.push_back(s);

        // Step: bind_gpu_vram -- per allocated GPU: SessionCreate -> MemoryAlloc
        // (실제 VRAM 할당, backend_->alloc()) -> TensorCreate -> TensorRdmaBind
        // ("바인딩"). 한 GPU가 실패해도 나머지 GPU는 계속 시도한다.
        Step bs;
        bs.stage = "bind_gpu_vram";
        bs.start_ms = ms_since_start(Clock::now());
        int bound_count = 0, attempted = 0;
        std::string last_error;
        for (size_t i = first_gpu_index; i < targets.size(); ++i) {
            auto& t = targets[i];
            if (!t.alloc.ok) continue;
            ++attempted;
            t.buffer_size = vram_size;
            auto channel = grpc::CreateChannel(t.node_ip + ":" + std::to_string(t.node_grpc_port),
                                                tls_util::channel_creds(tls));
            t.accel_stub = accel::AcceleratorControlService::NewStub(channel);

            std::string err;
            t.session_created = accel_session_create(*t.accel_stub, "e2e_bandwidth_client", t.alloc.alloc_id,
                                                       &t.session_id, &t.session_token, &t.device_id, &err);
            if (!t.session_created) { last_error = err; continue; }

            std::string memory_handle;
            bool memory_allocated = accel_memory_alloc(*t.accel_stub, t.session_id, t.session_token, vram_size,
                                                         &memory_handle, &err);
            if (!memory_allocated) { last_error = err; continue; }

            t.tensor_created = accel_tensor_create(*t.accel_stub, t.session_id, t.session_token, memory_handle,
                                                     float_count, &t.tensor_id, &err);
            if (!t.tensor_created) { last_error = err; continue; }

            t.ready = accel_tensor_rdma_bind(*t.accel_stub, t.session_id, t.session_token, t.tensor_id,
                                              &t.remote_addr, &t.rkey, &err);
            if (!t.ready) { last_error = err; continue; }
            ++bound_count;
        }
        bs.end_ms = ms_since_start(Clock::now());
        bs.ok = bound_count > 0 && bound_count == attempted;
        std::ostringstream bd;
        bd << "\"vram_size_bytes_per_gpu\":" << vram_size << ",\"bound\":" << bound_count << ",\"devices\":[";
        bool bfirst = true;
        for (size_t i = first_gpu_index; i < targets.size(); ++i) {
            const auto& t = targets[i];
            if (!t.alloc.ok) continue;
            if (!bfirst) { bd << ","; } bfirst = false;
            bd << "{\"alloc_id\":" << t.alloc.alloc_id << ",\"device_id\":" << t.device_id
               << ",\"session_id\":\"" << json_escape(t.session_id) << "\",\"bound\":" << (t.ready ? "true" : "false") << "}";
        }
        bd << "]";
        if (!last_error.empty()) bd << ",\"error\":\"" << json_escape(last_error) << "\"";
        bs.detail_json = bd.str();
        steps.push_back(bs);
    }

    // Steps: rdma_bandwidth_write / rdma_bandwidth_read -- per ready target
    // (memory and/or each bound GPU), --iterations cycles each. For a GPU
    // target, "WRITE" cycle = RDMA WRITE into the tensor's bounce buffer +
    // TensorCommitH2D (the actual bounce->VRAM memcpy,
    // AcceleratorBackend::memcpy_h2d) -- timed together because that whole
    // cycle is what "쓰기 대역폭 to VRAM" honestly means. For a memory target
    // the RDMA WRITE itself already lands in the final storage (the MR IS
    // the allocation), so no extra RPC is needed -- "READ" is symmetric
    // (TensorFetchD2H+RDMA READ for GPU, plain RDMA READ for memory). One
    // RdmaEndpoint connection per target, reused across that target's
    // iterations (matches cat_dog_rdma_client.cpp's pattern).
    std::vector<double> all_write_samples, all_read_samples;
    auto run_transfer_stage = [&](const char* stage_name, bool is_write) {
        Step s;
        s.stage = stage_name;
        s.start_ms = ms_since_start(Clock::now());
        int total_failures = 0;
        std::string last_error;
        int targets_tested = 0;

        for (auto& t : targets) {
            if (!t.ready) continue;
            std::vector<uint8_t> buf(static_cast<size_t>(t.buffer_size)); // REVISION 3: per-target size
            for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(i & 0xFF);

            RdmaEndpoint ep;
            ep.rdma_init();
            if (!ep.rdma_connect(t.node_ip, t.node_rdma_port)) {
                last_error = "rdma_connect failed for alloc_id=" + std::to_string(t.alloc.alloc_id);
                ++total_failures;
                ep.rdma_cleanup();
                continue;
            }
            ++targets_tested;
            auto& samples = is_write ? t.write_samples : t.read_samples;
            auto& failures = is_write ? t.write_failures : t.read_failures;
            bool is_gpu = t.kind == "gpu";
            for (int it = 0; it < iterations; ++it) {
                auto t0 = Clock::now();
                bool ok;
                std::string rpc_err;
                if (is_write) {
                    ok = ep.rdma_write(buf.data(), t.remote_addr, t.rkey, t.buffer_size);
                    if (ok && is_gpu) ok = accel_commit_h2d(*t.accel_stub, t.session_id, t.session_token, t.tensor_id, &rpc_err);
                } else {
                    ok = !is_gpu || accel_fetch_d2h(*t.accel_stub, t.session_id, t.session_token, t.tensor_id, &rpc_err);
                    if (ok) ok = ep.rdma_read(buf.data(), t.remote_addr, t.rkey, t.buffer_size);
                }
                auto t1 = Clock::now();
                if (!ok) {
                    ++failures;
                    ++total_failures;
                    last_error = rpc_err.empty() ? "RDMA transfer failed" : rpc_err;
                    continue;
                }
                double elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
                if (elapsed_sec > 0.0) samples.push_back((static_cast<double>(t.buffer_size) / elapsed_sec) / 1e6);
            }
            ep.rdma_cleanup();
            auto& all_samples = is_write ? all_write_samples : all_read_samples;
            all_samples.insert(all_samples.end(), samples.begin(), samples.end());
        }

        s.end_ms = ms_since_start(Clock::now());
        s.ok = targets_tested > 0 && total_failures == 0;
        std::ostringstream d;
        d << "\"targets_tested\":" << targets_tested << ",\"iterations_per_target\":" << iterations
          << ",\"failures\":" << total_failures;
        if (!last_error.empty()) d << ",\"last_error\":\"" << json_escape(last_error) << "\"";
        d << ",\"bandwidth\":" << bandwidth_summary_json(is_write ? all_write_samples : all_read_samples);
        d << ",\"per_target\":[";
        bool first = true;
        for (const auto& t : targets) {
            if (!t.ready) continue;
            if (!first) { d << ","; } first = false;
            const auto& samples = is_write ? t.write_samples : t.read_samples;
            d << "{" << target_label_json(t) << ",\"bandwidth\":" << bandwidth_summary_json(samples) << "}";
        }
        d << "]";
        s.detail_json = d.str();
        steps.push_back(s);
    };

    bool any_ready = std::any_of(targets.begin(), targets.end(), [](const Target& t) { return t.ready; });
    if (any_ready) {
        run_transfer_stage("rdma_bandwidth_write", true);
        run_transfer_stage("rdma_bandwidth_read", false);
    }

    // Step: release -- best-effort, per target, worst-to-first (GPU: Tensor ->
    // Session -> host-side FreeResource; memory: host-side FreeResource only),
    // regardless of whether earlier stages succeeded (file header invariant:
    // never leave an orphaned allocation/session reachable from this tool).
    {
        Step s;
        s.stage = "release";
        s.start_ms = ms_since_start(Clock::now());
        int released = 0, attempted = 0;
        for (auto& t : targets) {
            if (!t.alloc.ok) continue;
            ++attempted;
            if (t.kind == "gpu") {
                if (t.tensor_created) accel_tensor_release_besteffort(*t.accel_stub, t.session_id, t.session_token, t.tensor_id);
                if (t.session_created) accel_session_release_besteffort(*t.accel_stub, t.session_id, t.session_token);
            }
            std::string free_err;
            if (do_free(*host_stub, t.alloc, &free_err)) ++released;
        }
        s.end_ms = ms_since_start(Clock::now());
        s.ok = released == attempted;
        std::ostringstream d;
        d << "\"attempted\":" << attempted << ",\"released\":" << released;
        s.detail_json = d.str();
        steps.push_back(s);
    }

    std::ostringstream out;
    out << "{\"run_params\":{\"mem_size_bytes\":" << mem_size << ",\"test_memory\":" << (test_memory ? "true" : "false")
        << ",\"vram_size_bytes\":" << vram_size << ",\"gpu_count\":" << gpu_count
        << ",\"iterations\":" << iterations << "},\"steps\":[";
    for (size_t i = 0; i < steps.size(); ++i) {
        if (i) out << ",";
        out << step_to_json(steps[i]);
    }
    out << "],\"bandwidth_write_mb_s\":" << bandwidth_summary_json(all_write_samples)
        << ",\"bandwidth_read_mb_s\":" << bandwidth_summary_json(all_read_samples) << "}";

    std::cout << out.str() << std::endl;
    if (!output_path.empty()) {
        std::ofstream f(output_path);
        f << out.str();
    }
    return 0; // intentional -- see file header: callers read steps[].status, not exit code
}
