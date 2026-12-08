// cat_dog_rdma_client: PERF-03/14/16 -- Cat/Dog PyTorch 추론 E2E를 RDMA Real(ENABLE_MOCK_RDMA=OFF)
// 빌드로 실행하는 C++ 클라이언트. docs/performance/TCP_RDMA_EXECUTION_FLOW.md에서 확인된 대로
// Python SDK(clients/python/accel_client.py)는 ibverbs 바인딩이 없어 Mock RDMA(TCP)만 쓸 수
// 있으므로, 동일한 Cat/Dog 모델/이미지로 RDMA Real 쪽을 실측하려면 이 클라이언트가 필요하다.
//
// app/accel_test_client.cpp(OP_VECTOR_ADD PoC)와 같은 패턴(gRPC 채널/TLS, AllocateResource ->
// SessionCreate -> MemoryAlloc+TensorCreate -> TensorRdmaBind -> RDMA WRITE/READ -> TensorCommitH2D/
// TensorFetchD2H -> Execute -> Synchronize -> TensorRelease -> SessionRelease -> FreeResource)를
// 그대로 쓰되, OP_TRT_ENGINE_EXECUTE(AssetRegister로 업로드한 PyTorch 모델 실행)를 쓴다는 점,
// 그리고 clients/python/accel_client.py의 정확한 바이트 포맷(opaque_descriptor = int32 opcode +
// asset_id raw bytes, 입력 (1,3,224,224) float32, 출력 2 float32 logits)과 동일하게 맞춘 점이
// accel_test_client.cpp와 다르다.
//
// 이미지 전처리(PIL resize/normalize)는 C++로 포팅하지 않는다 -- tests/e2e/cat_dog/scripts/
// preprocess_to_bin.py가 Python으로 한 번 전처리해 raw float32 NCHW .bin으로 저장해둔 것을
// 그대로 읽는다(계약은 node_agent/scripts/pytorch_run_once.py가 기대하는 바이트와 동일).
//
// 측정 스키마는 tests/perf/timing_schema.py의 TIMING_FIELDS/§11 JSON과 동일한 필드 이름을
// 쓴다(JSON 문자열은 이 파일 안에서 직접 조립 -- 이 저장소에 C++ JSON 라이브러리 선례가 없어
// 신규 의존성을 추가하지 않음, 필드 개수가 적어 수동 조립이 더 단순함).
//
// 사용법:
//   ./cat_dog_rdma_client --host <host_ip> --host-port <port> --image <preprocessed.bin>
//       --model <cat_dog_resnet18.pt> [--iterations 100] [--warmup 10] [--trace-id <id>]
//       [--output <result.json>] [--tls-ca ... --tls-cert ... --tls-key ...]
//
// §9 Cold Start(1회: alloc~session~transport~최초 추론) / Warm Run(반복: 입력전송~추론~출력
// 수신만) / 마지막에 자원 해제+전체 실행시간을 별도 레코드로 기록 -- run_phase 필드로 구분
// (tests/perf/timing_schema.py의 RunResult.run_phase와 동일 관례).
#include "resource_control.grpc.pb.h"
#include "accelerator_control.grpc.pb.h"
#include "tls_util.h"
#include "rdma_endpoint.h"
#include "log.h"
#include <grpcpp/grpcpp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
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

constexpr int32_t OP_TRT_ENGINE_EXECUTE = 2; // accelerator_backend.h AccelOpcode

void set_deadline(grpc::ClientContext& ctx, int timeout_ms = 10000) {
    ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(timeout_ms));
}

#define CHECK_STATUS(expr, label) do { \
        if (!(expr)) { std::cerr << "FAIL: " << label << "\n"; return 1; } \
    } while (0)

std::string read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

double elapsed_ms(std::chrono::steady_clock::time_point t0, std::chrono::steady_clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// tests/perf/timing_schema.py의 TIMING_FIELDS/RunResult와 동일한 필드만 담는다. 측정하지 않은
// 값은 std::nullopt -- JSON null로 직렬화된다("측정되지 않은 항목에 0을 넣지 않는다", §11).
struct TimingRecord {
    std::string run_id, mode = "RDMA_REAL", model, image, node_id, session_id, trace_id;
    std::string run_phase; // "cold_provision" | "warm" | "cold_release"
    int batch_size = 1;
    int iteration = 0;
    std::optional<double> host_connection, resource_discovery, resource_allocation, session_creation,
        transport_setup, command_rtt, preprocessing, input_transfer, gpu_preparation, inference,
        output_transfer, e2e_inference, resource_release, total_execution;
    std::optional<std::string> label;
    std::optional<double> confidence;
    bool success = true;
    std::string error;
    // §7 -- 실제로 확인한 값만 채운다. 이 클라이언트는 Real RDMA 빌드(ENABLE_MOCK_RDMA=OFF)로만
    // 컴파일되므로 transport_verified/allocation_real/inference_real은 compile-time 사실로 true.
    // gpu_execution_verified는 node_agent의 --accelerator-backend 값을 이 클라이언트가 알 수
    // 없으므로 compare_cat_dog.py가 accel_telemetry를 조회해 나중에 채운다(여기서는 null).
    bool transport_verified = true;
    bool allocation_real = true;
    bool inference_real = true;

    static std::string num_or_null(std::optional<double> v) {
        if (!v.has_value()) return "null";
        std::ostringstream ss; ss << *v; return ss.str();
    }
    static std::string str_or_null(const std::optional<std::string>& v) {
        if (!v.has_value()) return "null";
        return "\"" + *v + "\"";
    }

    std::string to_json() const {
        std::ostringstream j;
        j << "{"
          << "\"run_id\":\"" << run_id << "\","
          << "\"mode\":\"" << mode << "\","
          << "\"model\":\"" << model << "\","
          << "\"image\":\"" << image << "\","
          << "\"batch_size\":" << batch_size << ","
          << "\"iteration\":" << iteration << ","
          << "\"node_id\":\"" << node_id << "\","
          << "\"session_id\":\"" << session_id << "\","
          << "\"trace_id\":\"" << trace_id << "\","
          << "\"run_phase\":\"" << run_phase << "\","
          << "\"timings_ms\":{"
          << "\"host_connection\":" << num_or_null(host_connection) << ","
          << "\"resource_discovery\":" << num_or_null(resource_discovery) << ","
          << "\"resource_allocation\":" << num_or_null(resource_allocation) << ","
          << "\"session_creation\":" << num_or_null(session_creation) << ","
          << "\"transport_setup\":" << num_or_null(transport_setup) << ","
          << "\"command_rtt\":" << num_or_null(command_rtt) << ","
          << "\"preprocessing\":" << num_or_null(preprocessing) << ","
          << "\"input_transfer\":" << num_or_null(input_transfer) << ","
          << "\"gpu_preparation\":" << num_or_null(gpu_preparation) << ","
          << "\"inference\":" << num_or_null(inference) << ","
          << "\"output_transfer\":" << num_or_null(output_transfer) << ","
          << "\"e2e_inference\":" << num_or_null(e2e_inference) << ","
          << "\"resource_release\":" << num_or_null(resource_release) << ","
          << "\"total_execution\":" << num_or_null(total_execution)
          << "},"
          << "\"label\":" << str_or_null(label) << ","
          << "\"confidence\":" << num_or_null(confidence) << ","
          << "\"success\":" << (success ? "true" : "false") << ","
          << "\"error\":" << (error.empty() ? "null" : ("\"" + error + "\"")) << ","
          << "\"transport_mode\":\"" << mode << "\","
          << "\"transport_verified\":" << (transport_verified ? "true" : "false") << ","
          << "\"allocation_real\":" << (allocation_real ? "true" : "false") << ","
          << "\"inference_real\":" << (inference_real ? "true" : "false") << ","
          << "\"gpu_execution_verified\":null"
          << "}";
        return j.str();
    }
};

void classify_cat_dog(float logit_cat, float logit_dog, std::string& label, double& confidence_pct) {
    // clients/python/rdma_resource/models.py classify()와 동일한 softmax+argmax, class_names
    // 순서도 동일(["CAT","DOG"] -- MODEL_REGISTRY).
    double m = std::max(logit_cat, logit_dog);
    double e_cat = std::exp(logit_cat - m), e_dog = std::exp(logit_dog - m);
    double sum = e_cat + e_dog;
    double p_cat = e_cat / sum, p_dog = e_dog / sum;
    if (p_cat >= p_dog) { label = "CAT"; confidence_pct = p_cat * 100.0; }
    else { label = "DOG"; confidence_pct = p_dog * 100.0; }
}

} // namespace

int main(int argc, char** argv) {
    std::string host_ip, image_path, model_path, output_path, trace_id, run_id;
    int host_port = 50051;
    int iterations = 100, warmup = 10;
    int input_size = 224; // payload-size sweep (Task 2, 2026-11-20): square (1,3,H,H) input;
                           // default 224 keeps byte-for-byte existing behavior when omitted.
    TlsConfig tls;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--host") host_ip = next();
        else if (a == "--host-port") host_port = std::atoi(next().c_str());
        else if (a == "--image") image_path = next();
        else if (a == "--model") model_path = next();
        else if (a == "--iterations") iterations = std::atoi(next().c_str());
        else if (a == "--warmup") warmup = std::atoi(next().c_str());
        else if (a == "--trace-id") trace_id = next();
        else if (a == "--run-id") run_id = next();
        else if (a == "--output") output_path = next();
        else if (a == "--input-size") input_size = std::atoi(next().c_str());
        else if (a == "--tls-ca") tls.ca_path = next();
        else if (a == "--tls-cert") tls.cert_path = next();
        else if (a == "--tls-key") tls.key_path = next();
    }
    if (host_ip.empty() || image_path.empty() || model_path.empty()) {
        std::cerr << "Usage: cat_dog_rdma_client --host <ip> --host-port <port> "
                     "--image <preprocessed.bin> --model <cat_dog_resnet18.pt> "
                     "[--iterations 100] [--warmup 10] [--trace-id <id>] [--output <result.json>] "
                     "[--input-size 224]\n";
        return 1;
    }
    if (run_id.empty()) run_id = "run-" + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());

    // clients/python/rdma_resource/models.py MODEL_REGISTRY["cat_dog"].input_shape is (1,3,224,224)
    // by default; --input-size overrides H=W for the payload-size sweep (real_cuda_backend.cpp's
    // parse_pytorch_framework() already supports a "pytorch:N,C,H,W" framework-string suffix for
    // exactly this -- see AssetRegister below).
    const int kInputFloats = 1 * 3 * input_size * input_size;
    const int kOutputFloats = 2;                // [CAT_logit, DOG_logit] -- model output size never changes with input size (global avgpool before the FC head)

    std::string image_bytes = read_file_bytes(image_path);
    CHECK_STATUS(image_bytes.size() == static_cast<size_t>(kInputFloats) * sizeof(float),
                 "preprocessed image size mismatch -- run preprocess_to_bin.py first");
    std::string model_bytes = read_file_bytes(model_path);
    CHECK_STATUS(!model_bytes.empty(), "model file empty or not found: " << model_path);

    std::vector<TimingRecord> records;
    auto t_total0 = std::chrono::steady_clock::now();

    // --- Cold Start: channel/alloc/session/transport (한 번만) ---
    auto tc0 = std::chrono::steady_clock::now();
    auto host_channel = grpc::CreateChannel(host_ip + ":" + std::to_string(host_port), tls_util::channel_creds(tls));
    auto host_stub = rdma_resource::HostControlService::NewStub(host_channel);
    auto tc1 = std::chrono::steady_clock::now();

    rdma_resource::ResourceAllocRequest alloc_req;
    alloc_req.set_resource_type(rdma_resource::RESOURCE_GPU);
    alloc_req.set_count(1);
    alloc_req.set_trace_id(trace_id);
    rdma_resource::ResourceAllocReply alloc_reply;
    auto ta0 = std::chrono::steady_clock::now();
    { grpc::ClientContext ctx; set_deadline(ctx);
      grpc::Status st = host_stub->AllocateResource(&ctx, alloc_req, &alloc_reply);
      CHECK_STATUS(st.ok() && alloc_reply.status() == rdma_resource::STATUS_OK,
                   "AllocateResource(GPU): " << alloc_reply.message()); }
    auto ta1 = std::chrono::steady_clock::now();
    int alloc_id = alloc_reply.alloc_id();
    std::string node_ip = alloc_reply.node_ip();
    int node_grpc_port = alloc_reply.node_grpc_port();
    int node_rdma_port = alloc_reply.node_rdma_port();
    std::string ownership_key = alloc_reply.ownership_key();
    std::cout << "AllocateResource OK alloc_id=" << alloc_id << " node=" << node_ip << ":" << node_grpc_port << "\n";

    auto node_channel = grpc::CreateChannel(node_ip + ":" + std::to_string(node_grpc_port), tls_util::channel_creds(tls));
    auto accel_stub = rdma_resource::accel::AcceleratorControlService::NewStub(node_channel);

    rdma_resource::accel::SessionCreateRequest sc_req;
    sc_req.set_client_id("cat_dog_rdma_client");
    sc_req.set_accelerator_alloc_id(alloc_id);
    sc_req.set_backend_type(rdma_resource::accel::BACKEND_CUDA);
    sc_req.set_trace_id(trace_id);
    rdma_resource::accel::SessionCreateReply sc_reply;
    auto ts0 = std::chrono::steady_clock::now();
    { grpc::ClientContext ctx; set_deadline(ctx);
      grpc::Status st = accel_stub->SessionCreate(&ctx, sc_req, &sc_reply);
      CHECK_STATUS(st.ok() && sc_reply.status() == rdma_resource::STATUS_OK, "SessionCreate: " << sc_reply.message()); }
    auto ts1 = std::chrono::steady_clock::now();
    std::string session_id = sc_reply.session().session_id();
    std::string session_token = sc_reply.session_token();
    std::cout << "SessionCreate OK session_id=" << session_id << "\n";

    // 입력/출력 텐서 생성 + RDMA 바인드.
    std::string mem[2], tensor[2];
    const char* names[2] = {"input", "output"};
    const int sizes[2] = {kInputFloats, kOutputFloats};
    uint64_t remote_addr[2]; uint32_t rkey[2];
    for (int i = 0; i < 2; ++i) {
        rdma_resource::accel::MemoryAllocRequest ma_req;
        ma_req.set_session_id(session_id); ma_req.set_bytes(sizes[i] * sizeof(float)); ma_req.set_session_token(session_token);
        rdma_resource::accel::MemoryAllocReply ma_reply;
        { grpc::ClientContext ctx; set_deadline(ctx);
          grpc::Status st = accel_stub->MemoryAlloc(&ctx, ma_req, &ma_reply);
          CHECK_STATUS(st.ok() && ma_reply.status() == rdma_resource::STATUS_OK, "MemoryAlloc[" << names[i] << "]"); }
        mem[i] = ma_reply.memory_handle();

        rdma_resource::accel::TensorCreateRequest tc_req;
        tc_req.set_session_id(session_id); tc_req.set_memory_handle(mem[i]); tc_req.set_dtype("float32");
        if (i == 0) { tc_req.add_shape(1); tc_req.add_shape(3); tc_req.add_shape(input_size); tc_req.add_shape(input_size); }
        else { tc_req.add_shape(sizes[i]); }
        tc_req.set_session_token(session_token);
        rdma_resource::accel::TensorCreateReply tc_reply;
        { grpc::ClientContext ctx; set_deadline(ctx);
          grpc::Status st = accel_stub->TensorCreate(&ctx, tc_req, &tc_reply);
          CHECK_STATUS(st.ok() && tc_reply.status() == rdma_resource::STATUS_OK, "TensorCreate[" << names[i] << "]"); }
        tensor[i] = tc_reply.tensor_id();

        rdma_resource::accel::TensorRdmaBindRequest rb_req;
        rb_req.set_session_id(session_id); rb_req.set_tensor_id(tensor[i]); rb_req.set_session_token(session_token);
        rdma_resource::accel::TensorRdmaBindReply rb_reply;
        { grpc::ClientContext ctx; set_deadline(ctx);
          grpc::Status st = accel_stub->TensorRdmaBind(&ctx, rb_req, &rb_reply);
          CHECK_STATUS(st.ok() && rb_reply.status() == rdma_resource::STATUS_OK, "TensorRdmaBind[" << names[i] << "]"); }
        remote_addr[i] = rb_reply.remote_addr(); rkey[i] = rb_reply.rkey();
    }

    RdmaEndpoint ep;
    ep.rdma_init();
    auto tt0 = std::chrono::steady_clock::now();
    CHECK_STATUS(ep.rdma_connect(node_ip, node_rdma_port), "RDMA connect to node data plane");
    auto tt1 = std::chrono::steady_clock::now();
    std::cout << "RDMA transport (Real, ENABLE_MOCK_RDMA=OFF build) connected to " << node_ip << ":" << node_rdma_port << "\n";

    // AssetRegister(model) -- 한 번만 업로드, 이후 모든 반복이 재사용("Model Prepare" = command_rtt).
    rdma_resource::accel::AssetRegisterRequest ar_req;
    ar_req.set_session_id(session_id); ar_req.set_session_token(session_token);
    // input_size==224 keeps the exact previous framework string ("pytorch") so this change is a
    // no-op for every existing caller; any other size tells real_cuda_backend.cpp's
    // parse_pytorch_framework() to pass --input-shape through to pytorch_run_once.py.
    std::string framework = "pytorch";
    if (input_size != 224) {
        framework = "pytorch:1,3," + std::to_string(input_size) + "," + std::to_string(input_size);
    }
    ar_req.set_framework(framework); ar_req.set_blob(model_bytes);
    rdma_resource::accel::AssetRegisterReply ar_reply;
    auto tm0 = std::chrono::steady_clock::now();
    { grpc::ClientContext ctx; set_deadline(ctx, 30000); // 모델 업로드+검증 서브프로세스, 넉넉한 타임아웃
      grpc::Status st = accel_stub->AssetRegister(&ctx, ar_req, &ar_reply);
      CHECK_STATUS(st.ok() && ar_reply.status() == rdma_resource::STATUS_OK, "AssetRegister: " << ar_reply.message()); }
    auto tm1 = std::chrono::steady_clock::now();
    std::string asset_id = ar_reply.asset_id();
    std::cout << "AssetRegister OK asset_id=" << asset_id << "\n";

    std::string opaque(4, '\0');
    std::memcpy(&opaque[0], &OP_TRT_ENGINE_EXECUTE, 4);
    opaque += asset_id; // clients/python/accel_client.py execute_engine()와 동일 포맷

    // --- 반복 추론: warmup은 버리고(기록 안 함), 이후 iterations회를 "warm"으로 기록 ---
    std::string label; double confidence = 0.0;
    for (int it = 0; it < warmup + iterations; ++it) {
        bool is_warmup = it < warmup;
        auto te0 = std::chrono::steady_clock::now();
        // 모델 상주(daemon) 모드(2026-11-20)에서는 model_load_ms(= gpu_preparation_ms)가 그
        // engine의 "첫" Execute 호출에만 실린다(§11, 측정 안 된 값에 0을 넣지 않음) -- 이전
        // 호출에서 받은 값이 이번 호출의 기록으로 새어 들어가지 않도록 매 반복 시작 시 비운다.
        // (daemon 도입 전에는 매 호출마다 항상 다시 채워졌으므로 이 버그가 드러나지 않았다.)
        std::optional<double> gpu_preparation_ms;

        auto ti0 = std::chrono::steady_clock::now();
        bool wr_ok = ep.rdma_write(const_cast<char*>(image_bytes.data()), remote_addr[0], rkey[0], image_bytes.size());
        rdma_resource::accel::TensorCommitH2DReply ch_reply; bool ch_ok = false;
        if (wr_ok) {
            rdma_resource::accel::TensorCommitH2DRequest c_req;
            c_req.set_session_id(session_id); c_req.set_tensor_id(tensor[0]); c_req.set_session_token(session_token);
            grpc::ClientContext ctx; set_deadline(ctx);
            grpc::Status st = accel_stub->TensorCommitH2D(&ctx, c_req, &ch_reply);
            ch_ok = st.ok() && ch_reply.status() == rdma_resource::STATUS_OK;
        }
        auto ti1 = std::chrono::steady_clock::now();

        rdma_resource::accel::ExecuteRequest ex_req;
        ex_req.set_session_id(session_id); ex_req.set_opaque_descriptor(opaque);
        ex_req.add_input_tensor_ids(tensor[0]); ex_req.add_output_tensor_ids(tensor[1]);
        ex_req.set_session_token(session_token); ex_req.set_trace_id(trace_id);
        rdma_resource::accel::ExecuteReply ex_reply;
        auto tx0 = std::chrono::steady_clock::now();
        bool ex_ok = false;
        if (wr_ok && ch_ok) {
            grpc::ClientContext ctx; set_deadline(ctx, 15000);
            grpc::Status st = accel_stub->Execute(&ctx, ex_req, &ex_reply);
            ex_ok = st.ok() && ex_reply.status() == rdma_resource::STATUS_OK;
            if (ex_ok && ex_reply.has_gpu_preparation_ms()) gpu_preparation_ms = ex_reply.gpu_preparation_ms();
        }
        rdma_resource::accel::SynchronizeRequest sy_req; sy_req.set_session_id(session_id); sy_req.set_session_token(session_token);
        rdma_resource::accel::SynchronizeReply sy_reply; bool sy_ok = false;
        if (ex_ok) {
            grpc::ClientContext ctx; set_deadline(ctx);
            grpc::Status st = accel_stub->Synchronize(&ctx, sy_req, &sy_reply);
            sy_ok = st.ok() && sy_reply.status() == rdma_resource::STATUS_OK;
        }
        auto tx1 = std::chrono::steady_clock::now();

        auto to0 = std::chrono::steady_clock::now();
        std::vector<float> vout(kOutputFloats, 0.0f);
        bool fetch_ok = false, read_ok = false;
        if (sy_ok) {
            rdma_resource::accel::TensorFetchD2HRequest f_req;
            f_req.set_session_id(session_id); f_req.set_tensor_id(tensor[1]); f_req.set_session_token(session_token);
            rdma_resource::accel::TensorFetchD2HReply f_reply;
            grpc::ClientContext ctx; set_deadline(ctx);
            grpc::Status st = accel_stub->TensorFetchD2H(&ctx, f_req, &f_reply);
            fetch_ok = st.ok() && f_reply.status() == rdma_resource::STATUS_OK;
            if (fetch_ok) read_ok = ep.rdma_read(vout.data(), remote_addr[1], rkey[1], vout.size() * sizeof(float));
        }
        auto to1 = std::chrono::steady_clock::now();
        auto te1 = std::chrono::steady_clock::now();

        bool ok = wr_ok && ch_ok && ex_ok && sy_ok && fetch_ok && read_ok;
        if (ok) classify_cat_dog(vout[0], vout[1], label, confidence);

        if (is_warmup) continue; // §10 Warmup 반복은 기록하지 않음

        TimingRecord rec;
        rec.run_id = run_id; rec.model = "cat_dog"; rec.image = image_path; rec.node_id = node_ip;
        rec.session_id = session_id; rec.trace_id = trace_id; rec.run_phase = "warm";
        rec.iteration = it - warmup + 1;
        rec.input_transfer = elapsed_ms(ti0, ti1);
        rec.inference = elapsed_ms(tx0, tx1);
        rec.gpu_preparation = gpu_preparation_ms; // 측정 안 됐으면 nullopt 그대로(JSON null)
        rec.output_transfer = elapsed_ms(to0, to1);
        rec.e2e_inference = elapsed_ms(te0, te1); // T12: 입력전송 시작 ~ 결과 수신까지 전체
        rec.success = ok;
        if (!ok) rec.error = "one or more RPC/RDMA steps failed in this iteration";
        if (ok) { rec.label = label; rec.confidence = confidence; }
        records.push_back(rec);
    }
    std::cout << "warm iterations recorded=" << records.size() << " (warmup discarded=" << warmup << ")\n";

    // --- Cold Start 레코드(최초 1회 수치, 반복 루프보다 먼저 측정된 값들을 모아 기록) ---
    {
        TimingRecord rec;
        rec.run_id = run_id; rec.model = "cat_dog"; rec.image = image_path; rec.node_id = node_ip;
        rec.session_id = session_id; rec.trace_id = trace_id; rec.run_phase = "cold_provision";
        rec.iteration = 0;
        rec.host_connection = elapsed_ms(tc0, tc1);
        rec.resource_allocation = elapsed_ms(ta0, ta1);
        rec.session_creation = elapsed_ms(ts0, ts1);
        rec.transport_setup = elapsed_ms(tt0, tt1);
        rec.command_rtt = elapsed_ms(tm0, tm1); // AssetRegister(Model Prepare)
        rec.success = true;
        records.insert(records.begin(), rec); // 맨 앞에 — 읽는 사람이 cold->warm 순서로 보게
    }

    // --- 정리: TensorRelease x2 -> AssetRelease -> SessionRelease -> FreeResource ---
    auto tr0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 2; ++i) {
        rdma_resource::accel::TensorReleaseRequest tr_req;
        tr_req.set_session_id(session_id); tr_req.set_tensor_id(tensor[i]); tr_req.set_session_token(session_token);
        rdma_resource::accel::TensorReleaseReply tr_reply;
        grpc::ClientContext ctx; set_deadline(ctx);
        accel_stub->TensorRelease(&ctx, tr_req, &tr_reply);
    }
    rdma_resource::accel::AssetReleaseRequest asr_req;
    asr_req.set_session_id(session_id); asr_req.set_session_token(session_token); asr_req.set_asset_id(asset_id);
    rdma_resource::accel::AssetReleaseReply asr_reply;
    { grpc::ClientContext ctx; set_deadline(ctx); accel_stub->AssetRelease(&ctx, asr_req, &asr_reply); }

    rdma_resource::accel::SessionReleaseRequest sr_req;
    sr_req.set_session_id(session_id); sr_req.set_session_token(session_token);
    rdma_resource::accel::SessionReleaseReply sr_reply;
    { grpc::ClientContext ctx; set_deadline(ctx); accel_stub->SessionRelease(&ctx, sr_req, &sr_reply); }

    rdma_resource::ResourceFreeRequest free_req;
    free_req.set_alloc_id(alloc_id); free_req.set_ownership_key(ownership_key); free_req.set_trace_id(trace_id);
    rdma_resource::ResourceFreeReply free_reply;
    { grpc::ClientContext ctx; set_deadline(ctx); host_stub->FreeResource(&ctx, free_req, &free_reply); }
    auto tr1 = std::chrono::steady_clock::now();
    ep.rdma_cleanup();
    std::cout << "cleanup done\n";

    auto t_total1 = std::chrono::steady_clock::now();
    {
        TimingRecord rec;
        rec.run_id = run_id; rec.model = "cat_dog"; rec.image = image_path; rec.node_id = node_ip;
        rec.session_id = session_id; rec.trace_id = trace_id; rec.run_phase = "cold_release";
        rec.iteration = iterations + 1;
        rec.resource_release = elapsed_ms(tr0, tr1);
        rec.total_execution = elapsed_ms(t_total0, t_total1);
        rec.success = true;
        records.push_back(rec);
    }

    std::ostringstream out;
    out << "[";
    for (size_t i = 0; i < records.size(); ++i) { if (i) out << ","; out << records[i].to_json(); }
    out << "]";
    if (output_path.empty()) {
        std::cout << out.str() << "\n";
    } else {
        std::ofstream f(output_path);
        f << out.str();
        std::cout << "wrote " << records.size() << " records to " << output_path << "\n";
    }
    return 0;
}
