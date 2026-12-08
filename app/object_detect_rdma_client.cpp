// object_detect_rdma_client: Object Detection & Localization E2E 테스트를 RDMA Real
// (ENABLE_MOCK_RDMA=OFF) 빌드로 실행하는 C++ 클라이언트. app/cat_dog_rdma_client.cpp(분류기)와
// 거의 동일한 구조/RPC 흐름(AllocateResource -> SessionCreate -> MemoryAlloc+TensorCreate ->
// TensorRdmaBind -> RDMA WRITE/READ -> TensorCommitH2D/TensorFetchD2H -> Execute -> Synchronize ->
// TensorRelease -> SessionRelease -> FreeResource)을 그대로 쓰되, 다음 두 가지만 다르다:
//   1. 입력 텐서가 (1,3,224,224)가 아니라 (1,3,320,320) float32 -- tests/e2e/object_detect/
//      scripts/export_model.py가 내보낸 torchvision Faster R-CNN(MobileNetV3-Large-320 FPN)
//      모델의 입력 크기.
//   2. AssetRegister의 framework 문자열이 "pytorch"가 아니라 "pytorch:1,3,320,320" --
//      accelerator_runtime/src/real_cuda_backend.cpp의 parse_pytorch_framework()가 이 접미사를
//      읽어 node_agent/scripts/pytorch_run_once.py에 --input-shape로 전달한다(AssetEntry.
//      framework는 원래부터 "carried through unvalidated -- purely informational"이라 이렇게
//      확장해도 기존 "pytorch"/"tensorrt" 호출자는 전혀 영향받지 않음).
// 출력은 분류기의 2-float logits가 아니라 (TOP_K=20, 6) float32 = [x1,y1,x2,y2,score,label] x 20
// (점수 내림차순, 실제 검출 수가 TOP_K보다 적으면 나머지는 0으로 채워짐 -- export_model.py 참고).
// label은 COCO category id(float로 캐스팅됨) -- kCocoCategories가 그 정확한 91개 목록(추측 아님,
// FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1.meta["categories"]에서 그대로 복사)으로
// 이름으로 변환한다.
#include "resource_control.grpc.pb.h"
#include "accelerator_control.grpc.pb.h"
#include "tls_util.h"
#include "rdma_endpoint.h"
#include "log.h"
#include <grpcpp/grpcpp.h>
#include <algorithm>
#include <array>
#include <chrono>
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
constexpr int kTopK = 20; // tests/e2e/object_detect/scripts/export_model.py TOP_K와 동일

// FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1.meta["categories"]에서 그대로 읽어온
// 91개 목록(실측, 추측 아님) -- tests/e2e/object_detect/scripts/export_model.py가 쓰는 것과
// 동일한 label index -> 이름 매핑.
const std::array<const char*, 91> kCocoCategories = {
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "N/A", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "N/A",
    "backpack", "umbrella", "N/A", "N/A", "handbag", "tie", "suitcase", "frisbee", "skis",
    "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "N/A", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "couch", "potted plant", "bed", "N/A", "dining table", "N/A", "N/A", "toilet",
    "N/A", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "N/A", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
};

std::string coco_name(float label) {
    int idx = static_cast<int>(label + 0.5f);
    if (idx < 0 || idx >= static_cast<int>(kCocoCategories.size())) return "id=" + std::to_string(idx);
    return kCocoCategories[idx];
}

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

// app/cat_dog_rdma_client.cpp의 TimingRecord와 완전히 동일한 스키마(tests/perf/timing_schema.py
// TIMING_FIELDS/RunResult) -- compare_cat_dog.py/perf_db가 모델 종류와 무관하게 그대로 읽는다.
struct TimingRecord {
    std::string run_id, mode = "RDMA_REAL", model, image, node_id, session_id, trace_id;
    std::string run_phase;
    int batch_size = 1;
    int iteration = 0;
    std::optional<double> host_connection, resource_discovery, resource_allocation, session_creation,
        transport_setup, command_rtt, preprocessing, input_transfer, gpu_preparation, inference,
        output_transfer, e2e_inference, resource_release, total_execution;
    std::optional<std::string> label;
    std::optional<double> confidence;
    bool success = true;
    std::string error;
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

// (TOP_K,6) 출력 중 score>0인 행만 실제 검출로 취급(zero-padding된 빈 행 제외) -- 점수 내림차순
// 정렬은 모델이 이미 보장(export_model.py), 여기서는 그대로 믿고 맨 앞(최고 점수) 1건만 요약으로
// 쓴다.
struct Detection { float x1, y1, x2, y2, score, label; };

std::vector<Detection> parse_detections(const std::vector<float>& raw) {
    std::vector<Detection> out;
    for (size_t i = 0; i + 5 < raw.size(); i += 6) {
        if (raw[i + 4] <= 0.0f) continue; // score<=0 -- zero-padded, 실제 검출 아님
        out.push_back({raw[i], raw[i + 1], raw[i + 2], raw[i + 3], raw[i + 4], raw[i + 5]});
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string host_ip, image_path, model_path, output_path, trace_id, run_id;
    int host_port = 50051;
    int iterations = 100, warmup = 10;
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
        else if (a == "--tls-ca") tls.ca_path = next();
        else if (a == "--tls-cert") tls.cert_path = next();
        else if (a == "--tls-key") tls.key_path = next();
    }
    if (host_ip.empty() || image_path.empty() || model_path.empty()) {
        std::cerr << "Usage: object_detect_rdma_client --host <ip> --host-port <port> "
                     "--image <preprocessed.bin> --model <object_detect_fasterrcnn.pt> "
                     "[--iterations 100] [--warmup 10] [--trace-id <id>] [--output <result.json>]\n";
        return 1;
    }
    if (run_id.empty()) run_id = "run-" + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());

    const int kInputFloats = 1 * 3 * 320 * 320; // clients/python/rdma_resource/models.py MODEL_REGISTRY["object_detect"].input_shape
    const int kOutputFloats = kTopK * 6;        // [x1,y1,x2,y2,score,label] x kTopK

    std::string image_bytes = read_file_bytes(image_path);
    CHECK_STATUS(image_bytes.size() == static_cast<size_t>(kInputFloats) * sizeof(float),
                 "preprocessed image size mismatch -- run preprocess_to_bin.py --model object_detect first");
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
    sc_req.set_client_id("object_detect_rdma_client");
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
        if (i == 0) { tc_req.add_shape(1); tc_req.add_shape(3); tc_req.add_shape(320); tc_req.add_shape(320); }
        else { tc_req.add_shape(kTopK); tc_req.add_shape(6); }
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

    // AssetRegister(model) -- "pytorch:1,3,320,320": real_cuda_backend.cpp의
    // parse_pytorch_framework()가 이 접미사를 읽어 pytorch_run_once.py에 --input-shape로 전달.
    rdma_resource::accel::AssetRegisterRequest ar_req;
    ar_req.set_session_id(session_id); ar_req.set_session_token(session_token);
    ar_req.set_framework("pytorch:1,3,320,320"); ar_req.set_blob(model_bytes);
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
    std::optional<double> gpu_preparation_ms; // ExecuteReply.gpu_preparation_ms(PERF-08 후속) -- pytorch만, 측정 성공시만
    for (int it = 0; it < warmup + iterations; ++it) {
        bool is_warmup = it < warmup;
        auto te0 = std::chrono::steady_clock::now();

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
        std::vector<Detection> detections;
        if (ok) detections = parse_detections(vout);

        if (!is_warmup) {
            TimingRecord rec;
            rec.run_id = run_id; rec.model = "object_detect"; rec.image = image_path; rec.node_id = node_ip;
            rec.session_id = session_id; rec.trace_id = trace_id; rec.run_phase = "warm";
            rec.iteration = it - warmup + 1;
            rec.input_transfer = elapsed_ms(ti0, ti1);
            rec.inference = elapsed_ms(tx0, tx1);
            rec.gpu_preparation = gpu_preparation_ms;
            rec.output_transfer = elapsed_ms(to0, to1);
            rec.e2e_inference = elapsed_ms(te0, te1);
            rec.success = ok;
            if (!ok) rec.error = "one or more RPC/RDMA steps failed in this iteration";
            if (ok && !detections.empty()) {
                rec.label = coco_name(detections[0].label) + " (+" + std::to_string(detections.size() - 1) + " more)";
                rec.confidence = detections[0].score * 100.0;
            } else if (ok) {
                rec.label = "(no detections above threshold)";
                rec.confidence = 0.0;
            }
            records.push_back(rec);
        }
        if (it == warmup && ok) { // 첫 warm iteration에서만 실제 검출 결과를 콘솔에 출력
            std::cout << "detections (top " << detections.size() << "):\n";
            for (const auto& d : detections) {
                std::cout << "  " << coco_name(d.label) << " score=" << d.score
                          << " box=(" << d.x1 << "," << d.y1 << "," << d.x2 << "," << d.y2 << ")\n";
            }
        }
    }
    std::cout << "warm iterations recorded=" << records.size() << " (warmup discarded=" << warmup << ")\n";

    // --- Cold Start 레코드(최초 1회 수치, 반복 루프보다 먼저 측정된 값들을 모아 기록) ---
    {
        TimingRecord rec;
        rec.run_id = run_id; rec.model = "object_detect"; rec.image = image_path; rec.node_id = node_ip;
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
        rec.run_id = run_id; rec.model = "object_detect"; rec.image = image_path; rec.node_id = node_ip;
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
