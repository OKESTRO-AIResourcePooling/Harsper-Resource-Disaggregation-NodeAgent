// cmd_rtt_client: 공인인증 성능평가 cmd-rtt 테스트 -- 3단계(check/run/report)로 동작한다.
//
//   --mode check  : Host Agent<->Node Agent의 연결 상태와 Node Agent의 GPU가 명령 전달
//                    대상으로 실제 등록되어 있음을 확인한다 -- (1) GetResourceStatus로
//                    node alive 확인, (2) AllocateResource(GPU,1)->FreeResource 왕복으로
//                    "보고된 숫자"가 아니라 실제 할당 가능함을 증명, (3) cmd-rtt RDMA 채널에
//                    직접 connect 후 1회 ping으로 RDMA Data Plane 명령 채널 자체가 응답하는지
//                    확인.
//   --mode run    : Client가 RDMA NIC으로 Data Plane에 명령을 반복 전달하고 Node Agent가
//                    응답하는 전체 과정을 반복(기본 10000회, --iterations로 조정)하면서,
//                    회차별 명령 전송 시각/응답 수신 시각(μs, 벽시계)과 왕복 지연시간(μs)을
//                    CSV로 기록한다. 판정은 하지 않는다 (report의 역할).
//   --mode report : run이 만든 CSV를 읽어 회차별 왕복 지연시간과 평균/백분위수(min/avg/max/
//                    stddev, p50/p85/p90/p95/p99)를 계산해 출력한다. PASS/FAIL 판정은 하지
//                    않는다 -- 측정값만 보고한다.
//
// 측정 대상 Node Agent는 --cmd-rtt-port로 미리 활성화된 echo 응답 기능이 있어야 한다
// (node_agent --cmd-rtt-port <port>, 기본 비활성 -- 기존 운영 경로에는 영향 없음,
// middleware/src/rdma_endpoint.cpp의 enable_echo_responder() 참고).
//
// 측정 구간(사용자 확정): client가 RDMA NIC으로 명령을 보내는 시점(ibv_post_send 직전)부터
// Node Agent가 응답하고 client가 그 결과를 받아들이는 시점(RECV completion을 poll한 순간)
// 까지. gRPC Control Plane은 경유하지 않는다 -- RdmaEndpoint::rdma_ping()은 호출마다
// 메모리를 등록/해제하지 않고, cq_poll_loop() 백그라운드 스레드(최대 200us idle-poll
// sleep)도 거치지 않고 자신의 CQ를 직접 busy-poll한다.
//
// Usage:
//   cmd_rtt_client --mode check --host <host_ip> [--host-port 15000] \
//                  --node-ip <node_ip> --cmd-rtt-port <port> \
//                  [--msg-size 64] [--timeout-ms 1000] \
//                  [--tls-ca <ca.crt> --tls-cert <client.crt> --tls-key <client.key>]
//
//   cmd_rtt_client --mode run --host <host_ip> [--host-port 15000] \
//                  --node-ip <node_ip> --cmd-rtt-port <port> \
//                  [--iterations 10000] [--warmup 100] [--msg-size 64] [--timeout-ms 1000] \
//                  --csv-out <path> \
//                  [--tls-ca <ca.crt> --tls-cert <client.crt> --tls-key <client.key>]
//
//   cmd_rtt_client --mode report --csv-in <path> [--json-out <path>]
//
// 종료 코드: 0 = 정상 완료, 1 = 실행 오류(파일 없음/읽기 실패/성공한 ping 0개 등).
#include "resource_control.grpc.pb.h"
#include "tls_util.h"
#include "log.h"
#include "rdma_endpoint.h"
#include <grpcpp/grpcpp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

void set_deadline(grpc::ClientContext& ctx, int timeout_ms = 5000) {
    ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::milliseconds(timeout_ms));
}

void print_usage() {
    std::cout <<
        "Usage:\n"
        "  cmd_rtt_client --mode check --host <ip> [--host-port 15000] --node-ip <ip> "
        "--cmd-rtt-port <port> [--msg-size 64] [--timeout-ms 1000] [--tls-ca.. --tls-cert.. --tls-key..]\n"
        "  cmd_rtt_client --mode run --host <ip> [--host-port 15000] --node-ip <ip> "
        "--cmd-rtt-port <port> [--iterations 10000] [--warmup 100] [--msg-size 64] "
        "[--pipeline-window 1] [--timeout-ms 1000] --csv-out <path> "
        "[--tls-ca.. --tls-cert.. --tls-key..]\n"
        "    --pipeline-window N (WBS CERT-02, >=2): 논문 Async-with-Outstanding-Request 검증 -- "
        "N개 요청을 동시에 outstanding 상태로 유지하며 파이프라인. 대상 node_agent가 "
        "--cmd-rtt-window N 이상으로 켜져 있어야 함.\n"
        "  cmd_rtt_client --mode report --csv-in <path> [--json-out <path>]\n";
}

// p/100 분위, 선형보간 -- monitoring/backend/app/perf_stats.py의 percentile()과 동일한
// 알고리즘(import는 하지 않음, 이 프로젝트의 기존 관례). `sorted_us`는 오름차순 정렬.
double percentile(const std::vector<double>& sorted_us, double p) {
    if (sorted_us.empty()) return 0.0;
    if (sorted_us.size() == 1) return sorted_us[0];
    double idx = (p / 100.0) * static_cast<double>(sorted_us.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = static_cast<size_t>(std::ceil(idx));
    if (hi >= sorted_us.size()) hi = sorted_us.size() - 1;
    double frac = idx - static_cast<double>(lo);
    return sorted_us[lo] + frac * (sorted_us[hi] - sorted_us[lo]);
}

// steady_clock 기준 하나(ref_steady/ref_wall)로, 측정 루프 안에서 잰 steady_clock 시각을
// system_clock(벽시계) μs로 역산한다 -- 핫루프에 system_clock::now() 호출을 추가하면 그
// 자체가 수십 us 급 추가 오버헤드가 되어 측정치를 왜곡하므로, 기준점만 한 번 잡고 이후는
// steady_clock 차이만으로 환산한다.
int64_t to_wall_us(const std::chrono::steady_clock::time_point& ref_steady,
                    const std::chrono::system_clock::time_point& ref_wall,
                    const std::chrono::steady_clock::time_point& ts) {
    auto delta = ts - ref_steady;
    auto wall = ref_wall + std::chrono::duration_cast<std::chrono::system_clock::duration>(delta);
    return std::chrono::duration_cast<std::chrono::microseconds>(wall.time_since_epoch()).count();
}

// --- mode: check -----------------------------------------------------------
int do_check(const std::string& host, int host_port, const std::string& node_ip, int cmd_rtt_port,
             size_t msg_size, int timeout_ms, const TlsConfig& tls) {
    bool ok = true;

    auto channel = grpc::CreateChannel(host + ":" + std::to_string(host_port), tls_util::channel_creds(tls));
    auto stub = rdma_resource::HostControlService::NewStub(channel);

    // (1) Host Agent <-> Node Agent 연결 상태 확인.
    rdma_resource::ResourceStatusRequest sreq;
    rdma_resource::ResourceStatusReply sreply;
    {
        grpc::ClientContext ctx;
        set_deadline(ctx);
        grpc::Status st = stub->GetResourceStatus(&ctx, sreq, &sreply);
        if (!st.ok()) {
            std::cerr << "[CHECK 1/3] FAIL: GetResourceStatus RPC 실패: " << st.error_message() << "\n";
            return 1;
        }
    }
    const rdma_resource::NodeStatus* node = nullptr;
    for (const auto& n : sreply.nodes()) {
        if (n.node_ip() == node_ip) { node = &n; break; }
    }
    if (!node) {
        std::cerr << "[CHECK 1/3] FAIL: node_ip=" << node_ip << " 가 Host에 등록되어 있지 않음\n";
        return 1;
    }
    std::cout << "[CHECK 1/3] Host<->Node 연결 상태: node_ip=" << node_ip
              << " alive=" << (node->alive() ? "yes" : "NO")
              << " node_rdma_port=" << node->node_rdma_port() << " -> "
              << (node->alive() ? "OK" : "FAIL") << "\n";
    ok = ok && node->alive();

    // (2) Node Agent의 GPU가 명령 전달 대상으로 등록되어 있음을 확인한다. 1차 증거는
    // 이 node_ip 전용 필드(node->gpu_count(), 실제로는 "가용(free) 개수"지만 0보다 크면
    // 이 노드에 할당 가능한 GPU가 등록돼 있다는 뜻 -- host_agent.cpp의
    // set_gpu_count(n.gpu_free)). AllocateResource는 어떤 노드에 배치할지 Host 스케줄러가
    // 정하고 요청 시점에 특정 노드를 지정하는 필드가 proto에 없어(resource_control.proto
    // ResourceAllocRequest), 이 node_ip로 반드시 오지 않을 수 있다 -- 그래서 보조 증거로만
    // 쓴다(할당 경로 자체가 end-to-end로 살아있는지).
    bool gpu_registered = node->gpu_count() > 0;
    std::cout << "[CHECK 2/3] GPU 등록 확인: node_ip=" << node_ip << " gpu_free=" << node->gpu_count()
              << " -> " << (gpu_registered ? "OK (등록됨)" : "FAIL (gpu_free=0)") << "\n";

    rdma_resource::ResourceAllocRequest areq;
    areq.set_resource_type(rdma_resource::RESOURCE_GPU);
    areq.set_count(1);
    rdma_resource::ResourceAllocReply areply;
    {
        grpc::ClientContext ctx;
        set_deadline(ctx);
        stub->AllocateResource(&ctx, areq, &areply);
    }
    bool alloc_path_ok = areply.status() == rdma_resource::STATUS_OK;
    if (alloc_path_ok) {
        std::cout << "  (보조 확인) AllocateResource(GPU) 성공 alloc_id=" << areply.alloc_id()
                  << " -> 실제 배치된 node_ip=" << areply.node_ip()
                  << (areply.node_ip() == node_ip ? " (대상 노드와 일치)"
                                                   : " (Host 스케줄러가 다른 노드를 선택 -- 자원 풀 전체는 정상)")
                  << ", 즉시 해제\n";
        rdma_resource::ResourceFreeRequest freq;
        freq.set_alloc_id(areply.alloc_id());
        freq.set_ownership_key(areply.ownership_key());
        rdma_resource::ResourceFreeReply frep;
        grpc::ClientContext ctx2;
        set_deadline(ctx2);
        stub->FreeResource(&ctx2, freq, &frep);
        if (frep.status() != rdma_resource::STATUS_OK) {
            std::cerr << "  WARN: FreeResource 정리 실패 (alloc_id=" << areply.alloc_id()
                      << "): " << frep.message() << " -- 수동 확인 필요\n";
        }
    } else {
        std::cerr << "  (보조 확인) WARN: AllocateResource(GPU) 실패: " << areply.message() << "\n";
    }
    bool gpu_ok = gpu_registered && alloc_path_ok;
    ok = ok && gpu_ok;

    // (3) RDMA Data Plane 명령 채널(cmd-rtt) 연결 상태 확인 -- gRPC가 아니라 실제 RDMA NIC
    // 경로로 connect 후 1회 ping을 보내 echo 응답을 직접 받는다.
    bool rdma_ok = false;
    {
        RdmaEndpoint ep;
        ep.rdma_init();
        if (ep.rdma_connect(node_ip, cmd_rtt_port)) {
            ep.rdma_disable_background_cq_thread();
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            if (ep.rdma_ping_prepare(msg_size)) {
                std::chrono::steady_clock::time_point ts, tr;
                rdma_ok = ep.rdma_ping(0, ts, tr, timeout_ms);
                ep.rdma_ping_cleanup();
            }
        }
        ep.rdma_cleanup();
    }
    std::cout << "[CHECK 3/3] RDMA 명령 채널(cmd-rtt) 연결 확인: " << node_ip << ":" << cmd_rtt_port
              << " -> " << (rdma_ok ? "OK (echo 응답 수신)" : "FAIL") << "\n";
    ok = ok && rdma_ok;

    std::cout << (ok ? "\nCHECK RESULT: PASS -- 연결 상태와 GPU 명령 전달 대상 등록 모두 확인됨\n"
                      : "\nCHECK RESULT: FAIL\n");
    return ok ? 0 : 1;
}

// --- mode: run ---------------------------------------------------------
int do_run(const std::string& host, int host_port, const std::string& node_ip, int cmd_rtt_port,
           int iterations, int warmup, size_t msg_size, int timeout_ms, const std::string& csv_out,
           const TlsConfig& tls) {
    if (csv_out.empty()) {
        std::cerr << "FAIL: --mode run requires --csv-out\n";
        return 1;
    }

    // 정보용(블로킹 아님): 이 run이 어느 노드의 GPU 자원 풀을 대상으로 하는지 로그에 남긴다.
    {
        auto channel = grpc::CreateChannel(host + ":" + std::to_string(host_port), tls_util::channel_creds(tls));
        auto stub = rdma_resource::HostControlService::NewStub(channel);
        rdma_resource::ResourceStatusRequest sreq;
        rdma_resource::ResourceStatusReply sreply;
        grpc::ClientContext ctx;
        set_deadline(ctx);
        if (stub->GetResourceStatus(&ctx, sreq, &sreply).ok()) {
            for (const auto& n : sreply.nodes()) {
                if (n.node_ip() == node_ip) {
                    std::cout << "RUN 대상: node_ip=" << node_ip << " gpu_free=" << n.gpu_count()
                              << " (명령 전달 대상 GPU 자원 풀)\n";
                    break;
                }
            }
        }
    }

    RdmaEndpoint ep;
    ep.rdma_init();
    if (!ep.rdma_connect(node_ip, cmd_rtt_port)) {
        std::cerr << "FAIL: RDMA connect to " << node_ip << ":" << cmd_rtt_port << " failed "
                     "(node_agent가 --cmd-rtt-port로 echo responder를 켜고 있는지 확인)\n";
        return 1;
    }
    ep.rdma_disable_background_cq_thread();
    // rdma_connect()가 성공해도 서버(Node Agent) 쪽 echo 워커 스레드가 아직 첫 recv를
    // 포스트하지 못했을 수 있다 -- 그 틈에 ping을 먼저 보내면 RNR NAK가 반복되다 QP가
    // ERROR 상태로 빠진다(IB spec상 RNR retry 소진은 치명적 QP 에러). 측정 루프에는 전혀
    // 포함되지 않는, 연결 수립 직후의 일회성 정착 대기일 뿐이다.
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    if (!ep.rdma_ping_prepare(msg_size)) {
        std::cerr << "FAIL: rdma_ping_prepare failed\n";
        return 1;
    }

    std::cout << "RUN 시작: node=" << node_ip << ":" << cmd_rtt_port << " msg_size=" << msg_size
              << " warmup=" << warmup << " iterations=" << iterations << "\n";

    for (int i = 0; i < warmup; ++i) {
        std::chrono::steady_clock::time_point ts, tr;
        if (!ep.rdma_ping(static_cast<uint64_t>(i), ts, tr, timeout_ms)) {
            std::cerr << "FAIL: warmup ping #" << i << " failed/timed out\n";
            ep.rdma_ping_cleanup();
            ep.rdma_cleanup();
            return 1;
        }
    }

    auto steady_ref = std::chrono::steady_clock::now();
    auto wall_ref = std::chrono::system_clock::now();

    std::ofstream csv(csv_out);
    if (!csv) {
        std::cerr << "FAIL: failed to open --csv-out " << csv_out << " for writing\n";
        ep.rdma_ping_cleanup();
        ep.rdma_cleanup();
        return 1;
    }
    csv << "seq,send_ts_us,recv_ts_us,rtt_us,status\n";

    struct PreviewRow { int seq; int64_t send_us, recv_us; double rtt_us; };
    std::vector<PreviewRow> preview; // 콘솔 확인용 -- 처음/끝 N개만 보관
    int success = 0, failed = 0, consecutive_failures = 0;
    bool aborted = false;

    for (int i = 0; i < iterations; ++i) {
        std::chrono::steady_clock::time_point ts, tr;
        bool ok = ep.rdma_ping(static_cast<uint64_t>(i), ts, tr, timeout_ms);
        if (ok) {
            int64_t send_us = to_wall_us(steady_ref, wall_ref, ts);
            int64_t recv_us = to_wall_us(steady_ref, wall_ref, tr);
            double rtt_us = std::chrono::duration<double, std::micro>(tr - ts).count();
            csv << i << "," << send_us << "," << recv_us << "," << rtt_us << ",OK\n";
            if (preview.size() < 5 || true) preview.push_back({i, send_us, recv_us, rtt_us});
            ++success;
            consecutive_failures = 0;
        } else {
            csv << i << ",,,,FAIL\n";
            ++failed;
            // RDMA RC QP 에러(예: RNR retry 소진)는 1회성 재시도로 복구되지 않는 치명적
            // 상태(IB spec) -- 연속 실패는 그 이후의 flush 에러일 뿐이므로, 남은 횟수를
            // 전부 돌며 로그만 쌓기보다 일찍 중단한다. 단발성 타임아웃은 계속 진행한다.
            if (++consecutive_failures >= 3) {
                std::cerr << "FAIL: " << consecutive_failures << " 연속 ping 실패, 측정 중단 (iteration "
                          << i << "/" << iterations << ")\n";
                aborted = true;
                break;
            }
        }
    }

    ep.rdma_ping_cleanup();
    ep.rdma_cleanup();
    csv.close();

    // 콘솔에서 "회차별 명령 전송 시각/응답 수신 시각이 μs 단위로 기록되는지"를 바로 확인할
    // 수 있도록 처음/끝 샘플을 보여준다 (전체는 --csv-out 파일에 모두 있음).
    auto print_row = [](const PreviewRow& r) {
        std::printf("  seq=%-6d send_ts_us=%-18lld recv_ts_us=%-18lld rtt_us=%.3f\n",
                    r.seq, static_cast<long long>(r.send_us), static_cast<long long>(r.recv_us), r.rtt_us);
    };
    std::cout << "\n회차별 기록 샘플 (처음 5개):\n";
    for (size_t i = 0; i < std::min<size_t>(5, preview.size()); ++i) print_row(preview[i]);
    if (preview.size() > 5) {
        std::cout << "회차별 기록 샘플 (마지막 5개):\n";
        for (size_t i = preview.size() > 5 ? preview.size() - 5 : 0; i < preview.size(); ++i) print_row(preview[i]);
    }

    std::cout << "\nRUN 완료: success=" << success << " failed=" << failed
              << " csv_out=" << csv_out << (aborted ? " (조기 중단됨)" : "") << "\n";
    return (!aborted && success > 0) ? 0 : 1;
}

// --- mode: run, pipelined (--pipeline-window >= 2) ------------------------
// WBS CERT-02: reproduces the paper's Principle #1 (Async with Outstanding
// Request) -- up to `window` pings may be outstanding on the wire at once
// instead of do_run()'s strict one-at-a-time rdma_ping(). Correlation uses
// RC QP's guaranteed FIFO delivery order (rdma_ping_pool_* never reads
// echoed content back), so completions are matched to requests purely by
// completion arrival order == send issue order. On any failure the whole
// batch aborts immediately (a QP-level completion error here, like in
// do_run(), is not a retryable condition -- see rdma_endpoint.cpp).
int do_run_pipelined(const std::string& host, int host_port, const std::string& node_ip, int cmd_rtt_port,
                      int iterations, int warmup, size_t msg_size, int window, int timeout_ms,
                      const std::string& csv_out, const TlsConfig& tls) {
    if (csv_out.empty()) {
        std::cerr << "FAIL: --mode run requires --csv-out\n";
        return 1;
    }

    {
        auto channel = grpc::CreateChannel(host + ":" + std::to_string(host_port), tls_util::channel_creds(tls));
        auto stub = rdma_resource::HostControlService::NewStub(channel);
        rdma_resource::ResourceStatusRequest sreq;
        rdma_resource::ResourceStatusReply sreply;
        grpc::ClientContext ctx;
        set_deadline(ctx);
        if (stub->GetResourceStatus(&ctx, sreq, &sreply).ok()) {
            for (const auto& n : sreply.nodes()) {
                if (n.node_ip() == node_ip) {
                    std::cout << "RUN(pipelined) 대상: node_ip=" << node_ip << " gpu_free=" << n.gpu_count() << "\n";
                    break;
                }
            }
        }
    }

    RdmaEndpoint ep;
    ep.rdma_init();
    if (!ep.rdma_connect(node_ip, cmd_rtt_port)) {
        std::cerr << "FAIL: RDMA connect to " << node_ip << ":" << cmd_rtt_port << " failed "
                     "(node_agent가 --cmd-rtt-window " << window << " 이상으로 켜져 있는지 확인 -- 부족하면 "
                     "클라이언트의 outstanding send가 서버의 pre-posted RECV WR을 추월해 치명적 RNR이 난다)\n";
        return 1;
    }
    ep.rdma_disable_background_cq_thread();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    if (!ep.rdma_ping_pool_prepare(msg_size, window)) {
        std::cerr << "FAIL: rdma_ping_pool_prepare failed\n";
        return 1;
    }

    std::cout << "RUN(pipelined) 시작: node=" << node_ip << ":" << cmd_rtt_port << " msg_size=" << msg_size
              << " window=" << window << " warmup=" << warmup << " iterations=" << iterations << "\n";

    struct Inflight { int64_t seq; std::chrono::steady_clock::time_point send_ts; };

    // One batch = issue `count` requests keeping at most `window` outstanding,
    // draining completions in FIFO order as they arrive. Returns the number
    // of requests actually completed OK; aborts (returns early) on the first
    // failure, same policy as do_run()'s consecutive-failure abort.
    auto run_batch = [&](int count, std::vector<double>* rtt_out, std::ofstream* csv,
                          const std::chrono::steady_clock::time_point* steady_ref,
                          const std::chrono::system_clock::time_point* wall_ref) -> int {
        std::deque<Inflight> inflight;
        int next_seq = 0, completed = 0;
        while (next_seq < count && static_cast<int>(inflight.size()) < window) {
            std::chrono::steady_clock::time_point ts;
            if (!ep.rdma_ping_pool_send(ts)) return completed;
            inflight.push_back({next_seq, ts});
            ++next_seq;
        }
        while (completed < count && !inflight.empty()) {
            std::chrono::steady_clock::time_point tr;
            if (!ep.rdma_ping_pool_poll(tr, timeout_ms)) {
                std::cerr << "FAIL: pipelined poll failed at completed=" << completed << "/" << count << "\n";
                return completed;
            }
            Inflight front = inflight.front();
            inflight.pop_front();
            double rtt_us = std::chrono::duration<double, std::micro>(tr - front.send_ts).count();
            if (rtt_out) rtt_out->push_back(rtt_us);
            if (csv && steady_ref && wall_ref) {
                *csv << front.seq << "," << to_wall_us(*steady_ref, *wall_ref, front.send_ts) << ","
                     << to_wall_us(*steady_ref, *wall_ref, tr) << "," << rtt_us << ",OK\n";
            }
            ++completed;
            if (next_seq < count) {
                std::chrono::steady_clock::time_point ts;
                if (ep.rdma_ping_pool_send(ts)) { inflight.push_back({next_seq, ts}); ++next_seq; }
            }
        }
        return completed;
    };

    if (warmup > 0 && run_batch(warmup, nullptr, nullptr, nullptr, nullptr) < warmup) {
        std::cerr << "FAIL: pipelined warmup batch failed\n";
        ep.rdma_ping_pool_cleanup();
        ep.rdma_cleanup();
        return 1;
    }

    std::ofstream csv(csv_out);
    if (!csv) {
        std::cerr << "FAIL: failed to open --csv-out " << csv_out << " for writing\n";
        ep.rdma_ping_pool_cleanup();
        ep.rdma_cleanup();
        return 1;
    }
    csv << "seq,send_ts_us,recv_ts_us,rtt_us,status\n";

    auto steady_ref = std::chrono::steady_clock::now();
    auto wall_ref = std::chrono::system_clock::now();
    auto t_start = std::chrono::steady_clock::now();
    std::vector<double> rtts;
    int completed = run_batch(iterations, &rtts, &csv, &steady_ref, &wall_ref);
    auto t_end = std::chrono::steady_clock::now();

    ep.rdma_ping_pool_cleanup();
    ep.rdma_cleanup();
    csv.close();

    double elapsed_s = std::chrono::duration<double>(t_end - t_start).count();
    double throughput = elapsed_s > 0 ? static_cast<double>(rtts.size()) / elapsed_s : 0.0;
    double goodput_mb_s = throughput * static_cast<double>(msg_size) / (1024.0 * 1024.0);
    std::cout << "\nRUN(pipelined) 완료: success=" << completed << "/" << iterations
              << " elapsed=" << elapsed_s << "s throughput=" << throughput << " req/s"
              << " goodput(송신 방향)=" << goodput_mb_s << " MB/s csv_out=" << csv_out << "\n";
    return (completed == iterations && !rtts.empty()) ? 0 : 1;
}

// --- mode: report --------------------------------------------------------
struct CsvRow { int seq; bool ok; double rtt_us; };

bool read_csv(const std::string& path, std::vector<CsvRow>& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    std::getline(f, line); // header
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string seq_s, send_s, recv_s, rtt_s, status_s;
        std::getline(ss, seq_s, ',');
        std::getline(ss, send_s, ',');
        std::getline(ss, recv_s, ',');
        std::getline(ss, rtt_s, ',');
        std::getline(ss, status_s, ',');
        CsvRow row;
        row.seq = std::atoi(seq_s.c_str());
        row.ok = (status_s == "OK");
        row.rtt_us = row.ok ? std::atof(rtt_s.c_str()) : 0.0;
        out.push_back(row);
    }
    return true;
}

int do_report(const std::string& csv_in, const std::string& json_out) {
    std::vector<CsvRow> rows;
    if (!read_csv(csv_in, rows) || rows.empty()) {
        std::cerr << "FAIL: --csv-in " << csv_in << " 을 읽을 수 없거나 비어있음\n";
        return 1;
    }

    int failed = 0;
    std::vector<double> rtt_us;
    rtt_us.reserve(rows.size());
    for (const auto& r : rows) {
        if (r.ok) rtt_us.push_back(r.rtt_us);
        else ++failed;
    }

    std::cout << "=== 회차별 왕복 지연시간 (처음 10개) ===\n";
    for (size_t i = 0; i < std::min<size_t>(10, rows.size()); ++i) {
        std::printf("  seq=%-6d %s\n", rows[i].seq,
                    rows[i].ok ? ("rtt_us=" + std::to_string(rows[i].rtt_us)).c_str() : "FAIL");
    }
    if (rows.size() > 10) {
        std::cout << "=== 회차별 왕복 지연시간 (마지막 10개) ===\n";
        for (size_t i = rows.size() - 10; i < rows.size(); ++i) {
            std::printf("  seq=%-6d %s\n", rows[i].seq,
                        rows[i].ok ? ("rtt_us=" + std::to_string(rows[i].rtt_us)).c_str() : "FAIL");
        }
    }
    std::cout << "(전체 " << rows.size() << "회차의 상세 값은 --csv-in 파일 참고)\n\n";

    if (rtt_us.empty()) {
        std::cerr << "FAIL: 성공한 ping이 하나도 없음 (failed=" << failed << ")\n";
        return 1;
    }

    std::vector<double> sorted_us = rtt_us;
    std::sort(sorted_us.begin(), sorted_us.end());
    double sum = 0.0;
    for (double v : sorted_us) sum += v;
    double avg = sum / static_cast<double>(sorted_us.size());
    double variance = 0.0;
    for (double v : sorted_us) variance += (v - avg) * (v - avg);
    variance /= static_cast<double>(sorted_us.size());
    double stddev = std::sqrt(variance);
    double p50 = percentile(sorted_us, 50);
    double p85 = percentile(sorted_us, 85);
    double p90 = percentile(sorted_us, 90);
    double p95 = percentile(sorted_us, 95);
    double p99 = percentile(sorted_us, 99);
    double min_us = sorted_us.front();
    double max_us = sorted_us.back();

    std::cout << "=== cmd-rtt REPORT ===\n";
    std::cout << "total=" << rows.size() << " success=" << sorted_us.size() << " failed=" << failed << "\n";
    std::printf("min=%.3f avg=%.3f max=%.3f stddev=%.3f (us)\n", min_us, avg, max_us, stddev);
    std::printf("p50=%.3f p85=%.3f p90=%.3f p95=%.3f p99=%.3f (us)\n", p50, p85, p90, p95, p99);

    if (!json_out.empty()) {
        std::ofstream f(json_out);
        if (!f) {
            std::cerr << "WARN: failed to open --json-out " << json_out << " for writing\n";
        } else {
            f << "{\n"
              << "  \"csv_in\": \"" << csv_in << "\",\n"
              << "  \"total\": " << rows.size() << ",\n"
              << "  \"success\": " << sorted_us.size() << ",\n"
              << "  \"failed\": " << failed << ",\n"
              << "  \"min_us\": " << min_us << ",\n"
              << "  \"avg_us\": " << avg << ",\n"
              << "  \"max_us\": " << max_us << ",\n"
              << "  \"stddev_us\": " << stddev << ",\n"
              << "  \"p50_us\": " << p50 << ",\n"
              << "  \"p85_us\": " << p85 << ",\n"
              << "  \"p90_us\": " << p90 << ",\n"
              << "  \"p95_us\": " << p95 << ",\n"
              << "  \"p99_us\": " << p99 << "\n"
              << "}\n";
        }
    }

    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string mode;
    std::string host, node_ip, csv_out, csv_in, json_out;
    int host_port = 15000;
    int cmd_rtt_port = 0;
    int iterations = 10000;
    int warmup = 100;
    size_t msg_size = 64;
    int timeout_ms = 1000;
    int pipeline_window = 1; // WBS CERT-02: 1 == original one-at-a-time rdma_ping() path (unchanged)
    TlsConfig tls;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--mode") mode = next();
        else if (a == "--host") host = next();
        else if (a == "--host-port") host_port = std::atoi(next().c_str());
        else if (a == "--node-ip") node_ip = next();
        else if (a == "--cmd-rtt-port") cmd_rtt_port = std::atoi(next().c_str());
        else if (a == "--iterations") iterations = std::atoi(next().c_str());
        else if (a == "--warmup") warmup = std::atoi(next().c_str());
        else if (a == "--msg-size") msg_size = static_cast<size_t>(std::strtoull(next().c_str(), nullptr, 10));
        else if (a == "--timeout-ms") timeout_ms = std::atoi(next().c_str());
        else if (a == "--pipeline-window") pipeline_window = std::atoi(next().c_str());
        else if (a == "--csv-out") csv_out = next();
        else if (a == "--csv-in") csv_in = next();
        else if (a == "--json-out") json_out = next();
        else if (a == "--tls-ca") tls.ca_path = next();
        else if (a == "--tls-cert") tls.cert_path = next();
        else if (a == "--tls-key") tls.key_path = next();
        else if (a == "--help") { print_usage(); return 1; }
    }

    if (mode == "check") {
        if (host.empty() || node_ip.empty() || cmd_rtt_port <= 0) { print_usage(); return 1; }
        return do_check(host, host_port, node_ip, cmd_rtt_port, msg_size, timeout_ms, tls);
    }
    if (mode == "run") {
        if (host.empty() || node_ip.empty() || cmd_rtt_port <= 0) { print_usage(); return 1; }
        if (pipeline_window >= 2) {
            return do_run_pipelined(host, host_port, node_ip, cmd_rtt_port, iterations, warmup, msg_size,
                                     pipeline_window, timeout_ms, csv_out, tls);
        }
        return do_run(host, host_port, node_ip, cmd_rtt_port, iterations, warmup, msg_size, timeout_ms,
                      csv_out, tls);
    }
    if (mode == "report") {
        if (csv_in.empty()) { print_usage(); return 1; }
        return do_report(csv_in, json_out);
    }

    print_usage();
    return 1;
}
