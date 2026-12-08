#pragma once
#include <cstddef>
#include <cstdint>

// System-wide default configuration constants.
namespace config {

constexpr int DEFAULT_HOST_GRPC_PORT = 5000;   // Host Agent HostControlService gRPC port
constexpr int DEFAULT_NODE_GRPC_PORT = 5001;   // Node Agent NodeControlService gRPC port
constexpr int DEFAULT_NODE_RDMA_PORT = 6001;   // Node Agent RDMA(or mock) data-plane listen port

constexpr int HEARTBEAT_INTERVAL_MS = 1000;   // Node -> Host heartbeat period
// 2026-11-03 (Object Detection & Localization 테스트, 실측): 3000ms는 가벼운 PoC 모델(cat_dog
// ResNet18, OP_VECTOR_ADD)에서는 충분했지만, 더 무거운 실제 모델(torchvision Faster R-CNN)의
// Execute() 사이클(model_load+forward+그 주변 RPC들)이 간헐적으로 3~3.5초 걸려 이 타임아웃을
// 넘기는 것을 실측으로 확인 -- Host가 노드를 일시적으로 dead로 판정해 세션/RDMA MR을 통째로
// 해제해버리고, 그 직후 클라이언트의 다음 RDMA WRITE가 "remote access error"로 실패하는
// 연쇄로 이어짐(진짜로 죽은 노드가 아니라 무거운 GPU 작업 중이었을 뿐). 15000ms로 늘려 이
// 여유를 흡수한다 -- 진짜 노드 장애 감지 지연은 3초->15초로 느려지지만, 이 프로젝트가 점점
// 더 무거운 실제 모델을 쓰는 방향인 이상 3초는 더 이상 안전하지 않다.
constexpr int HEARTBEAT_TIMEOUT_MS  = 15000;  // Host marks node dead if no heartbeat within this window

constexpr uint64_t DEFAULT_NODE_MEMORY_POOL_BYTES = 1ULL * 1024 * 1024 * 1024; // 1 GiB mock/managed pool
constexpr uint64_t DEFAULT_MAX_ALLOC_BYTES        = 512ULL * 1024 * 1024;      // 512 MiB per single alloc

constexpr int DEFAULT_GPU_COUNT  = 2;
constexpr int DEFAULT_NPU_COUNT  = 2;
constexpr int DEFAULT_FPGA_COUNT = 2;

constexpr int CQ_POLL_INTERVAL_USEC = 200; // busy-poll sleep granularity for CQ polling thread
constexpr int GRPC_CALL_TIMEOUT_MS  = 5000; // default deadline for unary RPCs

// Agent-reported proto contract version (WBS 5.4, docs/architecture/
// grpc-security-and-resilience.md Part C). Bump only on a proto change that
// downstream logic branches on; Host currently logs this and does not reject.
// Bumped to 2 for PAT-01 Round 3 R3-02's fix (NodeRegisterRequest.known_alloc_ids,
// proto/resource_control.proto): Host's register_node() only runs the stale-
// allocation reconcile loop for agent_proto_version>=2, since a proto3
// `repeated` field can't itself distinguish "really empty" from "not sent by
// an older node_agent" -- see docs/verification/accelerator-session-safe-reclaim/
// round-3-rdma-failure.md.
constexpr int AGENT_PROTO_VERSION = 2;

// Idempotent-RPC retry policy (WBS 5.3). Non-idempotent RPCs
// (Allocate/Free*) are never retried.
constexpr int GRPC_RETRY_MAX_ATTEMPTS   = 3;
constexpr int GRPC_RETRY_BASE_BACKOFF_MS = 200; // doubles each attempt (+jitter)

// node_agent re-registers with Host after this many consecutive heartbeat
// failures (WBS 5.3, ISSUE-007).
constexpr int HEARTBEAT_FAILS_BEFORE_RECONNECT = 3;

// Weighted Scheduler (WBS 9.1/9.2/9.3, docs/architecture/weighted-scheduler.md).
// score = W_CAPACITY*capacity_score + W_TOPOLOGY*topology_score. Capacity
// dominates because it is the only dimension with real signal everywhere
// today; W_TOPOLOGY=0 rolls back to plain best-fit without a code change.
constexpr double SCHED_WEIGHT_CAPACITY = 0.8;
constexpr double SCHED_WEIGHT_TOPOLOGY = 0.2;

// Scheduler Decision Logging (WBS MON-06, docs/architecture/
// scheduler-decision-logging.md). Bounded ring buffer size -- old decisions
// age out rather than growing host_agent's memory unboundedly over a long
// run.
constexpr size_t SCHEDULER_DECISION_HISTORY_SIZE = 200;

// Accelerator Session idle-timeout reaping (WBS 14.4 Round 5 R5-04). A
// Session that never reaches SessionRelease (client crashed, disconnected,
// or gave up mid-flow) held its GPU slot/RDMA MR forever without this --
// node_agent's existing heartbeat thread sweeps for sessions idle longer
// than this and releases them (node_agent.cpp heartbeat_loop()). Generous
// on purpose: a real, slow-but-alive client should never be reaped out from
// under itself; this exists to bound a *permanent* leak, not to enforce a
// tight SLA.
constexpr int ACCEL_SESSION_IDLE_TIMEOUT_MS = 60000;

// PAT-01 (docs/patent/PAT01_STATE_MACHINE.md §9, additive): Session-Tensor-MR
// two-phase safe reclaim. Default OFF -- when false, AcceleratorSessionManager
// behaves exactly as it did before PAT-01 (SessionRelease/release_sessions_for_
// alloc_id/reap_idle_sessions all take the pre-existing immediate-release path).
// Flip to true (or pass node_agent's --enable-safe-reclaim) only after reading
// docs/patent/PAT01_STATE_MACHINE.md -- this is a CRITICAL-risk change
// (RDMA session/MR lifecycle) per CLAUDE.md and has not yet been through
// Red/Blue 5-Round verification.
constexpr bool ENABLE_SAFE_RECLAIM_DEFAULT = false;

// PROVISIONAL -- no measurement backs these two numbers yet (PAT01_STATE_MACHINE.md
// §3.2/§5.2 marks both as placeholders). Do not treat either as a tuned value;
// revisit once PAT-10/12 (real-hardware test + comparison test) produce data.
constexpr int64_t ACCEL_SESSION_LEASE_MS = 600000; // 10 min hard cap, independent of activity (unlike IDLE_TIMEOUT above)
constexpr int DRAIN_TIMEOUT_MS = 5000; // based on the ~3.45s heaviest Execute() cycle measured above (HEARTBEAT_TIMEOUT_MS comment), plus margin

} // namespace config
