#include "rdma_endpoint.h"
#include "log.h"
#include <algorithm>
#include <cstring>
#include <cerrno>
#include <chrono>
#include <exception>
#include <memory>

#ifdef ENABLE_MOCK_RDMA
#include <sys/socket.h>
#include <unistd.h>
#include <poll.h>
#else
#include <infiniband/verbs.h>
#include <rdma/rdma_cma.h>
#endif

namespace {
#ifdef ENABLE_MOCK_RDMA
enum MockOp : uint32_t { MOCK_OP_WRITE = 1, MOCK_OP_READ_REQ = 2, MOCK_OP_READ_RESP = 3, MOCK_OP_SEND = 4, MOCK_OP_ACK = 5 };

#pragma pack(push, 1)
struct MockFrameHeader {
    uint32_t op;
    uint32_t rkey;
    uint64_t remote_addr;
    uint64_t size;
    uint32_t status; // used by ACK/READ_RESP
};
#pragma pack(pop)

// `size` is fully attacker-controlled (read straight off the wire before any
// validation). WRITE/SEND handling used to allocate a std::vector of exactly
// `size` bytes before ever checking it against anything -- a single ~28-byte
// frame with size=UINT64_MAX throws std::length_error, which escapes the
// worker thread's lambda uncaught and calls std::terminate(), killing the
// *entire* server process (every other concurrently-connected peer included
// -- found by red-team-reviewer Round 4 R4-01 testing WBS 6.2, which is what
// made this newly severe: before concurrent connections existed there was no
// "every other peer" to take down with it). This cap is a protocol sanity
// bound for this Mock-only wire format, not a real resource limit.
constexpr uint64_t MAX_MOCK_FRAME_SIZE = 256ull * 1024 * 1024;

// ERR-021 (WBS 10.4 Red Team Round 4, R4-03): MAX_MOCK_FRAME_SIZE bounds a
// single frame, but places no limit on how many connections can each hold
// their own near-256MB payload buffer *concurrently* -- an unauthenticated
// peer needs only to send a 28-byte WRITE/SEND header claiming a large
// `size` (no rkey validity, no actual payload bytes required) to make
// `service_mock_connection()` allocate (and zero-fill, so it's real RSS
// immediately) that many bytes. 20 such connections measured ~5.1GB RSS in
// Red Team testing -- trivially OOM-capable. This process-wide budget caps
// the *sum* of all payload buffers currently being received across every
// concurrent connection; a frame that would exceed it is dropped before any
// allocation happens, bounding worst-case Mock-mode memory to this constant
// regardless of connection count.
constexpr uint64_t MAX_MOCK_PENDING_PAYLOAD_BYTES = 1024ull * 1024 * 1024;
std::atomic<uint64_t> g_mock_pending_payload_bytes{0};

// RAII: releases its reservation on every exit path (including the many
// `break`s in service_mock_connection()) without needing a decrement at
// each one.
class MockPendingBytesReservation {
public:
    explicit MockPendingBytesReservation(uint64_t amount) : amount_(amount) {}
    ~MockPendingBytesReservation() { g_mock_pending_payload_bytes.fetch_sub(amount_); }
    MockPendingBytesReservation(const MockPendingBytesReservation&) = delete;
private:
    uint64_t amount_;
};

// Returns true and reserves `size` bytes of the global budget (release via
// the returned guard going out of scope) if there's room; false (reserving
// nothing) if accepting this frame would exceed the budget.
bool mock_try_reserve_pending_bytes(uint64_t size, std::unique_ptr<MockPendingBytesReservation>& out_guard) {
    uint64_t reserved = g_mock_pending_payload_bytes.fetch_add(size) + size;
    if (reserved > MAX_MOCK_PENDING_PAYLOAD_BYTES) {
        g_mock_pending_payload_bytes.fetch_sub(size);
        return false;
    }
    out_guard = std::make_unique<MockPendingBytesReservation>(size);
    return true;
}

bool mock_send_all(int fd, const void* buf, size_t len) {
    const char* p = static_cast<const char*>(buf);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool mock_recv_all(int fd, void* buf, size_t len) {
    char* p = static_cast<char*>(buf);
    size_t got = 0;
    while (got < len) {
        ssize_t n = ::recv(fd, p + got, len - got, 0);
        if (n == 0) return false;
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        got += static_cast<size_t>(n);
    }
    return true;
}

// ERR-021 (R4-04): plain mock_recv_all() blocks until `len` bytes arrive or
// the socket errors/closes -- a peer that sends a header then never sends
// (or only trickles) the payload leaves the worker thread parked here
// forever, with no check of `running`. Since server_dispatch_loop() joins
// every worker before returning, one such stalled peer blocks the entire
// server's shutdown (SIGTERM) indefinitely, for as long as the peer chooses
// to keep the socket open. This variant polls with the same 200ms cadence
// used for the frame-header wait loop so `running` is rechecked regularly,
// letting shutdown proceed even with a connection stuck mid-payload.
bool mock_recv_all_interruptible(int fd, void* buf, size_t len, const std::atomic<bool>& running) {
    char* p = static_cast<char*>(buf);
    size_t got = 0;
    while (got < len) {
        if (!running.load()) return false;
        pollfd pfd{fd, POLLIN, 0};
        int pn = ::poll(&pfd, 1, 200);
        if (pn < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pn == 0) continue; // nothing yet, recheck running
        ssize_t n = ::recv(fd, p + got, len - got, 0);
        if (n == 0) return false;
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        got += static_cast<size_t>(n);
    }
    return true;
}

// Resolves `remote_addr` to a pointer *within* the rkey's registered region,
// honoring whatever offset the caller asked for -- Real Mode's ibv_post_send
// targets remote_addr as an absolute address, which can be the region's base
// plus any offset the client computed, so Mock Mode must do the same instead
// of always targeting the region's base regardless of what was requested
// (silently wrong data for any offset != 0, found by red-team-reviewer
// Round 1 R1-01 testing WBS 6.2). Returns nullptr if the rkey is unknown or
// [remote_addr, remote_addr+len) falls outside the registered region.
void* mock_resolve_target(uint32_t rkey, uint64_t remote_addr, uint64_t len) {
    void* region = nullptr;
    size_t region_size = 0;
    if (!RdmaMemoryManager::mock_lookup(rkey, &region, &region_size)) return nullptr;
    uint64_t region_base = reinterpret_cast<uint64_t>(region);
    if (remote_addr < region_base) return nullptr;
    uint64_t offset = remote_addr - region_base;
    if (offset > region_size || len > region_size - offset) return nullptr;
    return static_cast<uint8_t*>(region) + offset;
}
#endif
} // namespace

RdmaEndpoint::RdmaEndpoint() = default;

RdmaEndpoint::~RdmaEndpoint() {
    rdma_cleanup();
}

bool RdmaEndpoint::rdma_init() {
    initialized_ = true;
    LOG_DEBUG("RdmaEndpoint", "endpoint initialized ("
              << (
#ifdef ENABLE_MOCK_RDMA
                  "Mock RDMA Mode"
#else
                  "Real RDMA Mode"
#endif
              ) << ")");
    return true;
}

bool RdmaEndpoint::rdma_create_endpoint() {
    return rdma_init();
}

void RdmaEndpoint::rdma_stop_listen() {
    server_running_ = false;
    // request_stop() must run BEFORE joining server_thread_, and disconnect()
    // (which destroys the listening socket/cm_id) must wait until AFTER the
    // join -- destroying it while that thread might still be blocked reading
    // it is its own use-after-free/double-close race. request_stop() wakes
    // the thread (Mock: dummy loopback connect; Real: eventfd) without
    // touching anything accept_into() might still be using, so join() below
    // returns promptly either way (see rdma_connection.h doc comment, ERR-004/
    // ERR-017).
    conn_.request_stop();
    if (server_thread_.joinable()) server_thread_.join();
    conn_.disconnect();
}

void RdmaEndpoint::rdma_cleanup() {
    server_running_ = false;
    cq_running_ = false;
    // Same ordering as rdma_stop_listen() above, and for the same reason:
    // wake (request_stop()) -> join() -> *then* destroy (disconnect()).
    // Memory registered via attach_shared_context() lives on the caller's
    // external context, not on conn_'s own ctx_ that disconnect() destroys
    // (see RdmaConnection::context()), so deregistering it below is
    // unaffected by exactly when disconnect() runs.
    conn_.request_stop();
    if (server_thread_.joinable()) server_thread_.join();
    if (cq_thread_.joinable()) cq_thread_.join();
    conn_.disconnect();

    if (mr_info_.rkey != 0) {
        // PAT-01 (Gap Analysis Q10): log-only, behavior unchanged -- this
        // endpoint-level MR is outside PAT-01's Accelerator Session/Tensor
        // scope (docs/patent/PAT01_STATE_MACHINE.md), no Quarantine here.
        if (!RdmaMemoryManager::deregister_region(mr_info_)) {
            LOG_ERROR("RdmaEndpoint", "rdma_cleanup: deregister_region failed");
        }
    }
    initialized_ = false;
}

bool RdmaEndpoint::rdma_register_memory(void* buffer, size_t size, bool enable_write) {
    if (!buffer || size == 0) {
        LOG_ERROR("RdmaEndpoint", "rdma_register_memory: invalid buffer/size");
        return false;
    }
    void* pd = conn_.context().pd(); // may be nullptr if called before connect (allowed in mock mode)
    mr_info_ = RdmaMemoryManager::register_region(pd, buffer, size, enable_write);
    if (mr_info_.rkey == 0) {
        LOG_ERROR("RdmaEndpoint", "memory registration failed");
        return false;
    }
    LOG_INFO("RdmaEndpoint", "memory registered addr=" << buffer << " size=" << size
             << " rkey=0x" << std::hex << mr_info_.rkey << std::dec
             << " remote_addr=0x" << std::hex << mr_info_.remote_addr << std::dec);
    return true;
}

void RdmaEndpoint::push_completion(int status) {
    {
        std::lock_guard<std::mutex> lk(completion_mutex_);
        completion_queue_.push(status);
    }
    completion_cv_.notify_all();
}

bool RdmaEndpoint::wait_completion(int timeout_ms) {
    std::unique_lock<std::mutex> lk(completion_mutex_);
    if (!completion_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                                  [this] { return !completion_queue_.empty(); })) {
        return false; // timeout
    }
    int status = completion_queue_.front();
    completion_queue_.pop();
    return status == 0;
}

bool RdmaEndpoint::rdma_poll_completion(int timeout_ms) {
    return wait_completion(timeout_ms);
}

// ---------------------------------------------------------------------------
// Mock RDMA Mode
// ---------------------------------------------------------------------------
#ifdef ENABLE_MOCK_RDMA

bool RdmaEndpoint::rdma_connect(const std::string& ip, int port) {
    if (!initialized_) rdma_init();
    return conn_.client_connect(ip, port);
}

bool RdmaEndpoint::rdma_bind(const std::string& ip, int port) {
    if (!initialized_) rdma_init();
    return conn_.server_bind(ip, port);
}

void* RdmaEndpoint::bound_device_context() const {
    return conn_.bound_verbs();
}

bool RdmaEndpoint::rdma_start_listen(int backlog) {
    if (!conn_.start_listen(backlog)) return false;
    server_running_ = true;
    server_thread_ = std::thread(&RdmaEndpoint::server_dispatch_loop, this);
    return true;
}

bool RdmaEndpoint::rdma_listen(const std::string& ip, int port) {
    if (!rdma_bind(ip, port)) return false;
    return rdma_start_listen();
}

void RdmaEndpoint::server_dispatch_loop() {
    // WBS 6.2: accepts an unbounded sequence of clients *concurrently* --
    // each accept_into()'d peer gets its own worker thread, so a second
    // client no longer has to wait for the first one to disconnect before
    // the listener can accept it (see docs/architecture/
    // rdma-connection-manager-parallelization.md). This loop owns every
    // worker thread it spawns and joins all of them before returning.
    std::vector<PeerWorker> workers;
    auto reap_finished = [&workers]() {
        workers.erase(std::remove_if(workers.begin(), workers.end(), [](PeerWorker& w) {
            if (!w.finished->load()) return false;
            if (w.thread.joinable()) w.thread.join();
            return true;
        }), workers.end());
    };
    while (server_running_) {
        auto peer = std::make_shared<RdmaConnection>();
        if (!conn_.accept_into(*peer)) {
            if (server_running_) LOG_WARN("RdmaEndpoint", "[MOCK] accept_into failed, retrying");
            continue;
        }
        LOG_INFO("RdmaEndpoint", "[MOCK] data-plane connection accepted, servicing WRITE/READ/SEND frames");
        auto finished = std::make_shared<std::atomic<bool>>(false);
        workers.push_back({std::thread([this, peer, finished]() {
            service_peer(peer);
            finished->store(true);
        }), finished});
        reap_finished();
    }
    for (auto& w : workers) if (w.thread.joinable()) w.thread.join();
}

void RdmaEndpoint::service_peer(std::shared_ptr<RdmaConnection> peer) {
    // Defense in depth alongside MAX_MOCK_FRAME_SIZE above: this runs on a
    // per-peer worker thread, and an exception escaping a thread's entry
    // function is uncaught -> std::terminate() -> the *entire* process dies,
    // taking every other concurrently-served peer down with it (found by
    // red-team-reviewer Round 4 R4-01). One malformed peer must only cost
    // that one peer's connection.
    try {
        service_mock_connection(*peer);
    } catch (const std::exception& e) {
        LOG_ERROR("RdmaEndpoint", "[MOCK] peer worker threw: " << e.what() << ", dropping this connection");
    } catch (...) {
        LOG_ERROR("RdmaEndpoint", "[MOCK] peer worker threw non-std exception, dropping this connection");
    }
    peer->disconnect_peer();
}

void RdmaEndpoint::service_peer_echo(RdmaConnection& peer) {
    // Mock Mode fallback for the cmd-rtt echo responder (WBS CERT-01) --
    // correctness only, not representative of real NIC timing (this
    // project's standing policy is Real RDMA only for latency
    // certification). Kept so a --cmd-rtt-port started against a Mock-build
    // node_agent still behaves sanely (echoes) instead of silently hanging.
    int fd = peer.mock_fd();
    while (server_running_) {
        pollfd pfd{fd, POLLIN, 0};
        int n = ::poll(&pfd, 1, 200);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) continue;
        if (!server_running_) break;

        MockFrameHeader hdr{};
        if (!mock_recv_all_interruptible(fd, &hdr, sizeof(hdr), server_running_)) break;
        if (hdr.op != MOCK_OP_SEND || hdr.size > echo_msg_size_) {
            LOG_ERROR("RdmaEndpoint", "[MOCK] service_peer_echo: unexpected frame op=" << hdr.op
                      << " size=" << hdr.size << ", dropping connection");
            break;
        }
        std::vector<uint8_t> payload(hdr.size);
        if (!mock_recv_all_interruptible(fd, payload.data(), hdr.size, server_running_)) break;

        MockFrameHeader echo_hdr{MOCK_OP_SEND, 0, 0, hdr.size, 0};
        if (!mock_send_all(fd, &echo_hdr, sizeof(echo_hdr))) break;
        if (!mock_send_all(fd, payload.data(), hdr.size)) break;
    }
}

void RdmaEndpoint::service_mock_connection(RdmaConnection& peer) {
    if (echo_mode_) { service_peer_echo(peer); return; }
    int fd = peer.mock_fd();
    while (server_running_) {
        // Wait for the next frame with a short timeout instead of blocking
        // in ::recv() indefinitely, so a server shutdown while this peer is
        // idle (never sends another frame) doesn't hang server_dispatch_loop()
        // forever waiting to join this worker (the same class of problem as
        // ERR-017's accept-side fix, just for an already-accepted peer).
        pollfd pfd{fd, POLLIN, 0};
        int n = ::poll(&pfd, 1, 200);
        if (n < 0) {
            if (errno == EINTR) continue;
            LOG_ERROR("RdmaEndpoint", "[MOCK] poll failed: " << strerror(errno));
            break;
        }
        if (n == 0) continue; // nothing yet, recheck server_running_
        if (!server_running_) break;

        MockFrameHeader hdr{};
        if (!mock_recv_all_interruptible(fd, &hdr, sizeof(hdr), server_running_)) {
            LOG_INFO("RdmaEndpoint", "[MOCK] peer disconnected, awaiting next connection");
            break;
        }
        if (hdr.size > MAX_MOCK_FRAME_SIZE) {
            LOG_ERROR("RdmaEndpoint", "[MOCK] frame size " << hdr.size << " exceeds sanity cap "
                      << MAX_MOCK_FRAME_SIZE << ", dropping this connection");
            break;
        }

        if (hdr.op == MOCK_OP_WRITE) {
            std::unique_ptr<MockPendingBytesReservation> reservation;
            if (!mock_try_reserve_pending_bytes(hdr.size, reservation)) {
                LOG_ERROR("RdmaEndpoint", "[MOCK] frame size " << hdr.size
                          << " would exceed the " << MAX_MOCK_PENDING_PAYLOAD_BYTES
                          << "-byte global pending-payload budget, dropping this connection");
                break;
            }
            std::vector<uint8_t> payload(hdr.size);
            if (!mock_recv_all_interruptible(fd, payload.data(), hdr.size, server_running_)) break;
            void* dst = mock_resolve_target(hdr.rkey, hdr.remote_addr, hdr.size);
            uint32_t status = 0;
            if (dst) {
                std::memcpy(dst, payload.data(), hdr.size);
                LOG_DEBUG("RdmaEndpoint", "[MOCK] applied RDMA WRITE, " << hdr.size << " bytes, rkey=0x"
                          << std::hex << hdr.rkey << std::dec);
            } else {
                status = 1;
                LOG_ERROR("RdmaEndpoint", "[MOCK] WRITE target rkey 0x" << std::hex << hdr.rkey
                          << " remote_addr=0x" << hdr.remote_addr << std::dec << " out of range/not found");
            }
            MockFrameHeader ack{MOCK_OP_ACK, hdr.rkey, hdr.remote_addr, 0, status};
            if (!mock_send_all(fd, &ack, sizeof(ack))) break;
        } else if (hdr.op == MOCK_OP_READ_REQ) {
            void* src = mock_resolve_target(hdr.rkey, hdr.remote_addr, hdr.size);
            if (src) {
                MockFrameHeader resp{MOCK_OP_READ_RESP, hdr.rkey, hdr.remote_addr, hdr.size, 0};
                if (!mock_send_all(fd, &resp, sizeof(resp))) break;
                if (!mock_send_all(fd, src, hdr.size)) break;
                LOG_DEBUG("RdmaEndpoint", "[MOCK] served RDMA READ, " << hdr.size << " bytes, rkey=0x"
                          << std::hex << hdr.rkey << std::dec);
            } else {
                MockFrameHeader resp{MOCK_OP_READ_RESP, hdr.rkey, hdr.remote_addr, 0, 1};
                if (!mock_send_all(fd, &resp, sizeof(resp))) break;
                LOG_ERROR("RdmaEndpoint", "[MOCK] READ source rkey 0x" << std::hex << hdr.rkey
                          << " remote_addr=0x" << hdr.remote_addr << std::dec << " out of range/not found");
            }
        } else if (hdr.op == MOCK_OP_SEND) {
            std::unique_ptr<MockPendingBytesReservation> reservation;
            if (!mock_try_reserve_pending_bytes(hdr.size, reservation)) {
                LOG_ERROR("RdmaEndpoint", "[MOCK] frame size " << hdr.size
                          << " would exceed the " << MAX_MOCK_PENDING_PAYLOAD_BYTES
                          << "-byte global pending-payload budget, dropping this connection");
                break;
            }
            std::vector<uint8_t> payload(hdr.size);
            if (!mock_recv_all_interruptible(fd, payload.data(), hdr.size, server_running_)) break;
            {
                std::lock_guard<std::mutex> lk(recv_queue_mutex_);
                recv_queue_.push(std::move(payload));
            }
            recv_queue_cv_.notify_all();
        } else {
            LOG_WARN("RdmaEndpoint", "[MOCK] unknown frame op=" << hdr.op << ", ignoring");
        }
    }
}

bool RdmaEndpoint::rdma_write(void* local_buf, uint64_t remote_addr, uint32_t rkey, size_t size) {
    if (!conn_.is_connected()) { LOG_ERROR("RdmaEndpoint", "rdma_write: not connected"); return false; }
    int fd = conn_.mock_fd();
    MockFrameHeader hdr{MOCK_OP_WRITE, rkey, remote_addr, size, 0};
    if (!mock_send_all(fd, &hdr, sizeof(hdr))) return false;
    if (!mock_send_all(fd, local_buf, size)) return false;

    MockFrameHeader ack{};
    if (!mock_recv_all(fd, &ack, sizeof(ack)) || ack.op != MOCK_OP_ACK) {
        LOG_ERROR("RdmaEndpoint", "[MOCK] rdma_write: no ACK received");
        return false;
    }
    LOG_INFO("RdmaEndpoint", "[MOCK] RDMA WRITE " << size << " bytes -> rkey=0x" << std::hex << rkey << std::dec
             << (ack.status == 0 ? " OK" : " FAILED"));
    return ack.status == 0;
}

bool RdmaEndpoint::rdma_read(void* local_buf, uint64_t remote_addr, uint32_t rkey, size_t size) {
    if (!conn_.is_connected()) { LOG_ERROR("RdmaEndpoint", "rdma_read: not connected"); return false; }
    int fd = conn_.mock_fd();
    MockFrameHeader hdr{MOCK_OP_READ_REQ, rkey, remote_addr, size, 0};
    if (!mock_send_all(fd, &hdr, sizeof(hdr))) return false;

    MockFrameHeader resp{};
    if (!mock_recv_all(fd, &resp, sizeof(resp)) || resp.op != MOCK_OP_READ_RESP) {
        LOG_ERROR("RdmaEndpoint", "[MOCK] rdma_read: no response received");
        return false;
    }
    if (resp.status != 0) {
        LOG_ERROR("RdmaEndpoint", "[MOCK] rdma_read: remote reported failure (rkey not found or size mismatch)");
        return false;
    }
    if (!mock_recv_all(fd, local_buf, size)) return false;
    LOG_INFO("RdmaEndpoint", "[MOCK] RDMA READ " << size << " bytes <- rkey=0x" << std::hex << rkey << std::dec << " OK");
    return true;
}

bool RdmaEndpoint::rdma_send(void* buffer, size_t size) {
    if (!conn_.is_connected()) { LOG_ERROR("RdmaEndpoint", "rdma_send: not connected"); return false; }
    int fd = conn_.mock_fd();
    MockFrameHeader hdr{MOCK_OP_SEND, 0, 0, size, 0};
    if (!mock_send_all(fd, &hdr, sizeof(hdr))) return false;
    if (!mock_send_all(fd, buffer, size)) return false;
    LOG_DEBUG("RdmaEndpoint", "[MOCK] RDMA SEND " << size << " bytes");
    return true;
}

bool RdmaEndpoint::rdma_recv(void* buffer, size_t size, int timeout_ms) {
    std::unique_lock<std::mutex> lk(recv_queue_mutex_);
    if (!recv_queue_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                                   [this] { return !recv_queue_.empty(); })) {
        LOG_WARN("RdmaEndpoint", "[MOCK] rdma_recv timed out after " << timeout_ms << "ms");
        return false;
    }
    auto payload = std::move(recv_queue_.front());
    recv_queue_.pop();
    lk.unlock();

    size_t n = std::min(size, payload.size());
    std::memcpy(buffer, payload.data(), n);
    LOG_DEBUG("RdmaEndpoint", "[MOCK] RDMA RECV " << n << " bytes");
    return true;
}

void RdmaEndpoint::rdma_disable_background_cq_thread() {
    // No-op in Mock Mode: this mode's rdma_connect() (above) never starts a
    // background cq thread -- nothing to stop.
}

bool RdmaEndpoint::rdma_ping_prepare(size_t msg_size) {
    ping_msg_size_ = msg_size;
    ping_send_buf_.assign(msg_size, 0);
    ping_recv_buf_.assign(msg_size, 0);
    return true;
}

bool RdmaEndpoint::rdma_ping(uint64_t seq, std::chrono::steady_clock::time_point& out_send_ts,
                              std::chrono::steady_clock::time_point& out_recv_ts, int timeout_ms) {
    std::memcpy(ping_send_buf_.data(), &seq, std::min(sizeof(seq), ping_send_buf_.size()));
    out_send_ts = std::chrono::steady_clock::now();
    if (!rdma_send(ping_send_buf_.data(), ping_msg_size_)) return false;
    if (!rdma_recv(ping_recv_buf_.data(), ping_msg_size_, timeout_ms)) return false;
    out_recv_ts = std::chrono::steady_clock::now();
    return true;
}

void RdmaEndpoint::rdma_ping_cleanup() {
    ping_send_buf_.clear();
    ping_recv_buf_.clear();
}

// WBS CERT-02, Mock Mode: the TCP backend has no QP/RECV-WR concept (and no
// RNR failure mode), so there is nothing to pipeline at the transport level
// -- each send/recv pair below is still a blocking socket round trip. Kept
// for API symmetry with Real Mode (so a --pipeline-window build still links
// against a Mock-backed node_agent) and documented as correctness-only,
// consistent with this project's "Real RDMA only" certification policy.
bool RdmaEndpoint::rdma_ping_pool_prepare(size_t msg_size, int window) {
    pool_msg_size_ = msg_size;
    pool_window_ = window > 0 ? window : 1;
    pool_send_buf_.assign(msg_size, 0);
    pool_recv_buf_.assign(msg_size, 0);
    return true;
}

bool RdmaEndpoint::rdma_ping_pool_send(std::chrono::steady_clock::time_point& out_send_ts) {
    out_send_ts = std::chrono::steady_clock::now();
    return rdma_send(pool_send_buf_.data(), pool_msg_size_);
}

bool RdmaEndpoint::rdma_ping_pool_poll(std::chrono::steady_clock::time_point& out_recv_ts, int timeout_ms) {
    if (!rdma_recv(pool_recv_buf_.data(), pool_msg_size_, timeout_ms)) return false;
    out_recv_ts = std::chrono::steady_clock::now();
    return true;
}

void RdmaEndpoint::rdma_ping_pool_cleanup() {
    pool_send_buf_.clear();
    pool_recv_buf_.clear();
}

void RdmaEndpoint::cq_poll_loop() { /* not used in Mock Mode: dispatch thread plays this role */ }

// ---------------------------------------------------------------------------
// Real RDMA Mode
// ---------------------------------------------------------------------------
#else

bool RdmaEndpoint::rdma_connect(const std::string& ip, int port) {
    if (!initialized_) rdma_init();
    if (!conn_.client_connect(ip, port)) return false;
    cq_running_ = true;
    cq_thread_ = std::thread(&RdmaEndpoint::cq_poll_loop, this);
    return true;
}

bool RdmaEndpoint::rdma_bind(const std::string& ip, int port) {
    if (!initialized_) rdma_init();
    return conn_.server_bind(ip, port);
}

void* RdmaEndpoint::bound_device_context() const {
    return conn_.bound_verbs();
}

bool RdmaEndpoint::rdma_start_listen(int backlog) {
    if (!conn_.start_listen(backlog)) return false;
    server_running_ = true;
    server_thread_ = std::thread(&RdmaEndpoint::server_dispatch_loop, this);
    return true;
}

bool RdmaEndpoint::rdma_listen(const std::string& ip, int port) {
    if (!rdma_bind(ip, port)) return false;
    return rdma_start_listen();
}

void RdmaEndpoint::server_dispatch_loop() {
    // WBS 6.2: accepts an unbounded sequence of clients *concurrently* --
    // each accept_into()'d peer gets its own worker thread (its own CQ, per
    // RdmaContext::init_with_shared_pd()), so a second client no longer has
    // to wait for the first one to disconnect before the listener can
    // accept it (see docs/architecture/rdma-connection-manager-parallelization.md).
    // This loop owns every worker thread it spawns and joins all of them
    // before returning.
    std::vector<PeerWorker> workers;
    auto reap_finished = [&workers]() {
        workers.erase(std::remove_if(workers.begin(), workers.end(), [](PeerWorker& w) {
            if (!w.finished->load()) return false;
            if (w.thread.joinable()) w.thread.join();
            return true;
        }), workers.end());
    };
    while (server_running_) {
        auto peer = std::make_shared<RdmaConnection>();
        if (!conn_.accept_into(*peer)) {
            if (server_running_) LOG_WARN("RdmaEndpoint", "accept_into failed, retrying");
            continue;
        }
        LOG_INFO("RdmaEndpoint", "RDMA peer accepted, one-sided WRITE/READ now served by hardware");
        auto finished = std::make_shared<std::atomic<bool>>(false);
        workers.push_back({std::thread([this, peer, finished]() {
            service_peer(peer);
            finished->store(true);
        }), finished});
        reap_finished();
    }
    for (auto& w : workers) if (w.thread.joinable()) w.thread.join();
}

void RdmaEndpoint::service_peer(std::shared_ptr<RdmaConnection> peer) {
    // Defense in depth: an exception escaping a worker thread's entry
    // function is uncaught -> std::terminate() -> the entire process dies,
    // taking every other concurrently-served peer down with it (see the
    // Mock Mode variant of this function for why this matters, R4-01).
    try {
        service_peer_cq(*peer);
    } catch (const std::exception& e) {
        LOG_ERROR("RdmaEndpoint", "peer worker threw: " << e.what() << ", dropping this connection");
    } catch (...) {
        LOG_ERROR("RdmaEndpoint", "peer worker threw non-std exception, dropping this connection");
    }
    peer->disconnect_peer();
}

// Drains one peer's own CQ and detects its disconnect. Real RDMA one-sided
// WRITE/READ are serviced by the RNIC directly against the registered MR
// with zero target-side CPU involvement, so this is only needed to free
// completed WC slots and notice when the peer hangs up -- unlike
// cq_poll_loop() (client role), nothing server-side ever calls
// rdma_write/read/send/recv against a peer connection, so there is no
// completion_queue_ to push into here.
void RdmaEndpoint::service_peer_cq(RdmaConnection& peer) {
    if (echo_mode_) { service_peer_echo(peer); return; }
    void* cq = peer.context().cq();
    if (!cq) return;
    ibv_wc wc;
    while (server_running_) {
        int n = ibv_poll_cq(static_cast<ibv_cq*>(cq), 1, &wc);
        if (n < 0) {
            LOG_ERROR("RdmaEndpoint", "ibv_poll_cq error");
            break;
        }
        if (n == 0) {
            if (peer.peer_disconnected()) {
                LOG_INFO("RdmaEndpoint", "peer disconnected, closing connection");
                break;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            continue;
        }
        if (wc.status != IBV_WC_SUCCESS) {
            LOG_ERROR("RdmaEndpoint", "peer completion error: " << ibv_wc_status_str(wc.status));
            break;
        }
    }
}

// WBS CERT-01 (공인인증 성능평가, cmd-rtt test): active two-sided echo loop
// for the PASSIVE/listener role, only ever entered when enable_echo_responder()
// was called on the listening endpoint (see service_peer_cq() above) -- the
// production Tensor/Memory RDMA listener never sets echo_mode_, so this
// never runs against that path. No sleep in the idle-poll branch: this is
// the server-side half of a sub-100us RTT measurement, where the 200us
// sleep service_peer_cq() uses above would itself dominate the budget.
void RdmaEndpoint::service_peer_echo(RdmaConnection& peer) {
    void* cq = peer.context().cq();
    if (!cq) return;
    std::vector<uint8_t> buf(echo_msg_size_);
    MemoryRegionInfo mri = RdmaMemoryManager::register_region(peer.context().pd(), buf.data(), buf.size(), true);
    if (mri.rkey == 0) {
        LOG_ERROR("RdmaEndpoint", "service_peer_echo: register_region failed");
        return;
    }
    auto* mr = static_cast<ibv_mr*>(mri.mr_handle);
    auto* qp = static_cast<ibv_qp*>(peer.qp_mgr().qp());

    auto post_recv_once = [&]() -> bool {
        ibv_sge sge{};
        sge.addr = reinterpret_cast<uint64_t>(buf.data());
        sge.length = static_cast<uint32_t>(buf.size());
        sge.lkey = mr->lkey;
        ibv_recv_wr wr{};
        ibv_recv_wr* bad = nullptr;
        wr.wr_id = 300;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        return ibv_post_recv(qp, &wr, &bad) == 0;
    };

    // WBS CERT-02: pre-post echo_window_ RECV WRs up front (default 1,
    // unchanged from WBS CERT-01's original behavior) instead of just one,
    // so a client pipelining up to that many outstanding sends
    // (rdma_ping_pool_*()) never outruns this side's posted RECV WRs and
    // hits a fatal RNR. Every WR targets the SAME shared `buf` address --
    // content is never read by either side (see the echo-send comment
    // below), only RC QP's guaranteed FIFO delivery order is used for
    // correlation, so sharing one destination buffer across multiple
    // pre-posted RECV WRs is safe: each is still a distinct queue entry the
    // HCA consumes and completes independently.
    const int window = echo_window_ > 0 ? echo_window_ : 1;
    for (int i = 0; i < window; ++i) {
        if (!post_recv_once()) {
            LOG_ERROR("RdmaEndpoint", "service_peer_echo: initial post_recv failed (slot "
                      << i << "/" << window << ")");
            RdmaMemoryManager::deregister_region(mri);
            return;
        }
    }

    ibv_wc wc;
    while (server_running_) {
        int n = ibv_poll_cq(static_cast<ibv_cq*>(cq), 1, &wc);
        if (n < 0) {
            LOG_ERROR("RdmaEndpoint", "service_peer_echo: ibv_poll_cq error");
            break;
        }
        if (n == 0) {
            if (peer.peer_disconnected()) {
                LOG_INFO("RdmaEndpoint", "service_peer_echo: peer disconnected, closing connection");
                break;
            }
            continue; // busy-spin, no sleep -- see function comment
        }
        if (wc.status != IBV_WC_SUCCESS) {
            LOG_ERROR("RdmaEndpoint", "service_peer_echo: completion error: " << ibv_wc_status_str(wc.status));
            break;
        }
        if (wc.opcode == IBV_WC_RECV) {
            // Re-arm the recv queue BEFORE replying, not after the echo
            // send's own completion -- the client's rdma_ping() considers a
            // round trip finished as soon as ITS recv completion for the
            // echo arrives, which can race ahead of this server noticing its
            // own send completion. Rearming reactively (on IBV_WC_SEND, as
            // this used to) left a window with zero recv WRs posted, during
            // which the client's next ping hit RNR NAK -- and an RNR retry
            // exhaustion is a fatal QP error (IB spec), not a transient one,
            // which is what intermittently killed long cmd-rtt runs
            // (reproduced at ~4600/10000 iterations). Posting the SEND and
            // RECV are independent queue operations, so there is no need to
            // wait for one before issuing the other.
            if (!post_recv_once()) {
                LOG_ERROR("RdmaEndpoint", "service_peer_echo: re-post_recv failed");
                break;
            }
            // Echo the exact bytes straight back, no processing -- this
            // measures the RDMA NIC send/receive round trip itself (the
            // cmd-rtt test's measurement boundary), not any application
            // logic on the Node Agent side.
            ibv_sge sge{};
            sge.addr = reinterpret_cast<uint64_t>(buf.data());
            sge.length = static_cast<uint32_t>(buf.size());
            sge.lkey = mr->lkey;
            ibv_send_wr wr{};
            ibv_send_wr* bad = nullptr;
            wr.wr_id = 301;
            wr.sg_list = &sge;
            wr.num_sge = 1;
            wr.opcode = IBV_WR_SEND;
            wr.send_flags = IBV_SEND_SIGNALED;
            if (ibv_post_send(qp, &wr, &bad) != 0) {
                LOG_ERROR("RdmaEndpoint", "service_peer_echo: ibv_post_send(echo) failed");
                break;
            }
        } else if (wc.opcode == IBV_WC_SEND) {
            // Just the echo's own local send-completion draining off the CQ
            // -- the recv was already rearmed above, nothing else to do.
        }
    }
    RdmaMemoryManager::deregister_region(mri);
}

// Client role only (rdma_connect()): polls conn_'s own CQ and pushes
// completions for rdma_write/read/send/recv's wait_completion() to consume.
void RdmaEndpoint::cq_poll_loop() {
    void* cq = conn_.context().cq();
    if (!cq) return;
    ibv_wc wc;
    while (cq_running_) {
        int n = ibv_poll_cq(static_cast<ibv_cq*>(cq), 1, &wc);
        if (n < 0) {
            LOG_ERROR("RdmaEndpoint", "ibv_poll_cq error");
            break;
        }
        if (n == 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            continue;
        }
        if (wc.status != IBV_WC_SUCCESS) {
            LOG_ERROR("RdmaEndpoint", "completion error: " << ibv_wc_status_str(wc.status));
            push_completion(1);
        } else {
            push_completion(0);
        }
    }
}

static bool post_one_send(RdmaConnection& conn, ibv_wr_opcode opcode, void* local_buf, size_t size,
                           uint64_t remote_addr, uint32_t rkey, uint32_t local_lkey) {
    ibv_sge sge{};
    sge.addr = reinterpret_cast<uint64_t>(local_buf);
    sge.length = static_cast<uint32_t>(size);
    sge.lkey = local_lkey;

    ibv_send_wr wr{};
    ibv_send_wr* bad = nullptr;
    wr.wr_id = 1;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = opcode;
    wr.send_flags = IBV_SEND_SIGNALED;
    if (opcode == IBV_WR_RDMA_WRITE || opcode == IBV_WR_RDMA_READ) {
        wr.wr.rdma.remote_addr = remote_addr;
        wr.wr.rdma.rkey = rkey;
    }
    auto* qp = static_cast<ibv_qp*>(conn.qp_mgr().qp());
    return ibv_post_send(qp, &wr, &bad) == 0;
}

bool RdmaEndpoint::rdma_write(void* local_buf, uint64_t remote_addr, uint32_t rkey, size_t size) {
    if (!conn_.is_connected()) { LOG_ERROR("RdmaEndpoint", "rdma_write: not connected"); return false; }
    MemoryRegionInfo tmp = RdmaMemoryManager::register_region(conn_.context().pd(), local_buf, size, false);
    if (tmp.rkey == 0) return false;
    auto* mr = static_cast<ibv_mr*>(tmp.mr_handle);

    bool ok = post_one_send(conn_, IBV_WR_RDMA_WRITE, local_buf, size, remote_addr, rkey, mr->lkey);
    if (ok) ok = wait_completion(5000);
    if (!RdmaMemoryManager::deregister_region(tmp)) { // PAT-01 Q10: log-only, see rdma_cleanup() above
        LOG_ERROR("RdmaEndpoint", "rdma_write: deregister_region failed for local scratch MR");
    }

    LOG_INFO("RdmaEndpoint", "RDMA WRITE " << size << " bytes -> remote_addr=0x" << std::hex << remote_addr
             << " rkey=0x" << rkey << std::dec << (ok ? " OK" : " FAILED"));
    return ok;
}

bool RdmaEndpoint::rdma_read(void* local_buf, uint64_t remote_addr, uint32_t rkey, size_t size) {
    if (!conn_.is_connected()) { LOG_ERROR("RdmaEndpoint", "rdma_read: not connected"); return false; }
    MemoryRegionInfo tmp = RdmaMemoryManager::register_region(conn_.context().pd(), local_buf, size, true);
    if (tmp.rkey == 0) return false;
    auto* mr = static_cast<ibv_mr*>(tmp.mr_handle);

    bool ok = post_one_send(conn_, IBV_WR_RDMA_READ, local_buf, size, remote_addr, rkey, mr->lkey);
    if (ok) ok = wait_completion(5000);
    if (!RdmaMemoryManager::deregister_region(tmp)) { // PAT-01 Q10: log-only, see rdma_cleanup() above
        LOG_ERROR("RdmaEndpoint", "rdma_read: deregister_region failed for local scratch MR");
    }

    LOG_INFO("RdmaEndpoint", "RDMA READ " << size << " bytes <- remote_addr=0x" << std::hex << remote_addr
             << " rkey=0x" << rkey << std::dec << (ok ? " OK" : " FAILED"));
    return ok;
}

bool RdmaEndpoint::rdma_send(void* buffer, size_t size) {
    if (!conn_.is_connected()) { LOG_ERROR("RdmaEndpoint", "rdma_send: not connected"); return false; }
    MemoryRegionInfo tmp = RdmaMemoryManager::register_region(conn_.context().pd(), buffer, size, false);
    if (tmp.rkey == 0) return false;
    auto* mr = static_cast<ibv_mr*>(tmp.mr_handle);

    bool ok = post_one_send(conn_, IBV_WR_SEND, buffer, size, 0, 0, mr->lkey);
    if (ok) ok = wait_completion(5000);
    if (!RdmaMemoryManager::deregister_region(tmp)) { // PAT-01 Q10: log-only, see rdma_cleanup() above
        LOG_ERROR("RdmaEndpoint", "rdma_send: deregister_region failed for local scratch MR");
    }
    return ok;
}

bool RdmaEndpoint::rdma_recv(void* buffer, size_t size, int timeout_ms) {
    if (!conn_.is_connected()) { LOG_ERROR("RdmaEndpoint", "rdma_recv: not connected"); return false; }
    MemoryRegionInfo tmp = RdmaMemoryManager::register_region(conn_.context().pd(), buffer, size, true);
    if (tmp.rkey == 0) return false;
    auto* mr = static_cast<ibv_mr*>(tmp.mr_handle);

    ibv_sge sge{};
    sge.addr = reinterpret_cast<uint64_t>(buffer);
    sge.length = static_cast<uint32_t>(size);
    sge.lkey = mr->lkey;

    ibv_recv_wr wr{};
    ibv_recv_wr* bad = nullptr;
    wr.wr_id = 2;
    wr.sg_list = &sge;
    wr.num_sge = 1;

    auto* qp = static_cast<ibv_qp*>(conn_.qp_mgr().qp());
    bool ok = ibv_post_recv(qp, &wr, &bad) == 0;
    if (ok) ok = wait_completion(timeout_ms);
    if (!RdmaMemoryManager::deregister_region(tmp)) { // PAT-01 Q10: log-only, see rdma_cleanup() above
        LOG_ERROR("RdmaEndpoint", "rdma_recv: deregister_region failed for local scratch MR");
    }
    return ok;
}

// WBS CERT-01 (cmd-rtt test, ACTIVE/client role): stops cq_poll_loop()'s
// background thread so rdma_ping() below can busy-poll conn_'s CQ itself
// without the two threads racing to steal each other's completions (whoever
// calls ibv_poll_cq first consumes the WC) -- see header comment. Safe to
// call only once, right after rdma_connect() and before any rdma_ping*()
// call; rdma_write/read/send/recv must not be used on this connection
// afterward (they depend on cq_poll_loop() pushing into completion_queue_).
void RdmaEndpoint::rdma_disable_background_cq_thread() {
    if (cq_running_) {
        cq_running_ = false;
        if (cq_thread_.joinable()) cq_thread_.join();
    }
}

bool RdmaEndpoint::rdma_ping_prepare(size_t msg_size) {
    if (!conn_.is_connected()) { LOG_ERROR("RdmaEndpoint", "rdma_ping_prepare: not connected"); return false; }
    ping_msg_size_ = msg_size;
    ping_send_buf_.assign(msg_size, 0);
    ping_recv_buf_.assign(msg_size, 0);
    ping_send_mri_ = RdmaMemoryManager::register_region(conn_.context().pd(), ping_send_buf_.data(), msg_size, false);
    ping_recv_mri_ = RdmaMemoryManager::register_region(conn_.context().pd(), ping_recv_buf_.data(), msg_size, true);
    if (ping_send_mri_.rkey == 0 || ping_recv_mri_.rkey == 0) {
        LOG_ERROR("RdmaEndpoint", "rdma_ping_prepare: register_region failed");
        return false;
    }
    return true;
}

bool RdmaEndpoint::rdma_ping(uint64_t seq, std::chrono::steady_clock::time_point& out_send_ts,
                              std::chrono::steady_clock::time_point& out_recv_ts, int timeout_ms) {
    auto* qp = static_cast<ibv_qp*>(conn_.qp_mgr().qp());
    auto* send_mr = static_cast<ibv_mr*>(ping_send_mri_.mr_handle);
    auto* recv_mr = static_cast<ibv_mr*>(ping_recv_mri_.mr_handle);
    std::memcpy(ping_send_buf_.data(), &seq, std::min(sizeof(seq), ping_send_buf_.size()));

    // Post the recv BEFORE the send, so the echoed response always has
    // somewhere to land, however fast the responder answers.
    ibv_sge rsge{};
    rsge.addr = reinterpret_cast<uint64_t>(ping_recv_buf_.data());
    rsge.length = static_cast<uint32_t>(ping_msg_size_);
    rsge.lkey = recv_mr->lkey;
    ibv_recv_wr rwr{};
    ibv_recv_wr* bad_r = nullptr;
    rwr.wr_id = 400;
    rwr.sg_list = &rsge;
    rwr.num_sge = 1;
    if (ibv_post_recv(qp, &rwr, &bad_r) != 0) return false;

    ibv_sge ssge{};
    ssge.addr = reinterpret_cast<uint64_t>(ping_send_buf_.data());
    ssge.length = static_cast<uint32_t>(ping_msg_size_);
    ssge.lkey = send_mr->lkey;
    ibv_send_wr swr{};
    ibv_send_wr* bad_s = nullptr;
    swr.wr_id = 401;
    swr.sg_list = &ssge;
    swr.num_sge = 1;
    swr.opcode = IBV_WR_SEND;
    swr.send_flags = IBV_SEND_SIGNALED;

    // The measurement boundary this test certifies: client sends the
    // command over the RDMA Data Plane NIC (t_send, right before the post)
    // -> Node Agent's echo responder answers -> client's response arrives
    // (t_recv, the moment the RECV completion for it is polled).
    out_send_ts = std::chrono::steady_clock::now();
    if (ibv_post_send(qp, &swr, &bad_s) != 0) return false;

    void* cq = conn_.context().cq();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    bool got_send = false, got_recv = false;
    ibv_wc wc;
    while (!(got_send && got_recv)) {
        int n = ibv_poll_cq(static_cast<ibv_cq*>(cq), 1, &wc);
        if (n < 0) return false;
        if (n == 0) {
            if (std::chrono::steady_clock::now() > deadline) {
                LOG_ERROR("RdmaEndpoint", "rdma_ping: timed out waiting for completion, seq=" << seq);
                return false;
            }
            continue; // busy-spin, no sleep -- this is the measurement itself
        }
        if (wc.status != IBV_WC_SUCCESS) {
            LOG_ERROR("RdmaEndpoint", "rdma_ping: completion error: " << ibv_wc_status_str(wc.status));
            return false;
        }
        if (wc.opcode == IBV_WC_RECV) {
            out_recv_ts = std::chrono::steady_clock::now();
            got_recv = true;
        } else if (wc.opcode == IBV_WC_SEND) {
            got_send = true;
        }
    }
    return true;
}

void RdmaEndpoint::rdma_ping_cleanup() {
    if (ping_send_mri_.rkey != 0) RdmaMemoryManager::deregister_region(ping_send_mri_);
    if (ping_recv_mri_.rkey != 0) RdmaMemoryManager::deregister_region(ping_recv_mri_);
    ping_send_mri_ = MemoryRegionInfo{};
    ping_recv_mri_ = MemoryRegionInfo{};
    ping_send_buf_.clear();
    ping_recv_buf_.clear();
}

// WBS CERT-02 (논문 Principle #1, Async with Outstanding Request): see the
// header comment for the full call contract. pool_send_buf_ holds `window`
// static chunks -- written once below and never rewritten, since nothing
// ever reads the echoed bytes back (only FIFO arrival order correlates a
// completion to a request) -- so there is no reuse-before-the-HCA-is-done
// hazard even though several sends may be outstanding against different
// slots at once. pool_recv_buf_ is a single chunk shared by every
// pre-posted RECV WR, for the same reason this is safe on the peer's
// service_peer_echo() side (see that function's comment).
bool RdmaEndpoint::rdma_ping_pool_prepare(size_t msg_size, int window) {
    if (!conn_.is_connected()) { LOG_ERROR("RdmaEndpoint", "rdma_ping_pool_prepare: not connected"); return false; }
    if (window < 1) window = 1;
    pool_msg_size_ = msg_size;
    pool_window_ = window;
    pool_next_slot_ = 0;
    pool_send_buf_.assign(static_cast<size_t>(window) * msg_size, 0);
    pool_recv_buf_.assign(msg_size, 0);
    pool_send_mri_ = RdmaMemoryManager::register_region(conn_.context().pd(), pool_send_buf_.data(),
                                                          pool_send_buf_.size(), false);
    pool_recv_mri_ = RdmaMemoryManager::register_region(conn_.context().pd(), pool_recv_buf_.data(), msg_size, true);
    if (pool_send_mri_.rkey == 0 || pool_recv_mri_.rkey == 0) {
        LOG_ERROR("RdmaEndpoint", "rdma_ping_pool_prepare: register_region failed");
        return false;
    }

    auto* qp = static_cast<ibv_qp*>(conn_.qp_mgr().qp());
    auto* recv_mr = static_cast<ibv_mr*>(pool_recv_mri_.mr_handle);
    for (int i = 0; i < window; ++i) {
        ibv_sge rsge{};
        rsge.addr = reinterpret_cast<uint64_t>(pool_recv_buf_.data());
        rsge.length = static_cast<uint32_t>(msg_size);
        rsge.lkey = recv_mr->lkey;
        ibv_recv_wr rwr{};
        ibv_recv_wr* bad_r = nullptr;
        rwr.wr_id = 500;
        rwr.sg_list = &rsge;
        rwr.num_sge = 1;
        if (ibv_post_recv(qp, &rwr, &bad_r) != 0) {
            LOG_ERROR("RdmaEndpoint", "rdma_ping_pool_prepare: post_recv failed (slot " << i << "/" << window << ")");
            return false;
        }
    }
    return true;
}

bool RdmaEndpoint::rdma_ping_pool_send(std::chrono::steady_clock::time_point& out_send_ts) {
    auto* qp = static_cast<ibv_qp*>(conn_.qp_mgr().qp());
    auto* send_mr = static_cast<ibv_mr*>(pool_send_mri_.mr_handle);
    uint8_t* slot_addr = pool_send_buf_.data() + static_cast<size_t>(pool_next_slot_) * pool_msg_size_;
    pool_next_slot_ = (pool_next_slot_ + 1) % pool_window_;

    ibv_sge ssge{};
    ssge.addr = reinterpret_cast<uint64_t>(slot_addr);
    ssge.length = static_cast<uint32_t>(pool_msg_size_);
    ssge.lkey = send_mr->lkey;
    ibv_send_wr swr{};
    ibv_send_wr* bad_s = nullptr;
    swr.wr_id = 501;
    swr.sg_list = &ssge;
    swr.num_sge = 1;
    swr.opcode = IBV_WR_SEND;
    swr.send_flags = IBV_SEND_SIGNALED;

    out_send_ts = std::chrono::steady_clock::now();
    return ibv_post_send(qp, &swr, &bad_s) == 0;
}

bool RdmaEndpoint::rdma_ping_pool_poll(std::chrono::steady_clock::time_point& out_recv_ts, int timeout_ms) {
    // Waits for the next IBV_WC_RECV (an echo arriving); our own
    // IBV_WC_SEND local completions (pings leaving the wire) are drained
    // and discarded, exactly like service_peer_echo() does on the peer --
    // they carry no timing information this test needs.
    void* cq = conn_.context().cq();
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    ibv_wc wc;
    while (true) {
        int n = ibv_poll_cq(static_cast<ibv_cq*>(cq), 1, &wc);
        if (n < 0) return false;
        if (n == 0) {
            if (std::chrono::steady_clock::now() > deadline) {
                LOG_ERROR("RdmaEndpoint", "rdma_ping_pool_poll: timed out waiting for completion");
                return false;
            }
            continue; // busy-spin, no sleep -- this is the measurement itself
        }
        if (wc.status != IBV_WC_SUCCESS) {
            LOG_ERROR("RdmaEndpoint", "rdma_ping_pool_poll: completion error: " << ibv_wc_status_str(wc.status));
            return false;
        }
        if (wc.opcode == IBV_WC_RECV) {
            out_recv_ts = std::chrono::steady_clock::now();
            // Re-arm immediately -- same RNR-avoidance rationale as
            // service_peer_echo()'s re-post (see that function's comment).
            auto* qp = static_cast<ibv_qp*>(conn_.qp_mgr().qp());
            auto* recv_mr = static_cast<ibv_mr*>(pool_recv_mri_.mr_handle);
            ibv_sge rsge{};
            rsge.addr = reinterpret_cast<uint64_t>(pool_recv_buf_.data());
            rsge.length = static_cast<uint32_t>(pool_msg_size_);
            rsge.lkey = recv_mr->lkey;
            ibv_recv_wr rwr{};
            ibv_recv_wr* bad_r = nullptr;
            rwr.wr_id = 500;
            rwr.sg_list = &rsge;
            rwr.num_sge = 1;
            if (ibv_post_recv(qp, &rwr, &bad_r) != 0) {
                LOG_ERROR("RdmaEndpoint", "rdma_ping_pool_poll: re-post_recv failed");
                return false;
            }
            return true;
        }
        // IBV_WC_SEND: our own ping leaving the wire -- loop back and keep
        // waiting for the matching RECV.
    }
}

void RdmaEndpoint::rdma_ping_pool_cleanup() {
    if (pool_send_mri_.rkey != 0) RdmaMemoryManager::deregister_region(pool_send_mri_);
    if (pool_recv_mri_.rkey != 0) RdmaMemoryManager::deregister_region(pool_recv_mri_);
    pool_send_mri_ = MemoryRegionInfo{};
    pool_recv_mri_ = MemoryRegionInfo{};
    pool_send_buf_.clear();
    pool_recv_buf_.clear();
}

#endif // ENABLE_MOCK_RDMA
