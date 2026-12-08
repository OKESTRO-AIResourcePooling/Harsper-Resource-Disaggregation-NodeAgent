#pragma once
#include <cstdint>
#include <string>
#include <atomic>
#include <thread>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <vector>
#include <memory>
#include <chrono>
#include "rdma_connection.h"
#include "rdma_memory.h"

// RdmaEndpoint is the single public façade the rest of the system (Host
// Agent, Node Agent, resource_client) programs against for the RDMA Data
// Plane. It implements the exact operation set required by the design spec:
//
//   rdma_init / rdma_create_endpoint / rdma_connect / rdma_register_memory /
//   rdma_write / rdma_read / rdma_send / rdma_recv / rdma_poll_completion /
//   rdma_cleanup
//
// as methods (rather than free functions) so an endpoint's state -- its
// connection, registered memory region, and background threads -- has a
// clear owner and destructor-driven cleanup.
//
// Real RDMA Mode: backed by libibverbs + librdmacm (RdmaConnection/RdmaQp/
// RdmaContext). One-sided WRITE/READ are serviced entirely by the RNIC with
// zero target-side CPU involvement, exactly like real RDMA.
//
// Mock RDMA Mode (ENABLE_MOCK_RDMA): backed by a plain TCP socket. Because
// there is no NIC to silently perform the one-sided DMA, a background
// dispatch thread on the passive/target side intercepts WRITE/READ frames
// and performs the equivalent memcpy against the locally registered buffer
// (looked up by rkey). This is documented as the Mock Mode compromise.
class RdmaEndpoint {
public:
    RdmaEndpoint();
    ~RdmaEndpoint();

    bool rdma_init();
    bool rdma_create_endpoint(); // kept distinct per spec; currently == rdma_init()
    void rdma_cleanup();

    // Real Mode only: use a pre-opened RdmaContext (its pd/cq) instead of
    // building a fresh one from the accepted connection's cm_id. Lets a
    // passive/listening endpoint (Node Agent) register memory before any
    // client has connected. Must be called after rdma_bind() (so the shared
    // RdmaContext can be initialized from bound_device_context() -- see its
    // doc comment for why it must NOT come from a separately
    // ibv_open_device()'d context) and before rdma_start_listen(). No-op in
    // Mock Mode.
    void attach_shared_context(RdmaContext* shared) { conn_.use_external_context(shared); }

    // Active/initiator role (used by resource_client and any node-to-node client).
    bool rdma_connect(const std::string& ip, int port);

    // Passive/target role, split in two so a caller can register memory
    // (via attach_shared_context()) *between* resolving the local device and
    // actually accepting connections:
    //   rdma_bind() -> attach_shared_context()+rdma_register_memory() -> rdma_start_listen()
    // bound_device_context(): Real Mode ibv_context* resolved by rdma_bind()
    // (valid only after it returns true); always nullptr in Mock Mode.
    bool rdma_bind(const std::string& ip, int port);
    void* bound_device_context() const;
    bool rdma_start_listen(int backlog = 16);

    // Convenience one-shot for callers that don't need to register memory
    // ahead of time: rdma_bind() + rdma_start_listen().
    bool rdma_listen(const std::string& ip, int port);
    void rdma_stop_listen();

    // Registers memory that a remote peer may target with RDMA WRITE/READ.
    bool rdma_register_memory(void* buffer, size_t size, bool enable_write = true);
    uint32_t local_rkey() const { return mr_info_.rkey; }
    uint64_t local_remote_addr() const { return mr_info_.remote_addr; }

    bool rdma_write(void* local_buf, uint64_t remote_addr, uint32_t rkey, size_t size);
    bool rdma_read(void* local_buf, uint64_t remote_addr, uint32_t rkey, size_t size);
    bool rdma_send(void* buffer, size_t size);
    bool rdma_recv(void* buffer, size_t size, int timeout_ms = 5000);
    bool rdma_poll_completion(int timeout_ms = 3000);

    // WBS CERT-01 (공인인증 성능평가, cmd-rtt test): opt-in active two-sided
    // echo responder for the PASSIVE/listener role -- used only by a
    // dedicated listener (e.g. node_agent's --cmd-rtt-port, see
    // node_agent.cpp), never by the production Tensor/Memory RDMA listener.
    // Must be called before rdma_start_listen()/rdma_listen(). When unset
    // (the default), service_peer_cq()'s existing one-sided WRITE/READ
    // passive-drain behavior is 100% unchanged.
    void enable_echo_responder(size_t msg_size) { echo_mode_ = true; echo_msg_size_ = msg_size; }

    // Low-latency two-sided ping/pong for the ACTIVE/client role, paired
    // with a peer that has enable_echo_responder() set. Unlike rdma_send()/
    // rdma_recv() above, these never register/deregister memory per call
    // (that alone costs far more than a sub-100us RTT budget) and never go
    // through cq_poll_loop()'s background thread (its up-to-200us idle-poll
    // sleep would itself dominate the measurement) -- they busy-poll the
    // connection's own CQ directly. Call rdma_connect() then
    // rdma_disable_background_cq_thread() once, then rdma_ping_prepare()
    // once, then rdma_ping() repeatedly, then rdma_ping_cleanup() once.
    void rdma_disable_background_cq_thread();
    bool rdma_ping_prepare(size_t msg_size);
    bool rdma_ping(uint64_t seq, std::chrono::steady_clock::time_point& out_send_ts,
                   std::chrono::steady_clock::time_point& out_recv_ts, int timeout_ms = 1000);
    void rdma_ping_cleanup();

    // WBS CERT-02 (논문 "Characterizing Network Requirements for GPU API
    // Remoting", Principle #1 Async with Outstanding Request 검증): up to
    // `window` ping requests may be outstanding on the wire at once, instead
    // of rdma_ping()'s strict send-wait-recv-wait. Correlation relies only
    // on RC QP's guaranteed per-connection FIFO delivery order (echoed
    // content is never read back), so one shared recv buffer serves every
    // pre-posted RECV WR and a small ring of `window` static send buffers
    // is enough -- see rdma_endpoint.cpp for the full rationale. The peer
    // must call set_echo_window(window) (or larger) before listening, or
    // the peer's single pre-posted RECV WR (the pre-CERT-02 default) will
    // be outrun by this many outstanding sends and the QP will hit a fatal
    // RNR -- the same failure mode rdma_ping() avoids by staying at
    // window=1. Call order: rdma_connect() -> rdma_disable_background_cq_thread()
    // -> rdma_ping_pool_prepare() -> rdma_ping_pool_send()/rdma_ping_pool_poll()
    // repeatedly (caller keeps at most `window` sends outstanding) ->
    // rdma_ping_pool_cleanup().
    void set_echo_window(int window) { echo_window_ = window; }
    bool rdma_ping_pool_prepare(size_t msg_size, int window);
    bool rdma_ping_pool_send(std::chrono::steady_clock::time_point& out_send_ts);
    bool rdma_ping_pool_poll(std::chrono::steady_clock::time_point& out_recv_ts, int timeout_ms = 1000);
    void rdma_ping_pool_cleanup();

    bool is_connected() const { return conn_.is_connected(); }

private:
    RdmaConnection conn_;
    MemoryRegionInfo mr_info_;
    bool initialized_ = false;

    std::thread server_thread_;
    std::atomic<bool> server_running_{false};

    std::thread cq_thread_;
    std::atomic<bool> cq_running_{false};

    std::mutex recv_queue_mutex_;
    std::condition_variable recv_queue_cv_;
    std::queue<std::vector<uint8_t>> recv_queue_;

    std::mutex completion_mutex_;
    std::condition_variable completion_cv_;
    std::queue<int> completion_queue_; // 0 == success

    // WBS 6.2: one accept_into()'d peer per worker thread, serviced
    // concurrently (docs/architecture/rdma-connection-manager-parallelization.md).
    // server_dispatch_loop() owns the worker threads' lifetime entirely: it
    // joins every still-running one before returning, so by the time
    // rdma_cleanup()/rdma_stop_listen() finish joining server_thread_,
    // nothing is left running.
    struct PeerWorker {
        std::thread thread;
        std::shared_ptr<std::atomic<bool>> finished;
    };
    void server_dispatch_loop();             // accepts peers, spawns one worker each
    void service_peer(std::shared_ptr<RdmaConnection> peer); // one worker's body (either mode)
    void service_mock_connection(RdmaConnection& peer); // Mock Mode: reads/serves frames for one peer
    void service_peer_cq(RdmaConnection& peer);        // Real Mode: polls one peer's own CQ
    void service_peer_echo(RdmaConnection& peer);      // echo_mode_ branch of the above (both modes)
    void cq_poll_loop();         // Client role only: drains ibv_poll_cq into completion_queue_.

    void push_completion(int status);
    bool wait_completion(int timeout_ms);

    bool echo_mode_ = false;
    size_t echo_msg_size_ = 64;
    int echo_window_ = 1; // WBS CERT-02: service_peer_echo() keeps this many RECV WRs pre-posted

    // rdma_ping_prepare()'s registered scratch buffers, reused across every
    // rdma_ping() call so the hot loop never registers/deregisters memory.
    std::vector<uint8_t> ping_send_buf_, ping_recv_buf_;
    MemoryRegionInfo ping_send_mri_{}, ping_recv_mri_{};
    size_t ping_msg_size_ = 0;

    // WBS CERT-02: rdma_ping_pool_*()'s state -- a pool_window_-deep sliding
    // window. pool_send_buf_ holds pool_window_ static chunks (one per
    // slot, written once and never updated -- content is never read back);
    // pool_recv_buf_ is a single chunk shared by every pre-posted RECV WR.
    std::vector<uint8_t> pool_send_buf_, pool_recv_buf_;
    MemoryRegionInfo pool_send_mri_{}, pool_recv_mri_{};
    size_t pool_msg_size_ = 0;
    int pool_window_ = 0;
    int pool_next_slot_ = 0;
};
