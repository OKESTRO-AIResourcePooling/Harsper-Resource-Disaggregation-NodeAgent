#pragma once
#include <cstdint>
#include <string>
#include "rdma_context.h"
#include "rdma_qp.h"

// Represents one RDMA (Real Mode) or plain-TCP (Mock Mode) data-plane
// connection between two RDMA Endpoints.
//
// Real Mode ownership chain: rdma_event_channel -> rdma_cm_id -> (pd, cq via
// RdmaContext) -> qp (via RdmaQp). Connection setup follows the standard
// librdmacm client/server handshake:
//   client: resolve_addr -> resolve_route -> create qp -> rdma_connect -> ESTABLISHED
//   server: bind_addr -> listen -> [CONNECT_REQUEST] -> create qp -> rdma_accept -> ESTABLISHED
//
// Mock Mode: a plain TCP socket stands in for the QP; RDMA verbs are
// emulated with a small framed protocol (see rdma_endpoint.cpp).
class RdmaConnection {
public:
    RdmaConnection();
    ~RdmaConnection();

    bool client_connect(const std::string& ip, int port);

    // Binds and listens; blocks the calling thread inside accept_into() until
    // a peer connects. Designed to be called from a dedicated server thread.
    // Convenience wrapper for server_bind() + start_listen().
    bool server_listen(const std::string& ip, int port);

    // Split out of server_listen() so a caller can register memory against
    // the listening socket's own resolved device (bound_verbs()) *between*
    // binding and actually listening -- see RdmaContext::init()'s doc
    // comment for why a second, independently ibv_open_device()'d
    // RdmaContext must not coexist with this listener in Real Mode (it
    // starves the rdma_cm event channel: the accept thread blocks forever
    // in the kernel's ucma_get_event with CONNECT_REQUEST never delivered,
    // confirmed via /proc/<tid>/wchan -- see known-issues.md ISSUE-005).
    bool server_bind(const std::string& ip, int port);
    bool start_listen(int backlog = 16);
    // Real Mode: the ibv_context resolved by server_bind()'s rdma_bind_addr
    // (valid only after server_bind() succeeds). Mock Mode: always nullptr.
    void* bound_verbs() const;

    // WBS 6.2: accepts exactly one peer and populates `out_peer` with it --
    // `this` stays listener-only (its own cm_id_/ctx_/qp_mgr_ are never
    // touched), so the caller can call accept_into() again immediately on a
    // *different* thread while `out_peer` is serviced concurrently on this
    // one (docs/architecture/rdma-connection-manager-parallelization.md
    // §3.1). Real Mode: migrates the accepted cm_id onto a brand new event
    // channel of its own (`rdma_migrate_id`) so `out_peer.peer_disconnected()`
    // never races another peer's events on the shared listening channel; if
    // `use_external_context()` was called on `this`, `out_peer`'s context is
    // built via `init_with_shared_pd()` against it (shared PD, new CQ) --
    // otherwise a fresh one-off RdmaContext is built from the peer's own
    // resolved verbs context, matching the pre-6.2 single-connection
    // behavior. Mock Mode: plain ::accept(), no migration needed.
    bool accept_into(RdmaConnection& out_peer);

    // Real Mode only: non-blocking check for whether the currently accepted
    // peer has sent RDMA_CM_EVENT_DISCONNECTED. The CQ alone cannot detect
    // this -- a clean rdma_disconnect() produces no completion, so without
    // this check a CQ-polling loop runs forever once its peer cleanly hangs
    // up (confirmed via cross-machine testing -- see known-issues.md
    // ISSUE-005, software-errata ERR-015). Always false in Mock Mode
    // (disconnect is detected via plain socket EOF instead, see
    // service_mock_connection()).
    bool peer_disconnected();

    // Tears down only this connection's own state (cm_id/qp/ctx/event_channel
    // or mock_fd) -- safe to call on a peer object populated by accept_into()
    // without affecting the listener or any other peer. disconnect() (below)
    // additionally tears down the *listener* fields, so only the listener
    // instance should ever call it.
    void disconnect_peer();

    // Wakes a thread currently blocked inside accept_into() waiting for the
    // next peer, without touching any resource accept_into() might still be
    // reading (that race -- destroying the listening socket/cm_id while
    // another thread blocks on it -- is exactly ERR-004's "close() doesn't
    // reliably wake a blocking accept()" in Mock Mode, and the Real Mode
    // equivalent found via node_agent shutdown testing, ERR-017). Callers
    // must call this and join() the accept thread *before* disconnect(),
    // never the other way around. Listener-only (a peer object has no
    // stop_fd_ of its own -- its service loop instead polls a shared
    // atomic<bool> owned by RdmaEndpoint, since CQ servicing already wakes
    // up periodically and has no indefinite blocking wait to interrupt).
    void request_stop();

    // When set (Real Mode, server role), accept_into() builds each accepted
    // peer's context against this pre-existing PD instead of a fresh
    // one-off RdmaContext per connection. Lets Node Agent register memory
    // (and hand out valid rkeys) before any client has connected: initialize
    // the shared RdmaContext from server_bind()'s bound_verbs() (see above)
    // and call this before start_listen(). Must be called on the *listener*
    // instance, before any accept_into() call.
    void use_external_context(RdmaContext* external) { external_ctx_ = external; }

    void disconnect();
    bool is_connected() const { return connected_; }

    RdmaContext& context() { return external_ctx_ ? *external_ctx_ : ctx_; }
    RdmaQp& qp_mgr() { return qp_mgr_; }

    void* cm_id() const { return cm_id_; }
    int mock_fd() const { return mock_fd_; }

private:
    void* event_channel_ = nullptr;
    void* cm_id_ = nullptr;
    void* listen_cm_id_ = nullptr;
    int stop_fd_ = -1; // Real Mode only: eventfd, written by request_stop() to
                       // interrupt accept_into()'s poll() wait for CONNECT_REQUEST.

    RdmaContext ctx_;
    RdmaContext* external_ctx_ = nullptr;
    RdmaQp qp_mgr_;

    int mock_fd_ = -1;
    int mock_listen_fd_ = -1;

    bool connected_ = false;
};
