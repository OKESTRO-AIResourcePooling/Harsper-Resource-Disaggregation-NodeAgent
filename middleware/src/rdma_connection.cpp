#include "rdma_connection.h"
#include "log.h"
#include <cstring>
#include <cerrno>

#ifdef ENABLE_MOCK_RDMA
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <unistd.h>
#else
#include <rdma/rdma_cma.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <unistd.h>
#endif

namespace {
constexpr int RESOLVE_TIMEOUT_MS = 3000;
}

RdmaConnection::RdmaConnection() = default;

RdmaConnection::~RdmaConnection() {
    disconnect();
}

// ---------------------------------------------------------------------------
// Mock Mode: RDMA connection emulated with a plain TCP socket.
// ---------------------------------------------------------------------------
#ifdef ENABLE_MOCK_RDMA

bool RdmaConnection::client_connect(const std::string& ip, int port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        LOG_ERROR("RdmaConnection", "mock socket() failed: " << strerror(errno));
        return false;
    }
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, ip.c_str(), &addr.sin_addr) != 1) {
        LOG_ERROR("RdmaConnection", "invalid ip: " << ip);
        ::close(fd);
        return false;
    }
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        LOG_ERROR("RdmaConnection", "mock connect() to " << ip << ":" << port << " failed: " << strerror(errno));
        ::close(fd);
        return false;
    }
    mock_fd_ = fd;
    ctx_.init(nullptr);
    qp_mgr_.create(nullptr, nullptr, nullptr);
    connected_ = true;
    LOG_INFO("RdmaConnection", "[MOCK] connected to " << ip << ":" << port);
    return true;
}

bool RdmaConnection::server_bind(const std::string& ip, int port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        LOG_ERROR("RdmaConnection", "mock socket() failed: " << strerror(errno));
        return false;
    }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (ip.empty() || ip == "0.0.0.0")
        addr.sin_addr.s_addr = INADDR_ANY;
    else
        ::inet_pton(AF_INET, ip.c_str(), &addr.sin_addr);

    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        LOG_ERROR("RdmaConnection", "mock bind() failed on port " << port << ": " << strerror(errno));
        ::close(fd);
        return false;
    }
    mock_listen_fd_ = fd;
    return true;
}

void* RdmaConnection::bound_verbs() const {
    return nullptr; // Mock Mode has no real ibv_context.
}

bool RdmaConnection::start_listen(int backlog) {
    if (::listen(mock_listen_fd_, backlog) != 0) {
        LOG_ERROR("RdmaConnection", "mock listen() failed: " << strerror(errno));
        ::close(mock_listen_fd_);
        mock_listen_fd_ = -1;
        return false;
    }
    LOG_INFO("RdmaConnection", "[MOCK] RDMA data-plane listening on fd " << mock_listen_fd_);
    return true;
}

bool RdmaConnection::server_listen(const std::string& ip, int port) {
    if (!server_bind(ip, port)) return false;
    if (!start_listen()) return false;
    LOG_INFO("RdmaConnection", "[MOCK] RDMA data-plane listening on " << (ip.empty() ? "0.0.0.0" : ip) << ":" << port);
    return true;
}

bool RdmaConnection::accept_into(RdmaConnection& out_peer) {
    if (mock_listen_fd_ < 0) return false;
    sockaddr_in peer{};
    socklen_t len = sizeof(peer);
    int fd = ::accept(mock_listen_fd_, reinterpret_cast<sockaddr*>(&peer), &len);
    if (fd < 0) {
        LOG_ERROR("RdmaConnection", "mock accept() failed: " << strerror(errno));
        return false;
    }
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    out_peer.mock_fd_ = fd;
    out_peer.ctx_.init(nullptr);
    out_peer.qp_mgr_.create(nullptr, nullptr, nullptr);
    out_peer.connected_ = true;
    char ipstr[64] = {0};
    inet_ntop(AF_INET, &peer.sin_addr, ipstr, sizeof(ipstr));
    LOG_INFO("RdmaConnection", "[MOCK] accepted peer " << ipstr << ":" << ntohs(peer.sin_port));
    return true;
}

bool RdmaConnection::peer_disconnected() {
    return false; // Mock Mode detects disconnect via socket EOF, not here.
}

void RdmaConnection::disconnect_peer() {
    // ERR-020: this used to skip qp_mgr_.destroy() entirely -- harmless before
    // WBS 8.2 added RdmaCounters (qp_ is just a non-null sentinel in Mock
    // Mode, no real resource to leak), but once active_qp started being
    // measured, every Mock-mode peer disconnect leaked +1 forever (found by
    // WBS 10.4 fault injection: a dropped malformed-frame connection's QP
    // never came back out of resource_client --status). qp_mgr_.destroy()
    // takes a cm_id in Real Mode only; Mock Mode ignores its argument.
    qp_mgr_.destroy(nullptr);
    if (mock_fd_ >= 0) { ::close(mock_fd_); mock_fd_ = -1; }
    connected_ = false;
}

void RdmaConnection::request_stop() {
    // A thread may currently be blocked inside the kernel's accept() on
    // mock_listen_fd_ (RdmaEndpoint::server_dispatch_loop). Simply
    // close()-ing the fd from this (different) thread does not reliably
    // unblock that accept() call on Linux -- the thread can stay parked in
    // accept() (observed via /proc/<tid>/wchan == inet_csk_accept) forever,
    // which then deadlocks whoever is join()-ing it. The standard, reliable
    // fix is to force accept() to return by connecting a throwaway loopback
    // client to the socket's own port; the dispatch loop then sees
    // server_running_ already false and exits on its own. Callers must call
    // this and join() the accept thread *before* disconnect() destroys
    // mock_listen_fd_ (see rdma_connection.h doc comment).
    if (mock_listen_fd_ < 0) return;
    sockaddr_in self_addr{};
    socklen_t self_len = sizeof(self_addr);
    if (::getsockname(mock_listen_fd_, reinterpret_cast<sockaddr*>(&self_addr), &self_len) == 0) {
        int wake_fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (wake_fd >= 0) {
            sockaddr_in target = self_addr;
            target.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            ::connect(wake_fd, reinterpret_cast<sockaddr*>(&target), sizeof(target));
            ::close(wake_fd);
        }
    }
}

void RdmaConnection::disconnect() {
    disconnect_peer();
    if (mock_listen_fd_ >= 0) {
        ::close(mock_listen_fd_);
        mock_listen_fd_ = -1;
    }
    ctx_.destroy();
}

// ---------------------------------------------------------------------------
// Real Mode: librdmacm / libibverbs based RDMA connection.
// ---------------------------------------------------------------------------
#else

bool RdmaConnection::client_connect(const std::string& ip, int port) {
    event_channel_ = rdma_create_event_channel();
    if (!event_channel_) {
        LOG_ERROR("RdmaConnection", "rdma_create_event_channel failed");
        return false;
    }

    rdma_cm_id* id = nullptr;
    if (rdma_create_id(static_cast<rdma_event_channel*>(event_channel_), &id, nullptr, RDMA_PS_TCP) != 0) {
        LOG_ERROR("RdmaConnection", "rdma_create_id failed: " << strerror(errno));
        return false;
    }
    cm_id_ = id;

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    inet_pton(AF_INET, ip.c_str(), &addr.sin_addr);

    if (rdma_resolve_addr(id, nullptr, reinterpret_cast<sockaddr*>(&addr), RESOLVE_TIMEOUT_MS) != 0) {
        LOG_ERROR("RdmaConnection", "rdma_resolve_addr failed: " << strerror(errno));
        return false;
    }

    rdma_cm_event* event = nullptr;
    if (rdma_get_cm_event(static_cast<rdma_event_channel*>(event_channel_), &event) != 0 ||
        event->event != RDMA_CM_EVENT_ADDR_RESOLVED) {
        LOG_ERROR("RdmaConnection", "did not receive ADDR_RESOLVED");
        if (event) rdma_ack_cm_event(event);
        return false;
    }
    rdma_ack_cm_event(event);

    if (rdma_resolve_route(id, RESOLVE_TIMEOUT_MS) != 0) {
        LOG_ERROR("RdmaConnection", "rdma_resolve_route failed: " << strerror(errno));
        return false;
    }
    if (rdma_get_cm_event(static_cast<rdma_event_channel*>(event_channel_), &event) != 0 ||
        event->event != RDMA_CM_EVENT_ROUTE_RESOLVED) {
        LOG_ERROR("RdmaConnection", "did not receive ROUTE_RESOLVED");
        if (event) rdma_ack_cm_event(event);
        return false;
    }
    rdma_ack_cm_event(event);

    if (!ctx_.init(id->verbs)) return false;
    if (!qp_mgr_.create(id, ctx_.pd(), ctx_.cq())) return false;

    rdma_conn_param param;
    std::memset(&param, 0, sizeof(param));
    param.initiator_depth = 1;
    param.responder_resources = 1;
    param.retry_count = 7;
    param.rnr_retry_count = 7;

    if (rdma_connect(id, &param) != 0) {
        LOG_ERROR("RdmaConnection", "rdma_connect failed: " << strerror(errno));
        return false;
    }
    if (rdma_get_cm_event(static_cast<rdma_event_channel*>(event_channel_), &event) != 0 ||
        event->event != RDMA_CM_EVENT_ESTABLISHED) {
        LOG_ERROR("RdmaConnection", "connection not ESTABLISHED, got event=" << (event ? (int)event->event : -1));
        if (event) rdma_ack_cm_event(event);
        return false;
    }
    rdma_ack_cm_event(event);

    connected_ = true;
    LOG_INFO("RdmaConnection", "RDMA connection ESTABLISHED to " << ip << ":" << port
             << " qp_num=" << qp_mgr_.qp_num());
    return true;
}

bool RdmaConnection::server_bind(const std::string& ip, int port) {
    event_channel_ = rdma_create_event_channel();
    if (!event_channel_) {
        LOG_ERROR("RdmaConnection", "rdma_create_event_channel failed");
        return false;
    }
    rdma_cm_id* id = nullptr;
    if (rdma_create_id(static_cast<rdma_event_channel*>(event_channel_), &id, nullptr, RDMA_PS_TCP) != 0) {
        LOG_ERROR("RdmaConnection", "rdma_create_id failed: " << strerror(errno));
        return false;
    }
    listen_cm_id_ = id;

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (ip.empty() || ip == "0.0.0.0")
        addr.sin_addr.s_addr = INADDR_ANY;
    else
        inet_pton(AF_INET, ip.c_str(), &addr.sin_addr);

    if (rdma_bind_addr(id, reinterpret_cast<sockaddr*>(&addr)) != 0) {
        LOG_ERROR("RdmaConnection", "rdma_bind_addr failed: " << strerror(errno));
        return false;
    }
    stop_fd_ = eventfd(0, EFD_NONBLOCK);
    if (stop_fd_ < 0) {
        LOG_ERROR("RdmaConnection", "eventfd failed: " << strerror(errno));
        return false;
    }
    return true;
}

void* RdmaConnection::bound_verbs() const {
    auto* id = static_cast<rdma_cm_id*>(listen_cm_id_);
    return id ? id->verbs : nullptr;
}

bool RdmaConnection::start_listen(int backlog) {
    auto* id = static_cast<rdma_cm_id*>(listen_cm_id_);
    if (rdma_listen(id, backlog) != 0) {
        LOG_ERROR("RdmaConnection", "rdma_listen failed: " << strerror(errno));
        return false;
    }
    LOG_INFO("RdmaConnection", "RDMA data-plane listening, qp backlog=" << backlog);
    return true;
}

bool RdmaConnection::server_listen(const std::string& ip, int port) {
    if (!server_bind(ip, port)) return false;
    if (!start_listen()) return false;
    LOG_INFO("RdmaConnection", "RDMA data-plane listening on " << (ip.empty() ? "0.0.0.0" : ip) << ":" << port);
    return true;
}

bool RdmaConnection::accept_into(RdmaConnection& out_peer) {
    // Wait on the cm event channel AND stop_fd_ together so request_stop()
    // can wake this call even when no client ever connects (otherwise this
    // blocks in the kernel's ucma_get_event forever -- confirmed via
    // /proc/<tid>/wchan when node_agent tried to shut down with no peer
    // ever having connected, ERR-017).
    auto* channel = static_cast<rdma_event_channel*>(event_channel_);
    pollfd pfds[2] = {{channel->fd, POLLIN, 0}, {stop_fd_, POLLIN, 0}};
    if (::poll(pfds, 2, -1) <= 0) {
        LOG_ERROR("RdmaConnection", "poll failed while waiting for CONNECT_REQUEST: " << strerror(errno));
        return false;
    }
    if (pfds[1].revents & POLLIN) {
        return false; // request_stop() -- shutting down, no event to consume
    }

    rdma_cm_event* event = nullptr;
    if (rdma_get_cm_event(channel, &event) != 0) {
        LOG_ERROR("RdmaConnection", "rdma_get_cm_event failed while waiting for CONNECT_REQUEST");
        return false;
    }
    if (event->event != RDMA_CM_EVENT_CONNECT_REQUEST) {
        LOG_ERROR("RdmaConnection", "unexpected cm event while accepting: " << event->event);
        rdma_ack_cm_event(event);
        return false;
    }

    rdma_cm_id* peer_id = event->id;
    rdma_ack_cm_event(event);

    // WBS 6.2: move this peer's future events (notably DISCONNECTED) onto a
    // brand new channel of its own. Without this, N concurrently-serviced
    // peers' peer_disconnected() calls would all read from the *same*
    // listening channel and could steal each other's events -- whichever
    // thread's poll() wins the race consumes it regardless of which peer it
    // was actually for, silently losing that peer's disconnect detection.
    // This is the standard librdmacm multi-threaded-server idiom (see
    // rdma_migrate_id(3)).
    rdma_event_channel* peer_channel = rdma_create_event_channel();
    if (!peer_channel) {
        LOG_ERROR("RdmaConnection", "rdma_create_event_channel (peer) failed");
        rdma_reject(peer_id, nullptr, 0);
        rdma_destroy_id(peer_id);
        return false;
    }
    if (rdma_migrate_id(peer_id, peer_channel) != 0) {
        LOG_ERROR("RdmaConnection", "rdma_migrate_id failed: " << strerror(errno));
        rdma_destroy_event_channel(peer_channel);
        rdma_reject(peer_id, nullptr, 0);
        rdma_destroy_id(peer_id);
        return false;
    }
    out_peer.event_channel_ = peer_channel;
    out_peer.cm_id_ = peer_id;

    if (external_ctx_) {
        if (!external_ctx_->is_valid()) {
            LOG_ERROR("RdmaConnection", "external context not initialized");
            return false;
        }
        if (!out_peer.ctx_.init_with_shared_pd(*external_ctx_)) return false;
    } else if (!out_peer.ctx_.init(peer_id->verbs)) {
        return false;
    }
    if (!out_peer.qp_mgr_.create(peer_id, out_peer.ctx_.pd(), out_peer.ctx_.cq())) return false;

    rdma_conn_param param;
    std::memset(&param, 0, sizeof(param));
    param.initiator_depth = 1;
    param.responder_resources = 1;

    if (rdma_accept(peer_id, &param) != 0) {
        LOG_ERROR("RdmaConnection", "rdma_accept failed: " << strerror(errno));
        return false;
    }

    if (rdma_get_cm_event(peer_channel, &event) != 0 ||
        event->event != RDMA_CM_EVENT_ESTABLISHED) {
        LOG_ERROR("RdmaConnection", "peer connection not ESTABLISHED, got event=" << (event ? (int)event->event : -1));
        if (event) rdma_ack_cm_event(event);
        return false;
    }
    rdma_ack_cm_event(event);

    out_peer.connected_ = true;
    LOG_INFO("RdmaConnection", "accepted RDMA peer, qp_num=" << out_peer.qp_mgr_.qp_num());
    return true;
}

bool RdmaConnection::peer_disconnected() {
    if (!event_channel_ || !cm_id_) return false;
    auto* channel = static_cast<rdma_event_channel*>(event_channel_);
    pollfd pfd{channel->fd, POLLIN, 0};
    if (::poll(&pfd, 1, 0) <= 0) return false; // nothing pending right now

    rdma_cm_event* event = nullptr;
    if (rdma_get_cm_event(channel, &event) != 0) return false;
    bool disconnected = (event->event == RDMA_CM_EVENT_DISCONNECTED && event->id == cm_id_);
    if (!disconnected) {
        LOG_WARN("RdmaConnection", "unexpected cm event while serving peer: " << event->event);
    }
    rdma_ack_cm_event(event);
    return disconnected;
}

void RdmaConnection::disconnect_peer() {
    if (cm_id_) {
        rdma_disconnect(static_cast<rdma_cm_id*>(cm_id_));
        qp_mgr_.destroy(cm_id_);
        rdma_destroy_id(static_cast<rdma_cm_id*>(cm_id_));
        cm_id_ = nullptr;
    }
    if (!external_ctx_) ctx_.destroy();
    connected_ = false;
}

void RdmaConnection::request_stop() {
    // Must be called (and the accept thread joined) before disconnect()
    // destroys event_channel_/listen_cm_id_ -- see rdma_connection.h doc
    // comment. EFD_NONBLOCK means this write never blocks even if nobody
    // ever reads it (e.g. no accept_into() call was ever in flight).
    if (stop_fd_ < 0) return;
    uint64_t one = 1;
    if (::write(stop_fd_, &one, sizeof(one)) < 0) {
        LOG_WARN("RdmaConnection", "eventfd write failed: " << strerror(errno));
    }
}

void RdmaConnection::disconnect() {
    disconnect_peer();
    if (listen_cm_id_) {
        rdma_destroy_id(static_cast<rdma_cm_id*>(listen_cm_id_));
        listen_cm_id_ = nullptr;
    }
    if (event_channel_) {
        rdma_destroy_event_channel(static_cast<rdma_event_channel*>(event_channel_));
        event_channel_ = nullptr;
    }
    if (stop_fd_ >= 0) {
        ::close(stop_fd_);
        stop_fd_ = -1;
    }
}

#endif // ENABLE_MOCK_RDMA
