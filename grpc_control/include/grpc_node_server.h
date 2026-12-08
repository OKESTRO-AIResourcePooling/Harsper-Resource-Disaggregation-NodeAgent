#pragma once
#include <memory>
#include "tls_config.h"

class NodeAgent;

// Hosts NodeControlService on behalf of Node Agent. Forwards
// AllocateOnNode/FreeOnNode to the corresponding NodeAgent method.
// Pimpl'd for the same reason as GrpcHostServer (see grpc_host_server.h).
class GrpcNodeServer {
public:
    GrpcNodeServer(NodeAgent& agent, const TlsConfig& tls = {});
    ~GrpcNodeServer();

    bool start(int port);
    void stop();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
