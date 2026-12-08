#pragma once
#include <memory>
#include "tls_config.h"

class HostAgent;

// Hosts HostControlService on behalf of Host Agent. All six RPC handlers
// (RegisterNode/SendHeartbeat/AllocateResource/FreeResource/
// GetResourceStatus/QueryAllocation) simply forward to the corresponding
// HostAgent method and return its filled-in reply -- HostAgent owns all
// business logic, this class only owns the gRPC server lifecycle.
//
// Pimpl'd so that host_agent.h (which HostAgent's callers/tests may include)
// never needs to see <grpcpp/grpcpp.h> or the generated *.grpc.pb.h service
// base classes -- only this .cpp does.
class GrpcHostServer {
public:
    GrpcHostServer(HostAgent& agent, const TlsConfig& tls = {});
    ~GrpcHostServer();

    bool start(int port);
    void stop();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
