#pragma once
#include <string>
#include <vector>
#include <grpcpp/grpcpp.h>

// Reads the mTLS peer certificate's identity for RPC-level authorization
// (WBS 11.1/11.2, docs/architecture/grpc-authorization.md). Separate from
// tls_util.h (which only builds credentials) -- this is used from inside
// RPC handlers, after the TLS handshake already happened.
namespace peer_identity {

// The connecting peer's certificate Common Name (e.g. "rdma-host",
// "rdma-node", "rdma-client"), or "" if unavailable -- which is always the
// case on an insecure (non-mTLS) channel, since there is no peer
// certificate to read. Callers must treat "" as "cannot authorize" and
// decide their own insecure-mode policy (this project's convention: skip
// enforcement, since mTLS itself is already opt-in).
std::string peer_cn(grpc::ServerContext* ctx);

// Convenience check used by every RPC handler: true if mTLS is disabled
// (nothing to enforce) or the peer's CN equals `expected_cn`. On rejection,
// logs the actual peer CN, the expected one, and the RPC name as an audit
// trail (WBS 11.2 "audit 근거 존재").
bool authorize(grpc::ServerContext* ctx, bool tls_enabled, const std::string& expected_cn,
               const char* rpc_name, const char* component_log_tag);

// Same as authorize(), but accepts any of several roles for one RPC (e.g.
// GetResourceStatus/QueryAllocation allow both "rdma-client" and the
// read-only "rdma-monitor" role used by the Web Monitoring Plane backend,
// WBS MON-01/17 -- a monitor cert must never be added to the single-CN
// authorize() checks for AllocateResource/FreeResource, which is what keeps
// the Monitoring Plane read-only at the protocol level, not just in the UI).
bool authorize_any(grpc::ServerContext* ctx, bool tls_enabled,
                    const std::vector<std::string>& expected_cns,
                    const char* rpc_name, const char* component_log_tag);

} // namespace peer_identity
