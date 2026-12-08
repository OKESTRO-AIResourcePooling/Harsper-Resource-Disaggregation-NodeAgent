#pragma once
#include <memory>
#include <grpcpp/grpcpp.h>
#include "tls_config.h"

// Builds grpc credentials from a TlsConfig. When cfg.enabled() is false these
// return the Insecure* credentials (legacy behavior); when true they return
// mutual-TLS credentials (server requires + verifies a client cert against the
// same CA, and vice versa). Throws std::runtime_error if a configured PEM file
// cannot be read -- a misconfigured secure deployment must fail loudly.
namespace tls_util {

std::shared_ptr<grpc::ServerCredentials>  server_creds(const TlsConfig& cfg);
std::shared_ptr<grpc::ChannelCredentials> channel_creds(const TlsConfig& cfg);

} // namespace tls_util
