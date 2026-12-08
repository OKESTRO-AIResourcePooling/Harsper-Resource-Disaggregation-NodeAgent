#include "tls_util.h"
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace {

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("tls_util: cannot read PEM file: " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

} // namespace

namespace tls_util {

std::shared_ptr<grpc::ServerCredentials> server_creds(const TlsConfig& cfg) {
    if (!cfg.enabled()) return grpc::InsecureServerCredentials();

    grpc::SslServerCredentialsOptions opts(
        GRPC_SSL_REQUEST_AND_REQUIRE_CLIENT_CERTIFICATE_AND_VERIFY); // mTLS
    opts.pem_root_certs = read_file(cfg.ca_path);
    grpc::SslServerCredentialsOptions::PemKeyCertPair pair;
    pair.private_key = read_file(cfg.key_path);
    pair.cert_chain  = read_file(cfg.cert_path);
    opts.pem_key_cert_pairs.push_back(std::move(pair));
    return grpc::SslServerCredentials(opts);
}

std::shared_ptr<grpc::ChannelCredentials> channel_creds(const TlsConfig& cfg) {
    if (!cfg.enabled()) return grpc::InsecureChannelCredentials();

    grpc::SslCredentialsOptions o;
    o.pem_root_certs  = read_file(cfg.ca_path);
    o.pem_private_key = read_file(cfg.key_path);
    o.pem_cert_chain  = read_file(cfg.cert_path);
    return grpc::SslCredentials(o);
}

} // namespace tls_util
