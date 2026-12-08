#include "peer_identity.h"
#include "log.h"

namespace peer_identity {

std::string peer_cn(grpc::ServerContext* ctx) {
    if (!ctx) return "";
    auto auth_ctx = ctx->auth_context();
    if (!auth_ctx) return "";
    auto values = auth_ctx->FindPropertyValues("x509_common_name");
    if (values.empty()) return "";
    return std::string(values[0].data(), values[0].size());
}

bool authorize(grpc::ServerContext* ctx, bool tls_enabled, const std::string& expected_cn,
               const char* rpc_name, const char* component_log_tag) {
    if (!tls_enabled) return true; // nothing to check without mTLS (docs/architecture/
                                    // grpc-authorization.md §3.1 -- opt-in, same as mTLS itself)

    std::string cn = peer_cn(ctx);
    if (cn == expected_cn) return true;

    LOG_WARN(component_log_tag, "AUTHORIZATION DENIED rpc=" << rpc_name
             << " expected_cn=" << expected_cn << " actual_cn=" << (cn.empty() ? "(none)" : cn));
    return false;
}

bool authorize_any(grpc::ServerContext* ctx, bool tls_enabled,
                    const std::vector<std::string>& expected_cns,
                    const char* rpc_name, const char* component_log_tag) {
    if (!tls_enabled) return true;

    std::string cn = peer_cn(ctx);
    for (const auto& expected : expected_cns) {
        if (cn == expected) return true;
    }

    std::string expected_list;
    for (size_t i = 0; i < expected_cns.size(); ++i) {
        if (i) expected_list += "|";
        expected_list += expected_cns[i];
    }
    LOG_WARN(component_log_tag, "AUTHORIZATION DENIED rpc=" << rpc_name
             << " expected_cn=" << expected_list << " actual_cn=" << (cn.empty() ? "(none)" : cn));
    return false;
}

} // namespace peer_identity
