#pragma once
#include <string>

// mTLS material paths (WBS 5.2, docs/architecture/grpc-security-and-resilience.md).
// Intentionally free of any grpc include so it can be threaded through
// host_agent.h / node_agent.h / the CLIs. All three empty => insecure
// (unchanged legacy behavior). 1 or 2 set => misconfiguration, caller must
// refuse to start rather than silently downgrade.
struct TlsConfig {
    std::string ca_path;
    std::string cert_path;
    std::string key_path;

    bool enabled() const {
        return !ca_path.empty() && !cert_path.empty() && !key_path.empty();
    }
    bool partial() const {
        const int n = (!ca_path.empty() ? 1 : 0) + (!cert_path.empty() ? 1 : 0) + (!key_path.empty() ? 1 : 0);
        return n > 0 && n < 3;
    }
};
