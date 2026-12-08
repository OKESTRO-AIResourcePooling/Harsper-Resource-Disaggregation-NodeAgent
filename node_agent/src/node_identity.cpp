#include "node_identity.h"
#include "sha1.h"
#include "log.h"
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace {

std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

bool looks_like_uuid(const std::string& s) {
    if (s.size() != 36) return false;
    for (size_t i = 0; i < s.size(); ++i) {
        if (i == 8 || i == 13 || i == 18 || i == 23) {
            if (s[i] != '-') return false;
        } else if (!std::isxdigit(static_cast<unsigned char>(s[i]))) {
            return false;
        }
    }
    return true;
}

std::string format_uuid(const uint8_t bytes[16]) {
    char buf[37];
    std::snprintf(buf, sizeof(buf),
        "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]);
    return std::string(buf);
}

// Fixed, arbitrary namespace UUID for this project's node identities (chosen
// once; must never change, or every existing node's derived UUID would shift).
// The bytes spell "omnode-RDMA-N1" in ASCII purely so it is recognizable in a
// hex dump -- any fixed 16 bytes would serve identically as a UUIDv5 namespace.
const uint8_t kNamespaceRdmaNode[16] = {
    0x6f, 0x6d, 0x6e, 0x6f, 0x64, 0x65, 0x2d, 0x52, 0x44, 0x4d, 0x41, 0x2d, 0x4e, 0x31, 0x00, 0x00
};

// RFC 4122 UUIDv5: SHA-1(namespace_bytes || name), then fix up version/variant bits.
std::string uuidv5(const uint8_t namespace_bytes[16], const std::string& name) {
    std::string data(reinterpret_cast<const char*>(namespace_bytes), 16);
    data += name;
    auto digest = sha1(data);
    uint8_t bytes[16];
    std::memcpy(bytes, digest.data(), 16);
    bytes[6] = static_cast<uint8_t>((bytes[6] & 0x0F) | 0x50); // version 5
    bytes[8] = static_cast<uint8_t>((bytes[8] & 0x3F) | 0x80); // RFC 4122 variant
    return format_uuid(bytes);
}

std::string dir_of(const std::string& file_path) {
    size_t p = file_path.find_last_of('/');
    return p == std::string::npos ? "." : file_path.substr(0, p);
}

std::string state_file_path(const std::string& state_dir_override) {
    if (!state_dir_override.empty()) return state_dir_override + "/node_uuid";
    const char* home = std::getenv("HOME");
    std::string dir = (home && *home) ? std::string(home) + "/.rdma_node_agent" : "/tmp/.rdma_node_agent";
    return dir + "/node_uuid";
}

std::string read_machine_id() {
    std::ifstream f("/etc/machine-id");
    if (!f) return "";
    std::string line;
    std::getline(f, line);
    return trim(line);
}

std::string random_fallback_base() {
    std::random_device rd;
    std::ostringstream oss;
    for (int i = 0; i < 4; ++i) oss << std::hex << rd();
    char host[256] = {0};
    ::gethostname(host, sizeof(host) - 1);
    return std::string(host) + "-" + oss.str();
}

// Owner-only permissions: this file is this node's identity credential in all
// but name -- another local user on the same host must not be able to read or
// overwrite it to fingerprint or impersonate this node (design doc §8).
bool write_state_file(const std::string& path, const std::string& uuid) {
    std::string dir = dir_of(path);
    if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) {
        LOG_WARN("NodeIdentity", "failed to create state dir " << dir << ": " << std::strerror(errno));
        return false;
    }
    std::ofstream f(path, std::ios::trunc);
    if (!f) return false;
    f << uuid << "\n";
    f.close();
    ::chmod(path.c_str(), S_IRUSR | S_IWUSR);
    return true;
}

} // namespace

std::string resolve_node_uuid(const std::string& cli_override, const std::string& state_dir_override) {
    if (!cli_override.empty()) {
        if (!looks_like_uuid(cli_override)) {
            LOG_WARN("NodeIdentity", "--node-uuid value is not a well-formed UUID, using as-is: " << cli_override);
        }
        LOG_INFO("NodeIdentity", "using --node-uuid override: " << cli_override);
        return cli_override;
    }

    const std::string path = state_file_path(state_dir_override);
    {
        std::ifstream f(path);
        if (f) {
            std::string line;
            std::getline(f, line);
            std::string existing = trim(line);
            if (looks_like_uuid(existing)) {
                LOG_INFO("NodeIdentity", "loaded persisted node_uuid from " << path);
                return existing;
            }
            LOG_WARN("NodeIdentity", "state file " << path << " has invalid content, regenerating");
        }
    }

    std::string base = read_machine_id();
    const bool from_machine_id = !base.empty();
    if (!from_machine_id) {
        LOG_WARN("NodeIdentity", "/etc/machine-id unavailable, falling back to hostname+random "
                 "(identity will NOT be reproducible if the state file is lost)");
        base = random_fallback_base();
    }

    std::string uuid = uuidv5(kNamespaceRdmaNode, base);
    if (!write_state_file(path, uuid)) {
        LOG_WARN("NodeIdentity", "failed to persist node_uuid to " << path
                 << " -- identity will be regenerated every restart until this is fixed");
    } else {
        LOG_INFO("NodeIdentity", "generated node_uuid=" << uuid << " (source="
                 << (from_machine_id ? "/etc/machine-id" : "hostname+random")
                 << ", persisted to " << path << ")");
    }
    return uuid;
}
