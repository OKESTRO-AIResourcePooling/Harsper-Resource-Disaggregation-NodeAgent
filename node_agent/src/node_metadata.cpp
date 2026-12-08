#include "node_metadata.h"
#include "log.h"
#include <arpa/inet.h>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/utsname.h>
#include <unistd.h>

namespace {

std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n\"");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n\"");
    return s.substr(a, b - a + 1);
}

std::string read_first_line(const std::string& path) {
    std::ifstream f(path);
    if (!f) return "";
    std::string line;
    std::getline(f, line);
    return trim(line);
}

std::string get_hostname() {
    char buf[256] = {0};
    if (::gethostname(buf, sizeof(buf) - 1) != 0) return "";
    return std::string(buf);
}

std::string get_kernel_release() {
    struct utsname u;
    if (::uname(&u) != 0) return "";
    return std::string(u.release);
}

std::string get_os_pretty_name() {
    std::ifstream f("/etc/os-release");
    if (!f) return "";
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("PRETTY_NAME=", 0) == 0) return trim(line.substr(12));
    }
    return "";
}

// Local IP the kernel would use to reach host_ip -- same UDP-connect trick as
// NodeAgent::detect_local_ip(). No packet is sent.
std::string local_ip_towards(const std::string& host_ip) {
    int fd = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) return "";
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(9);
    std::string result;
    if (::inet_pton(AF_INET, host_ip.c_str(), &addr.sin_addr) == 1 &&
        ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
        sockaddr_in local{};
        socklen_t len = sizeof(local);
        if (::getsockname(fd, reinterpret_cast<sockaddr*>(&local), &len) == 0) {
            char b[64] = {0};
            ::inet_ntop(AF_INET, &local.sin_addr, b, sizeof(b));
            result = b;
        }
    }
    ::close(fd);
    return result;
}

// MAC of the interface that owns `local_ip`, via getifaddrs to find the
// interface name, then /sys/class/net/<name>/address.
std::string primary_mac_for(const std::string& local_ip) {
    if (local_ip.empty()) return "";
    struct ifaddrs* ifas = nullptr;
    if (::getifaddrs(&ifas) != 0) return "";
    std::string ifname;
    for (struct ifaddrs* ifa = ifas; ifa; ifa = ifa->ifa_next) {
        if (!ifa->ifa_addr || ifa->ifa_addr->sa_family != AF_INET) continue;
        char b[64] = {0};
        auto* sin = reinterpret_cast<sockaddr_in*>(ifa->ifa_addr);
        ::inet_ntop(AF_INET, &sin->sin_addr, b, sizeof(b));
        if (local_ip == b) { ifname = ifa->ifa_name; break; }
    }
    ::freeifaddrs(ifas);
    if (ifname.empty()) return "";
    return read_first_line("/sys/class/net/" + ifname + "/address");
}

std::string first_rdma_device_guid() {
    DIR* d = ::opendir("/sys/class/infiniband");
    if (!d) return "";
    std::string guid;
    struct dirent* e;
    while ((e = ::readdir(d)) != nullptr) {
        if (std::strcmp(e->d_name, ".") == 0 || std::strcmp(e->d_name, "..") == 0) continue;
        guid = read_first_line(std::string("/sys/class/infiniband/") + e->d_name + "/node_guid");
        break;
    }
    ::closedir(d);
    return guid;
}

} // namespace

rdma_resource::NodeMetadata collect_node_metadata(const std::string& host_ip,
                                                  const std::string& rack,
                                                  const std::string& zone,
                                                  const std::vector<std::string>& extra_capabilities) {
    rdma_resource::NodeMetadata m;
    m.set_hostname(get_hostname());
    m.set_machine_id(read_first_line("/etc/machine-id"));
    m.set_primary_mac(primary_mac_for(local_ip_towards(host_ip)));
    m.set_rdma_device_guid(first_rdma_device_guid());
    m.set_os_release(get_os_pretty_name());
    m.set_kernel_version(get_kernel_release());
    m.set_rack(rack);
    m.set_zone(zone);

#ifdef ENABLE_MOCK_RDMA
    m.add_capabilities("mock-rdma");
#else
    m.add_capabilities("real-rdma");
#endif
    for (const auto& c : extra_capabilities) {
        if (!c.empty()) m.add_capabilities(c);
    }

    LOG_INFO("NodeMetadata", "collected hostname=" << m.hostname()
             << " machine_id=" << m.machine_id() << " mac=" << m.primary_mac()
             << " rdma_guid=" << m.rdma_device_guid() << " os=\"" << m.os_release() << "\""
             << " kernel=" << m.kernel_version() << " rack=" << m.rack() << " zone=" << m.zone()
             << " caps=" << m.capabilities_size());
    return m;
}
