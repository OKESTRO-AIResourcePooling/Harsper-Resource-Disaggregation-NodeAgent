#include "log.h"
#include <chrono>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <mutex>

namespace {
std::mutex g_log_mutex;
LogLevel g_level = LogLevel::LINFO;

const char* level_str(LogLevel lvl) {
    switch (lvl) {
        case LogLevel::LDEBUG: return "DEBUG";
        case LogLevel::LINFO:  return "INFO";
        case LogLevel::LWARN:  return "WARN";
        case LogLevel::LERROR: return "ERROR";
    }
    return "?";
}
} // namespace

void Logger::set_level(LogLevel lvl) {
    std::lock_guard<std::mutex> lk(g_log_mutex);
    g_level = lvl;
}

void Logger::log(LogLevel lvl, const std::string& tag, const std::string& msg) {
    std::lock_guard<std::mutex> lk(g_log_mutex);
    if (static_cast<int>(lvl) < static_cast<int>(g_level)) return;

    auto now = std::chrono::system_clock::now();
    auto t = std::chrono::system_clock::to_time_t(now);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                  now.time_since_epoch()) % 1000;

    std::tm tm_buf{};
#if defined(_WIN32)
    localtime_s(&tm_buf, &t);
#else
    localtime_r(&t, &tm_buf);
#endif

    std::ostream& out = (lvl == LogLevel::LERROR) ? std::cerr : std::cout;
    out << std::put_time(&tm_buf, "%H:%M:%S") << "." << std::setfill('0') << std::setw(3) << ms.count()
        << " [" << level_str(lvl) << "] "
        << "[" << tag << "] "
        << msg << std::endl;
}
