#pragma once
#include <sstream>
#include <string>

enum class LogLevel { LDEBUG = 0, LINFO = 1, LWARN = 2, LERROR = 3 };

// Minimal thread-safe logger shared by all processes (host_agent, node_agent, clients).
class Logger {
public:
    static void set_level(LogLevel lvl);
    static void log(LogLevel lvl, const std::string& tag, const std::string& msg);
};

#define LOG_DEBUG(tag, expr) do { \
        std::ostringstream _log_oss; _log_oss << expr; \
        Logger::log(LogLevel::LDEBUG, tag, _log_oss.str()); \
    } while (0)

#define LOG_INFO(tag, expr) do { \
        std::ostringstream _log_oss; _log_oss << expr; \
        Logger::log(LogLevel::LINFO, tag, _log_oss.str()); \
    } while (0)

#define LOG_WARN(tag, expr) do { \
        std::ostringstream _log_oss; _log_oss << expr; \
        Logger::log(LogLevel::LWARN, tag, _log_oss.str()); \
    } while (0)

#define LOG_ERROR(tag, expr) do { \
        std::ostringstream _log_oss; _log_oss << expr; \
        Logger::log(LogLevel::LERROR, tag, _log_oss.str()); \
    } while (0)
