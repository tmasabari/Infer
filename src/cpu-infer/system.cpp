#include "system.hpp"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <limits>
#include <openssl/evp.h>
#include <sched.h>
#include <sys/utsname.h>
#include <unistd.h>

namespace cpuinfer {
namespace {
std::string read_line(const std::string& path) {
    std::ifstream file(path);
    std::string line;
    std::getline(file, line);
    return line;
}

std::string field(const std::string& path, std::string_view name, char delimiter) {
    std::ifstream file(path);
    for (std::string line; std::getline(file, line);) {
        const auto split = line.find(delimiter);
        if (split == line.npos || split == 0) {
            continue;
        }
        const auto last = line.find_last_not_of(" \t", split - 1);
        if (last == line.npos || line.compare(0, last + 1, name) != 0) {
            continue;
        }
        const auto first = line.find_first_not_of(" \t\"", split + 1);
        if (first != line.npos) {
            return line.substr(first, line.find_last_not_of(" \t\"\r") - first + 1);
        }
    }
    return {};
}

std::uint64_t capacity(const std::string& value, std::uint64_t default_value) {
    std::uint64_t bytes;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), bytes);
    return result.ec == std::errc{} ? bytes : default_value;
}
}

std::size_t checked_add(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw Error("size_overflow", "byte size overflows the address space");
    }
    return a + b;
}

std::size_t checked_mul(std::size_t a, std::size_t b) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw Error("size_overflow", "byte size overflows the address space");
    }
    return a * b;
}

std::string sha256(std::span<const std::byte> bytes) {
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned count;
    if (EVP_Digest(bytes.data(), bytes.size(), digest, &count, EVP_sha256(), nullptr) != 1 || count != 32) {
        throw Error("hash_error", "could not calculate SHA-256");
    }
    constexpr std::string_view digits = "0123456789abcdef";
    std::string result(2 * count, '0');
    for (std::size_t i = 0; i < count; ++i) {
        result[2 * i] = digits[digest[i] >> 4];
        result[2 * i + 1] = digits[digest[i] & 15];
    }
    return result;
}

std::string quote(std::string_view value) {
    constexpr std::string_view hex = "0123456789abcdef";
    std::string result = "\"";
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') {
            result.push_back('\\');
            result.push_back(c);
        } else if (c < 32) {
            result += "\\u00";
            result += hex[c >> 4];
            result += hex[c & 15];
        } else {
            result.push_back(c);
        }
    }
    result.push_back('"');
    return result;
}

std::uint64_t available_memory() {
    const auto unknown = std::numeric_limits<std::uint64_t>::max();
    const auto kib = capacity(field("/proc/meminfo", "MemAvailable", ':'), 0);
    auto bytes = kib == 0 ? unknown : kib * 1024;

    std::ifstream membership("/proc/self/cgroup");
    std::string relative;
    while (std::getline(membership, relative) && !relative.starts_with("0::/")) {}
    const std::string root = "/sys/fs/cgroup";
    std::string path = root;
    if (relative.starts_with("0::/") && relative.size() > 4 && relative.find("..") == relative.npos) {
        path += relative.substr(3);
    }
    while (true) {
        const auto limit = capacity(read_line(path + "/memory.max"), unknown);
        if (limit != unknown) {
            const auto current = capacity(read_line(path + "/memory.current"), 0);
            bytes = std::min(bytes, limit > current ? limit - current : 0);
        }
        if (path == root) {
            return bytes;
        }
        path.resize(path.find_last_of('/'));
    }
}

std::string system_json() {
    constexpr auto cpuinfo = "/proc/cpuinfo";
    struct utsname info {};
    uname(&info);
    cpu_set_t set;
    CPU_ZERO(&set);
    std::string affinity = "[";
    int first_cpu = -1;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        for (int i = 0; i < CPU_SETSIZE; ++i) {
            if (CPU_ISSET(i, &set)) {
                if (first_cpu >= 0) {
                    affinity += ',';
                } else {
                    first_cpu = i;
                }
                affinity += std::to_string(i);
            }
        }
    }
    affinity += ']';
    const std::string freq = "/sys/devices/system/cpu/cpu" + std::to_string(first_cpu) + "/cpufreq/";
    const auto optional = [](const std::string& value) { return value.empty() ? "null" : quote(value); };
    return "{\"cpu\":" + optional(field(cpuinfo, "model name", ':')) +
           ",\"stepping\":" + optional(field(cpuinfo, "stepping", ':')) +
           ",\"microcode\":" + optional(field(cpuinfo, "microcode", ':')) +
           ",\"bios\":" + optional(read_line("/sys/class/dmi/id/bios_version")) +
           ",\"os\":" + optional(field("/etc/os-release", "PRETTY_NAME", '=')) +
           ",\"kernel\":" + optional(info.release) +
           ",\"process_affinity\":" + affinity +
           ",\"governor_first_cpu\":" + optional(read_line(freq + "scaling_governor")) +
           ",\"total_memory_kib\":" + optional(field("/proc/meminfo", "MemTotal", ':')) + "}";
}
}
