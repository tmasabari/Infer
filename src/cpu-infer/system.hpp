#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace cpuinfer {

using Clock = std::chrono::steady_clock;
inline double milliseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

struct Error : std::runtime_error {
    const char* code;
    Error(const char* code, const std::string& message) : runtime_error(message), code(code) {}
};

std::size_t checked_add(std::size_t a, std::size_t b);
std::size_t checked_mul(std::size_t a, std::size_t b);
std::string sha256(std::span<const std::byte> bytes);
std::string quote(std::string_view value);
std::string system_json();
std::uint64_t available_memory();

}
