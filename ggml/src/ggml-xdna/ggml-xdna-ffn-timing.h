#pragma once
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <atomic>
#include <cstdlib>
#include <exception>
#include <string>
#include <utility>
#include <type_traits>

namespace ggml_xdna_ffn {
inline bool timing_probe_enabled() noexcept {
    const char * value = std::getenv("GGML_XDNA_FFN_TIMING");
    return value != nullptr && value[0] == '1' && value[1] == '\0';
}
inline uint64_t timing_probe_next_dispatch() noexcept {
    static std::atomic<uint64_t> sequence{0};
    return sequence.fetch_add(1, std::memory_order_relaxed) + 1;
}
inline std::string timing_probe_line(uint64_t dispatch, const char * phase, uint64_t ns,
                                     uint64_t bytes, const char * status) {
    char line[256];
    std::snprintf(line, sizeof(line), "XDNA_TIMING dispatch=%llu phase=%s duration_ns=%llu bytes=%llu status=%s",
        static_cast<unsigned long long>(dispatch), phase,
        static_cast<unsigned long long>(ns), static_cast<unsigned long long>(bytes), status);
    return line;
}
inline void timing_probe_emit(uint64_t dispatch, const char * phase, uint64_t ns, uint64_t bytes, const char * status) noexcept {
    char line[256];
    std::snprintf(line, sizeof(line), "XDNA_TIMING dispatch=%llu phase=%s duration_ns=%llu bytes=%llu status=%s",
        static_cast<unsigned long long>(dispatch), phase, static_cast<unsigned long long>(ns),
        static_cast<unsigned long long>(bytes), status);
    std::fprintf(stderr, "%s\n", line);
}
template<class F> inline auto timing_probe_phase(uint64_t dispatch, const char * phase,
                                                 uint64_t bytes, F && operation) -> std::invoke_result_t<F> {
    using result_type = std::invoke_result_t<F>;
    if (!timing_probe_enabled()) {
        if constexpr (std::is_void_v<result_type>) { std::forward<F>(operation)(); return; }
        else return std::forward<F>(operation)();
    }
    const auto start = std::chrono::steady_clock::now();
    try {
        if constexpr (std::is_void_v<result_type>) {
            std::forward<F>(operation)();
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
            timing_probe_emit(dispatch, phase, static_cast<uint64_t>(ns), bytes, "ok");
            return;
        } else {
            auto result = std::forward<F>(operation)();
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
            timing_probe_emit(dispatch, phase, static_cast<uint64_t>(ns), bytes, "ok");
            return result;
        }
    } catch (...) {
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
        timing_probe_emit(dispatch, phase, static_cast<uint64_t>(ns), bytes, "error");
        throw;
    }
}
} // namespace ggml_xdna_ffn
