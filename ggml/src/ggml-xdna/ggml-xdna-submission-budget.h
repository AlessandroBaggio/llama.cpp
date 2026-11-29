#pragma once

#include <atomic>
#include <stdexcept>
#include <cstdint>
#include <utility>

namespace ggml_xdna_ffn {
inline bool claim_limited_submission(std::atomic<uint32_t> & attempts, uint32_t limit) noexcept {
    uint32_t current = attempts.load(std::memory_order_relaxed);
    while (current < limit) {
        if (attempts.compare_exchange_weak(current, current + 1, std::memory_order_acq_rel, std::memory_order_relaxed)) return true;
    }
    return false;
}
inline bool configure_submission_budget(std::atomic<uint32_t> & attempts, std::atomic<uint32_t> & budget, uint32_t requested) noexcept {
    if (requested != 1 && requested != 16) return false;
    if (attempts.load(std::memory_order_acquire) != 0) return false;
    uint32_t unset = UINT32_MAX;
    return budget.compare_exchange_strong(unset, requested, std::memory_order_acq_rel) || unset == requested;
}
inline bool claim_process_submission() noexcept {
#if defined(GGML_XDNA_TASK352_ONE_SHOT)
    // Never refund an attempt: a throwing submit may already have reached the device.
    static std::atomic<bool> consumed{false};
    bool expected = false;
    return consumed.compare_exchange_strong(expected, true, std::memory_order_relaxed);
#else
    return true;
#endif
}

template <typename Submit>
auto submit_with_budget(Submit && submit) -> decltype(std::forward<Submit>(submit)()) {
    if (!claim_process_submission()) {
        throw std::runtime_error("TASK352_submission_budget_exhausted");
    }
    return std::forward<Submit>(submit)();
}
} // namespace ggml_xdna_ffn
