#include "ggml-xdna-submission-budget.h"

#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

int submission_budget_peer(std::atomic<unsigned> & calls, bool fail);

namespace {
int failures = 0;
void check(bool ok, const char * what) {
    if (!ok) { std::fprintf(stderr, "SUBMISSION_BUDGET_FAIL %s\n", what); ++failures; }
}
int local_submit(std::atomic<unsigned> & calls) {
    return ggml_xdna_ffn::submit_with_budget([&]() { ++calls; return 7; });
}
#if defined(GGML_XDNA_TASK352_ONE_SHOT)
bool exhausted(const std::runtime_error & error) {
    return std::strcmp(error.what(), "TASK352_submission_budget_exhausted") == 0;
}
#endif
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    std::atomic<unsigned> calls{0};
    std::atomic<uint32_t> q4_attempts{0}, q4_budget{UINT32_MAX}, q6_attempts{0}, q6_budget{UINT32_MAX};
    check(ggml_xdna_ffn::configure_submission_budget(q4_attempts, q4_budget, 16) && q4_budget == 16, "q4-default-budget-16");
    for (unsigned i = 0; i < 16; ++i) check(ggml_xdna_ffn::claim_limited_submission(q4_attempts, q4_budget), "q4-budget-allows-sixteen");
    check(!ggml_xdna_ffn::claim_limited_submission(q4_attempts, q4_budget), "q4-seventeenth-rejected");
    check(!ggml_xdna_ffn::configure_submission_budget(q4_attempts, q4_budget, 1), "q4-profile-cannot-change-to-q6");
    check(ggml_xdna_ffn::configure_submission_budget(q6_attempts, q6_budget, 1) && q6_budget == 1, "q6-budget-one");
    check(ggml_xdna_ffn::claim_limited_submission(q6_attempts, q6_budget), "q6-first-claim-allowed");
    check(!ggml_xdna_ffn::claim_limited_submission(q6_attempts, q6_budget), "q6-second-claim-rejected");
    check(!ggml_xdna_ffn::configure_submission_budget(q6_attempts, q6_budget, 1), "late-budget-configuration-rejected");
    check(!ggml_xdna_ffn::configure_submission_budget(q6_attempts, q6_budget, 16), "session-profile-change-rejected");
    check(!ggml_xdna_ffn::configure_submission_budget(q4_attempts, q4_budget, 3), "invalid-budget-rejected");
#if !defined(GGML_XDNA_TASK352_ONE_SHOT)
    if (std::strcmp(argv[1], "ordinary") != 0) return 2;
    for (unsigned i = 0; i < 32; ++i) {
        check(local_submit(calls) == 7 && submission_budget_peer(calls, false) == 7,
              "ordinary-build-remains-unlimited");
    }
    check(calls == 64, "ordinary-build-call-count");
#else
    if (std::strcmp(argv[1], "sequential") == 0) {
        check(local_submit(calls) == 7, "first-submission-result");
        try {
            (void) submission_budget_peer(calls, false);
            check(false, "second-submission-must-throw");
        } catch (const std::runtime_error & error) {
            check(exhausted(error), "second-translation-unit-shares-budget");
        }
        check(calls == 1, "second-submission-rejected-before-callback");
    } else if (std::strcmp(argv[1], "throwing") == 0) {
        try {
            (void) submission_budget_peer(calls, true);
            check(false, "injected-failure-must-throw");
        } catch (const std::runtime_error & error) {
            check(std::strcmp(error.what(), "injected_submission_failure") == 0,
                  "original-failure-propagated");
        }
        try {
            (void) local_submit(calls);
            check(false, "failed-submission-must-not-refund-budget");
        } catch (const std::runtime_error & error) {
            check(exhausted(error), "failure-leaves-budget-exhausted");
        }
        check(calls == 1, "retry-rejected-before-callback");
    } else if (std::strcmp(argv[1], "concurrent") == 0) {
        std::atomic<bool> start{false};
        std::atomic<unsigned> successes{0}, rejections{0}, unexpected{0};
        std::vector<std::thread> threads;
        for (unsigned i = 0; i < 32; ++i) {
            threads.emplace_back([&, i]() {
                while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
                try {
                    const int result = i % 2 ? local_submit(calls) : submission_budget_peer(calls, false);
                    if (result == 7) ++successes; else ++unexpected;
                } catch (const std::runtime_error & error) {
                    if (exhausted(error)) ++rejections; else ++unexpected;
                }
            });
        }
        start.store(true, std::memory_order_release);
        for (auto & thread : threads) thread.join();
        check(calls == 1 && successes == 1 && rejections == 31 && unexpected == 0,
              "one-process-wide-winner-under-contention");
    } else {
        return 2;
    }
#endif
    if (failures) return 1;
    std::printf("GGML_XDNA_SUBMISSION_BUDGET_SELFTEST=PASS case=%s callbacks=%u hardware_calls=0\n",
                argv[1], calls.load());
    return 0;
}
