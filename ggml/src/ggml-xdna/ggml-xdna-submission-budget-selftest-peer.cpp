#include "ggml-xdna-submission-budget.h"

int submission_budget_peer(std::atomic<unsigned> & calls, bool fail) {
    return ggml_xdna_ffn::submit_with_budget([&]() {
        ++calls;
        if (fail) throw std::runtime_error("injected_submission_failure");
        return 7;
    });
}
