#pragma once
#include "ggml-xdna-profile.h"
#include <cstdio>
#include <string>
// TASK453 shared production parser; keep this implementation used by backend and offline self-test.
// parser follows below
static bool ggml_backend_xdna_parse_init_params(
        const char * params,
        ggml_backend_xdna_kernel_profile * profile,
        std::string * xclbin_path) {
    if (profile == nullptr || xclbin_path == nullptr) {
        return false;
    }

    *profile =
        ggml_backend_xdna_kernel_profile::none;

    xclbin_path->clear();

    if (params == nullptr) {
        // llama.cpp opens every device with params=nullptr (llama-context.cpp,
        // llama-model-loader.cpp), so without this the backend can only ever
        // register profile=none and refuse every op. The env var lets the
        // profile be armed from outside the host without patching callers.
        params = std::getenv("GGML_XDNA_INIT_PARAMS");
    }

    if (params == nullptr || params[0] == '\0') {
        return true;
    }

    const std::string value(params);

    static constexpr char i16_prefix[] =
        "profile=i16_256;";

    static constexpr char q4_prefix[] =
        "profile=q4k_q8k_k2560;";

    if (value.rfind(i16_prefix, 0) == 0) {
        *profile =
            ggml_backend_xdna_kernel_profile::i16_256;

        *xclbin_path =
            value.substr(sizeof(i16_prefix) - 1);

        if (xclbin_path->empty()) {
            std::fprintf(
                stderr,
                "ggml_xdna: i16_256 profile requires an XCLBIN path\n");
            return false;
        }

        return true;
    }

    if (value.rfind(q4_prefix, 0) == 0) {
        *profile =
            ggml_backend_xdna_kernel_profile::q4k_q8k_k2560;

        *xclbin_path =
            value.substr(sizeof(q4_prefix) - 1);

        if (xclbin_path->empty()) {
            std::fprintf(
                stderr,
                "ggml_xdna: q4k_q8k_k2560 profile requires an XCLBIN path\n");
            return false;
        }

        return true;
    }

    // Dedicated W2IN block profile (W2IN block profile).
    // Bound to the proven npu1/AIE2 package by the fingerprint tables above;
    // the XCLBIN path is always explicit so the profile can never silently
    // fall back to another package.
    static constexpr char w2in_prefix[] =
        "profile=q4k_q8k_w2in_256;";

    if (value.rfind(w2in_prefix, 0) == 0) {
        *profile =
            ggml_backend_xdna_kernel_profile::q4k_q8k_w2in_256;

        *xclbin_path =
            value.substr(sizeof(w2in_prefix) - 1);

        if (xclbin_path->empty()) {
            std::fprintf(
                stderr,
                "ggml_xdna: q4k_q8k_w2in_256 profile requires an XCLBIN path\n");
            return false;
        }

        return true;
    }

    if (value.rfind("profile=", 0) == 0) {
        std::fprintf(
            stderr,
            "ggml_xdna: unknown kernel profile in backend params: %s\n",
            params);
        return false;
    }

    // Backward-compatible direct/probe mode.
    //
    // A plain path loads the artifact but deliberately carries no
    // advertised kernel profile.
    *xclbin_path = value;
    return true;
}
