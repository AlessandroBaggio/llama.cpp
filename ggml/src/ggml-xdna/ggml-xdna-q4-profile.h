#pragma once

#include <cstring>
#include "ggml-xdna-sha256.h"
#include <cstdio>
#include <cstddef>
#include <fstream>
#include <string>
#include <vector>


namespace ggml_xdna {

// Only the A8-16 kernel family exists: one xclbin, five sequences, and the FFN
// gate/up pair fused into a single submission. The canonical, prefetch_r2 and
// prefetch_r2_gate_up artifact sets were removed with the kernels they named.
enum class q4_artifact_profile { a8_16, a8_16_batch, a8_16_batch_cache };

inline bool q4_is_batched(q4_artifact_profile profile) {
    return profile == q4_artifact_profile::a8_16_batch || profile == q4_artifact_profile::a8_16_batch_cache;
}

struct q4_profile_artifacts {
    const char * name;
    const char * xclbin_sha256;
    size_t       xclbin_bytes;
    const char * instruction_sha256[6]; // M=1024, M=2560, M=4096, M=8192, M=9216, Gate/Up M=9216
};

inline const q4_profile_artifacts * q4_artifacts(q4_artifact_profile profile) {
    // a8_16_g64_m9216.xclbin, 115294 B, built with six sequences.
    // The core ELFs are unchanged from the five-sequence build -- all five of its
    // instruction files come out byte-identical -- so the only new artifact is
    // [4]. The xclbin sha differs because aie.xclbin embeds per-build metadata.
    static constexpr q4_profile_artifacts a8_16 = {
        "a8_16",
        "a4a0bdac974af5704757832330e5c0ae2798b6e2ac0a7616163aad79f4118fc3",
        115294,
        {"05b263fc798f14fb83affa31a7bebc573f078ca17ed2873399486a25394531a2",   // M=1024
         "7a950a491b255bd61f45718e2f71175a3f8cc6d168e30f80782f9195fa504276",   // M=2560
         "83c726b3415816bdaac3ebad3bd6c78b0d32783ee8ec607a279a5c6562b960de",   // M=4096
         "5b9b76534a9701328b75d48a6c1f4e310ed6fe340fe73f7e7be70ec9524e2963",   // M=8192
         "beee62a01032b96145b7c1629cb69984a22744872935eb8ca2eb46303b0e1bbb",   // M=9216, 189876 B
         "69b5dcaddc3f244fd5c5eb0e5b87c46dd9d4682718e41587f2b72eca3d770356"}   // Gate/Up M=9216
    };
    // a8_16_g64_batch.xclbin, 101470 B: one element carries up to eight
    // activations and the token count in a 16-byte tail, so a single XCLBIN
    // serves B = 1..8. The instruction files are new for every M -- the body is
    // a token loop, not the single-vector body a8_16 links.
    static constexpr q4_profile_artifacts a8_16_batch = {
        "a8_16_batch",
        "090b3157781c00d797cc6635eb8952cc38ebca241afeee6a8f02100c8887d7b1",
        101470,
        {"27225eb654e513550dd67a0485d1e6410191847dc4e24d4ba449f922c42bc1c4",   // M=1024
         "adc8abff11f25ba586e9017ecee6846c1e6f962380589decc2a8bd64f610764b",   // M=2560
         "5f4fc18825c4a1f6a6b12e5d25026b42de6fd963aaeb143716ec7f3a8d569496",   // M=4096
         "b0e910fd03a1e4f4b4519aa4c5f2e2a0c8217f626790b07e19f1877549281e75",   // M=8192
         "45615b1c0f75ac60fbecb9f9ce48286aad8ddacfc00207f1fac3b3b2b0899ce7",   // M=9216
         "0da435504743aafc07ef132e99e2ea69acbc1995200396039a258ef51eb0fe54"}   // Gate/Up M=9216
    };
    static constexpr q4_profile_artifacts a8_16_batch_cache = [] {
        auto artifacts = a8_16_batch;
        artifacts.name = "a8_16_batch_cache";
        artifacts.xclbin_sha256 = "4fff5774e972e559b9f6ff1c851e84f43fba232ebf1aef35e7725328dca89afa";
        artifacts.xclbin_bytes = 252766;
        return artifacts;
    }();
    if (profile == q4_artifact_profile::a8_16_batch_cache) return &a8_16_batch_cache;
    return profile == q4_artifact_profile::a8_16_batch ? &a8_16_batch : &a8_16;
}

inline bool parse_q4_artifact_profile(const char * value, q4_artifact_profile * result) {
    if (result == nullptr) return false;
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "a8_16") == 0) {
        *result = q4_artifact_profile::a8_16;
        return true;
    }
    if (std::strcmp(value, "a8_16_batch") == 0) {
        *result = q4_artifact_profile::a8_16_batch;
        return true;
    }
    if (std::strcmp(value, "a8_16_batch_cache") == 0) {
        *result = q4_artifact_profile::a8_16_batch_cache;
        return true;
    }
    return false;
}

inline bool q4_profiles_compatible(q4_artifact_profile active, q4_artifact_profile requested) {
    return active == requested;
}

enum class gate_up_variant { fp32, bf16 };

inline constexpr char BF16_GATE_UP_XCLBIN_SHA256[] = "8d0113d76c3f43979dfc19c45f84858c1e86e5c8223aa2ef73fb5c4ef33a6e93";
inline constexpr size_t BF16_GATE_UP_XCLBIN_BYTES = 31848;

inline const char * gate_up_variant_name(gate_up_variant variant) {
    return variant == gate_up_variant::bf16 ? "bf16" : "fp32";
}

inline bool parse_gate_up_variant(const char * value, gate_up_variant * result) {
    if (result == nullptr) return false;
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "fp32") == 0) {
        *result = gate_up_variant::fp32;
        return true;
    }
    if (std::strcmp(value, "bf16") == 0) {
        *result = gate_up_variant::bf16;
        return true;
    }
    return false;
}

inline bool resolve_gate_up_variant(
        const char * value, const char * bf16_xclbin_path,
        q4_artifact_profile profile, gate_up_variant * result, const char ** error) {
    if (error != nullptr) *error = nullptr;
    if (!parse_gate_up_variant(value, result)) {
        if (error != nullptr) *error = "GGML_XDNA_GATE_UP_VARIANT must be fp32 or bf16";
        return false;
    }
    if (*result == gate_up_variant::bf16 && profile != q4_artifact_profile::a8_16) {
        if (error != nullptr) *error = "BF16 Gate/Up requires GGML_XDNA_Q4_PROFILE=prefetch_r2_gate_up";
        return false;
    }
    if (*result == gate_up_variant::bf16 && (bf16_xclbin_path == nullptr || bf16_xclbin_path[0] == '\0')) {
        if (error != nullptr) *error = "GGML_XDNA_GATE_UP_BF16_XCLBIN is required for explicit BF16 selection";
        return false;
    }
    return true;
}

inline bool read_verified_bf16_gate_up_xclbin(
        const std::string & path, std::vector<char> * bytes, const char ** error) {
    if (error != nullptr) *error = nullptr;
    if (bytes == nullptr) {
        if (error != nullptr) *error = "BF16 XCLBIN output buffer is missing";
        return false;
    }
    bytes->clear();
    if (path.empty()) {
        if (error != nullptr) *error = "BF16 XCLBIN path is missing";
        return false;
    }
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        if (error != nullptr) *error = "BF16 XCLBIN is missing or unreadable";
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size != static_cast<std::streamoff>(BF16_GATE_UP_XCLBIN_BYTES)) {
        if (error != nullptr) *error = "BF16 XCLBIN size mismatch";
        return false;
    }
    std::vector<char> loaded(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(loaded.data(), static_cast<std::streamsize>(size))) {
        if (error != nullptr) *error = "BF16 XCLBIN read failed";
        return false;
    }
    unsigned char digest[GGML_XDNA_SHA256_DIGEST_SIZE];
    char actual[GGML_XDNA_SHA256_DIGEST_SIZE * 2 + 1];
    ggml_xdna_sha256_hash(digest, reinterpret_cast<const unsigned char *>(loaded.data()), loaded.size());
    for (size_t i = 0; i < GGML_XDNA_SHA256_DIGEST_SIZE; ++i) {
        std::snprintf(actual + 2 * i, 3, "%02x", digest[i]);
    }
    if (std::strcmp(actual, BF16_GATE_UP_XCLBIN_SHA256) != 0) {
        if (error != nullptr) *error = "BF16 XCLBIN SHA-256 mismatch";
        return false;
    }
    bytes->swap(loaded);
    return true;
}

} // namespace ggml_xdna
